"""Offline AsyncLLM HTTP worker. Imports of GPU libraries occur only at startup."""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, AsyncIterator
import uuid

from ix.obs.runtime import ROOT, sha256
from ix.registry.model_registry import ModelRegistry


@dataclass(frozen=True)
class WorkerConfig:
    mode: str
    image_root: Path
    registry: Path = ROOT / 'configs/model_registry.json'
    port: int = 8770
    max_sequences: int = 4
    max_model_len: int = 16384
    gpu_fraction: float = 0.65
    prefix_caching: bool | None = None
    worker_extension_cls: str | None = None

    def __post_init__(self) -> None:
        if self.prefix_caching is not None and type(self.prefix_caching) is not bool:
            raise ValueError('invalid_prefix_cache_flag')
        if self.mode not in ('deterministic', 'throughput'):
            raise ValueError('invalid_serving_mode')
        if self.port == 8765 or not 1024 <= self.port <= 65535:
            raise ValueError('invalid_worker_port')
        if self.max_sequences not in (1, 4, 8):
            raise ValueError('invalid_sequence_capacity')

    @property
    def prefix_enabled(self) -> bool:
        return self.mode == 'throughput' if self.prefix_caching is None else self.prefix_caching

    @property
    def capacity(self) -> int:
        return 1 if self.mode == 'deterministic' else self.max_sequences


def select_model(model_id: str | None, image_count: int, kinds: dict[str, str]) -> str:
    selected = 'qwen35_4b_base' if model_id is None else model_id
    if selected != 'qwen35_4b_base' and selected not in kinds:
        raise ValueError('unknown_or_unsafe_adapter')
    if kinds.get(selected) == 'description_adapter' and image_count == 0:
        raise ValueError('visual_adapter_requires_images')
    return selected


def prepare_messages(messages: Any, image_root: Path) -> tuple[list[dict[str, Any]], list[Any]]:
    """Only digest-bound local images, no URLs or network fetches; bounded decoded pixels."""
    from PIL import Image

    if type(messages) is not list or not 1 <= len(messages) <= 32:
        raise ValueError('invalid_messages')
    cleaned = []
    images = []
    resolved_root = image_root.resolve(strict=True)
    try:
        for message in messages:
            if type(message) is not dict or message.get('role') not in (
                'system', 'user', 'assistant',
            ):
                raise ValueError('invalid_message_role')
            content = message.get('content')
            if isinstance(content, str):
                cleaned.append({'role': message['role'], 'content': content})
                continue
            if type(content) is not list:
                raise ValueError('invalid_message_content')
            parts = []
            for part in content:
                if type(part) is not dict:
                    raise ValueError('invalid_content_part')
                if part.get('type') == 'text' and isinstance(part.get('text'), str):
                    parts.append({'type': 'text', 'text': part['text']})
                elif part.get('type') == 'image':
                    raw_path = part.get('path')
                    if not isinstance(raw_path, str) or not raw_path:
                        raise ValueError('invalid_image_path')
                    try:
                        path = Path(raw_path).resolve(strict=True)
                    except FileNotFoundError as exc:
                        raise ValueError('image_not_found') from exc
                    except OSError as exc:
                        raise ValueError('image_unreadable') from exc
                    if not path.is_relative_to(resolved_root):
                        raise ValueError('image_outside_allowlist')
                    try:
                        if len(images) >= 16 or path.stat().st_size > 16 * 1024**2:
                            raise ValueError('image_resource_limit')
                        if sha256(path) != part.get('sha256'):
                            raise ValueError('image_digest_mismatch')
                        with Image.open(path) as image:
                            if image.width * image.height > 4_000_000:
                                raise ValueError('decoded_image_limit')
                            images.append(image.convert('RGB'))
                    except OSError as exc:
                        raise ValueError('image_unreadable') from exc
                    parts.append({'type': 'image'})
                else:
                    raise ValueError('unsupported_content_type')
            cleaned.append({'role': message['role'], 'content': parts})
        return cleaned, images
    except BaseException:
        for image in images:
            image.close()
        raise


class Worker:
    def __init__(self, config: WorkerConfig) -> None:
        self.config = config
        self.engine: Any = None
        self.processor: Any = None
        self.adapters: dict[str, Any] = {}
        self.adapter_kinds: dict[str, str] = {}
        self.audit: list[Any] = []
        self.admission = asyncio.Semaphore(16)
        self.active = 0
        self.peak_active = 0

    async def start(self) -> None:
        from transformers import AutoProcessor
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.lora.request import LoRARequest
        from vllm.v1.engine.async_llm import AsyncLLM

        registry = ModelRegistry(self.config.registry)
        base = registry.resolve('qwen35_4b_base', production_default=True)
        for index, name in enumerate(('D1_v2', 'D4_mdpo'), 1):
            adapter = registry.resolve(name, production_default=True)
            self.adapters[name] = LoRARequest(name, index, adapter.path)
            self.adapter_kinds[name] = adapter.kind
        self.processor = AutoProcessor.from_pretrained(
            base.path, local_files_only=True, trust_remote_code=False,
        )
        engine_kwargs: dict[str, Any] = {
            'model': base.path,
            'tokenizer': base.path,
            'dtype': 'bfloat16',
            'trust_remote_code': False,
            'max_model_len': self.config.max_model_len,
            'max_num_seqs': self.config.capacity,
            'gpu_memory_utilization': self.config.gpu_fraction,
            'enforce_eager': False,
            'enable_lora': True,
            'max_lora_rank': 8,
            'max_loras': max(1, len(self.adapters)),
            'seed': 42,
            'limit_mm_per_prompt': {'image': 16, 'video': 0},
            'mm_processor_cache_gb': 0,
            'enable_prefix_caching': self.config.prefix_enabled,
            'structured_outputs_config': {'backend': 'xgrammar', 'disable_any_whitespace': True},
            'mm_processor_kwargs': {'size': {'longest_edge': 262144, 'shortest_edge': 65536}},
        }
        if self.config.worker_extension_cls:
            engine_kwargs['worker_extension_cls'] = self.config.worker_extension_cls
        args = AsyncEngineArgs(**engine_kwargs)
        self.engine = AsyncLLM.from_engine_args(args)
        if self.config.worker_extension_cls:
            self.audit = await self.engine.collective_rpc('audit_shrink_config', timeout=30)
            if not self.audit or not all(row['split_k_one'] for row in self.audit):
                self.engine.shutdown()
                raise RuntimeError('split_k_one_not_active')

    def health(self) -> dict[str, Any]:
        return {
            'ready': self.engine is not None,
            'mode': self.config.mode,
            'max_num_seqs': self.config.capacity,
            'splitk_audit': self.audit,
            'prefix_caching': self.config.prefix_enabled,
            'mm_processor_cache_gb': 0,
            'active': self.active,
            'peak_active': self.peak_active,
        }

    async def generate(self, body: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        maximum = body.get('max_tokens', 512)
        if type(maximum) is not int or not 1 <= maximum <= 2048:
            raise ValueError('invalid_completion_budget')
        messages, images = prepare_messages(body.get('messages'), self.config.image_root)
        request_id = uuid.uuid4().hex
        completed = False
        submitted = False
        try:
            adapter_id = select_model(body.get('model'), len(images), self.adapter_kinds)
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            source: dict[str, Any] = {'prompt': prompt}
            if images:
                source['multi_modal_data'] = {'image': images}
            extra: dict[str, Any] = {}
            response_format = body.get('response_format')
            if response_format:
                if response_format['type'] != 'json_schema':
                    raise ValueError('unsupported_response_format')
                extra['structured_outputs'] = StructuredOutputsParams(
                    json=response_format['json_schema']['schema'], disable_any_whitespace=True,
                )
            if body.get('choices'):
                if response_format:
                    raise ValueError('mutually_exclusive_constraints')
                extra['structured_outputs'] = StructuredOutputsParams(choice=body['choices'])
            sampling = SamplingParams(temperature=0, max_tokens=maximum, seed=42, **extra)
            async with self.admission:
                self.active += 1
                self.peak_active = max(self.peak_active, self.active)
                try:
                    started = time.perf_counter()
                    first = last = None
                    previous = ''
                    count = 0
                    first_count = 0
                    final: Any = None
                    submitted = True
                    async for partial in self.engine.generate(
                        source, sampling, request_id=request_id,
                        lora_request=self.adapters.get(adapter_id),
                    ):
                        final = partial
                        if not partial.outputs:
                            continue
                        output = partial.outputs[0]
                        if len(output.token_ids) > count:
                            last = time.perf_counter()
                            if first is None:
                                first = last
                                first_count = len(output.token_ids)
                            count = len(output.token_ids)
                        text = output.text
                        if not text.startswith(previous):
                            raise RuntimeError('non_monotonic_stream')
                        yield {'event': 'delta', 'delta': text[len(previous):]}
                        previous = text
                    if final is None:
                        raise RuntimeError('empty_engine_stream')
                    completed = True
                    yield {
                        'event': 'completed',
                        'text': previous,
                        'finish_reason': final.outputs[0].finish_reason,
                        'usage': {
                            'prompt_tokens': len(final.prompt_token_ids),
                            'completion_tokens': count,
                            'prompt_tokens_details': {
                                'cached_tokens': getattr(final, 'num_cached_tokens', None),
                            },
                        },
                        'metrics': {
                            'ttft_ms': (first - started) * 1000 if first else None,
                            'tpot_ms': (last - first) * 1000 / (count - first_count)
                            if first and last and count > first_count else None,
                            'first_chunk_tokens': first_count,
                            'total_ms': (time.perf_counter() - started) * 1000,
                        },
                    }
                finally:
                    self.active -= 1
        finally:
            if submitted and not completed and self.engine is not None:
                await self.engine.abort(request_id)
            for image in images:
                image.close()


def build_app(config: WorkerConfig) -> Any:
    from fastapi import FastAPI, HTTPException, Request
    from starlette.responses import StreamingResponse

    worker = Worker(config)
    max_body_bytes = 256 * 1024

    @asynccontextmanager
    async def lifespan(app: Any) -> AsyncIterator[None]:
        try:
            await worker.start()
            yield
        finally:
            if worker.engine is not None:
                worker.engine.shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.get('/health')
    async def health() -> dict[str, Any]:
        return worker.health()

    async def generate(request: Any) -> Any:
        length = request.headers.get('content-length')
        if length is not None:
            if not length.isdecimal():
                raise HTTPException(400, 'invalid_content_length')
            if int(length) > max_body_bytes:
                raise HTTPException(413, 'request_body_limit')
        if hasattr(request, 'stream'):
            chunks: list[bytes] = []
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > max_body_bytes:
                    raise HTTPException(413, 'request_body_limit')
                chunks.append(chunk)
            raw = b''.join(chunks)
        else:
            raw = await request.body()
            if len(raw) > max_body_bytes:
                raise HTTPException(413, 'request_body_limit')
        try:
            body = json.loads(raw)
            if type(body) is not dict:
                raise ValueError('invalid_request_body')
            iterator = worker.generate(body)
            first = await anext(iterator)
        except (ValueError, KeyError, TypeError, OSError) as error:
            raise HTTPException(400, str(error)) from error
        if not body.get('stream', False):
            try:
                final = first
                async for event in iterator:
                    final = event
                final['metrics']['ttft_ms'] = None
                final['metrics']['tpot_ms'] = None
                return final
            finally:
                await iterator.aclose()

        async def stream() -> AsyncIterator[str]:
            try:
                yield 'data: ' + json.dumps(first, ensure_ascii=False) + '\n\n'
                async for event in iterator:
                    yield 'data: ' + json.dumps(event, ensure_ascii=False) + '\n\n'
            except Exception as error:
                yield 'data: ' + json.dumps({'event': 'error', 'code': str(error)}) + '\n\n'
            finally:
                await iterator.aclose()

        return StreamingResponse(stream(), media_type='text/event-stream')

    generate.__annotations__['request'] = Request
    generate.__annotations__['return'] = Any
    app.post('/v1/generate')(generate)

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['deterministic', 'throughput'], required=True)
    parser.add_argument('--image-root', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8770)
    parser.add_argument('--max-sequences', type=int, choices=[1, 4, 8], default=4)
    parser.add_argument('--prefix-caching', choices=['on', 'off'], default=None)
    parser.add_argument('--worker-extension-cls', default=None)
    args = parser.parse_args()
    config = WorkerConfig(
        args.mode,
        args.image_root,
        port=args.port,
        max_sequences=args.max_sequences,
        prefix_caching=None if args.prefix_caching is None else args.prefix_caching == 'on',
        worker_extension_cls=args.worker_extension_cls,
    )
    uvicorn.run(
        build_app(config), host='127.0.0.1', port=config.port, log_level='info',
        limit_concurrency=32,
    )


if __name__ == '__main__':
    main()
