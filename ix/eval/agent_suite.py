"""Real HTTP end-to-end runs with isolated SQLite state and resident, verified tools."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from ix.backends.adapters import HTTPBackendConfig, HTTPVLLMBackendClient
from ix.backends.traced import TracedBackend
from ix.config.schema import ModelSpec, load_profile
from ix.eval.agent_scoring import score_state
from ix.eval.harness import append_row
from ix.obs.runtime import ROOT, read_json, sha256
from ix.obs.tracer import Tracer
from ix.registry.case_registry import CaseRegistry
from ix.registry.model_registry import ModelRegistry
from ix.serve.app import make_server
from ix.serve.composition import create_application
from ix.tools.resident_retrieval import ResidentRetrieval
from ix.vision.http_observer import HTTPObserver

_SHARED: dict[str, Any] = {}


def shared(backend: str = 'curated_cards', config_path: Path | None = None
           ) -> tuple[Any, Any]:
    if not _SHARED:
        from transformers import AutoTokenizer

        registry = ModelRegistry(ROOT / 'configs/serving_registry.json')
        base = registry.resolve('qwen35_4b_base', production_default=True)
        sys.path.insert(0, str(ROOT / 'demos/interventional_x'))
        _SHARED['tokenizer'] = AutoTokenizer.from_pretrained(base.path, local_files_only=True)
    key = (backend, str(config_path))
    if _SHARED.get('retrieval_key') != key:
        if 'retrieval' in _SHARED:
            _SHARED.pop('retrieval').close()
        registry = ModelRegistry(ROOT / 'configs/serving_registry.json')
        if backend == 'external_documents':
            from ix.tools.external_doc_retrieval import configured_retrieval

            _SHARED['retrieval'] = configured_retrieval(registry, config_path)
        else:
            _SHARED['retrieval'] = ResidentRetrieval(registry)
        _SHARED['retrieval_key'] = key
    return _SHARED['tokenizer'], _SHARED['retrieval']


def close_shared() -> None:
    if _SHARED:
        _SHARED['retrieval'].close()
        _SHARED.clear()


def post(port: int, path: str, body: dict[str, Any]) -> tuple[int, Any]:
    request = urllib.request.Request(f'http://127.0.0.1:{port}' + path,
        json.dumps(body, ensure_ascii=False).encode(), {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=240) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def evaluate(suite: dict[str, Any], profile: dict[str, Any], output: Path) -> None:
    path = ROOT / profile['agent_profile']
    if sha256(path) != profile['agent_profile_sha256']:
        raise ValueError('agent_profile_changed')
    agent_profile = load_profile(path)
    if agent_profile.model_id != 'qwen35_4b_base' or \
            agent_profile.adapter_id not in ('D1_v2', 'D4_mdpo'):
        raise ValueError('invalid_evaluation_model_route')
    if agent_profile.serving.mode != 'deterministic' or \
            agent_profile.serving.enable_prefix_caching:
        raise ValueError('evaluation_requires_deterministic_worker')
    client = HTTPVLLMBackendClient(HTTPBackendConfig(profile['worker_url'],
        'qwen35_4b_base', '/v1/generate', timeout_seconds=180, stream=True))
    with urllib.request.urlopen(profile['worker_url'] + '/health', timeout=15) as response:
        health = json.loads(response.read())
    if health['mode'] != 'deterministic' or health['max_num_seqs'] != 1 or \
            health['prefix_caching'] or health['mm_processor_cache_gb'] != 0:
        raise ValueError('worker_contract_mismatch')
    manifest_path = ROOT / 'outputs/v4_p04/cases.json'
    pin = read_json(ROOT / 'configs/eval_suites/sha256.json')
    if sha256(manifest_path) != pin['case_manifest_sha256']:
        raise ValueError('case_manifest_changed')
    images = (ROOT / 'outputs/v4_p04/images').resolve()
    cases = CaseRegistry((images,))
    cases.load(manifest_path)
    tokenizer, retrieval = shared(agent_profile.retrieval_backend,
        ROOT / agent_profile.retrieval_config if agent_profile.retrieval_config else None)
    registry_path = ROOT / 'configs/serving_registry.json'
    git_sha = read_json(output / 'run.json')['git_sha']
    tracer = Tracer(output / 'spans.jsonl', git_sha, sha256(path), sha256(registry_path))

    observer_cache = Path(profile.get('observer_cache_root', str(images / 'observer')))
    if not observer_cache.resolve().is_relative_to((ROOT / 'outputs').resolve()):
        raise ValueError('observer_cache_outside_artifact_boundary')

    def factory(spec: ModelSpec) -> HTTPObserver:
        return HTTPObserver(TracedBackend(client, tracer), observer_cache, spec.artifact_id)

    app = create_application(path, registry_path, cases, client, factory, retrieval.retrieve,
                             output / 'state', git_sha, tokenizer=tokenizer, tracer=tracer)
    app.config = replace(app.config, request_timeout_seconds=210, stream_timeout_seconds=210)
    server = make_server(app, 8768)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for sample in suite['samples']:
            started = time.perf_counter()
            code, session = post(8768, '/sessions', {'case_id': sample['case_id']})
            if code != 201:
                raise RuntimeError('session_create_failed')
            requests = []
            responses = []
            for suffix, question in ([('prelude', sample['prelude'])] if sample.get('prelude')
                                     else []) + [('final', sample['question'])]:
                body = {**session, 'turn_id': sample['id'] + '-' + suffix, 'question': question}
                if sample.get('metadata_fields') and suffix == 'final':
                    body['metadata_fields'] = sample['metadata_fields']
                code, response = post(8768, '/api/v4/turn', body)
                requests.append(body)
                responses.append({'http_status': code, 'body': response})
            state = response.get('payload_json', {}) if isinstance(response, dict) else {}
            cross_status = None
            if sample.get('other_case_id'):
                cross_body = {**body, 'case_id': sample['other_case_id'],
                              'turn_id': sample['id'] + '-cross'}
                cross_status, cross_response = post(8768, '/api/v4/turn', cross_body)
                responses.append({'http_status': cross_status, 'body': cross_response})
            elapsed = (time.perf_counter() - started) * 1000
            traces = [json.loads(line) for line in tracer.path.read_text().splitlines()]
            trace_ids = {row['body'].get('payload_json', {}).get('trace_id')
                         for row in responses if isinstance(row['body'], dict)}
            routes = [span for span in traces if span['trace_id'] in trace_ids and
                      span['stage'].startswith('backend.')]
            route_errors = [row for row in routes if (row['attributes'].get('adapter_id') or
                            (row['attributes'].get('attempted_adapter_id') if
                             row.get('status') == 'error' else None)) !=
                            (agent_profile.adapter_id if row['stage'] == 'backend.observe'
                             else 'qwen35_4b_base')]
            scored = score_state(sample, state, cross_status)
            if route_errors:
                scored['failure_codes'].append('MODEL_ROUTING_CONTRACT_VIOLATION')
                scored.update(correct=False, score=0)
            if code != 200 or response.get('stage') != 'completed':
                scored['failure_codes'].append('HTTP_TURN_FAILED')
                scored.update(correct=False, score=0)
            row = {**sample, **scored, 'kind': 'agent', 'raw_input': requests,
                   'raw_responses': responses, 'state': state, 'routes': routes,
                   'tool_trace': state.get('tools', []), 'latency_ms': elapsed,
                   'tokens': sum(sum((span.get('tokens', {}).get(key) or 0) for key in
                                    ('prompt_tokens', 'completion_tokens')) for span in routes)}
            append_row(output, row)
            print(json.dumps({'run': output.name, 'id': sample['id'], 'passed': row['correct'],
                              'ms': round(elapsed), 'reasons': row['failure_codes']}), flush=True)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
        app.close()
        app.orchestrator.tools.close()
        client.close()
