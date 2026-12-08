"""Real batch-one CPU decode, live vision and closed-score/head CUDA timing."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
from pathlib import Path
import time
from typing import Any

import numpy as np

from ix.data.cathaction import Clip
from ix.data.cpu_protocol import cpu_clips
from ix.data.observability import OUTPUT
from ix.features.budget_images import budget_images
from ix.features.vlm_vision import VisionConfig, encode
from ix.obs.runtime import atomic_json, read_json
from ix.train.action_probe import aggregate
from ix.train.closed_data import prepare_batch
from ix.train.closed_model import closed_logits, load_closed, to_device
from ix.train.temporal_heads import HEADS, load_head


@dataclass(frozen=True)
class BenchmarkConfig:
    clips: int = 50
    warmup: int = 3
    pixels: int = 65536
    microbatch: int = 1


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    result = {'count': len(records)}
    for key in ('vision_ms', 'backend_ms', 'e2e_ms', 'preprocess_ms', 'visual_tokens'):
        values = [row[key] for row in records]
        result[key] = {'p50': float(np.percentile(values, 50)),
                        'p95': float(np.percentile(values, 95)),
                        'min': float(min(values)), 'max': float(max(values))}
    return result


def events() -> tuple[Any, Any]:
    import torch

    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def timed_vision_encode(vision: Any, batch: Any) -> tuple[np.ndarray, float]:
    """Time only vision forwards, excluding CPU pooling and between-chunk transfers."""
    pairs = []

    def before(module: Any, args: Any) -> None:
        pair = events()
        pairs.append(pair)
        pair[0].record()

    def after(module: Any, args: Any, output: Any) -> None:
        pairs[-1][1].record()

    start_hook = vision.register_forward_pre_hook(before)
    end_hook = vision.register_forward_hook(after)
    try:
        vectors, _ = encode(vision, batch, VisionConfig())
    finally:
        start_hook.remove()
        end_hook.remove()
    assert pairs
    return vectors, sum(first.elapsed_time(second) for first, second in pairs)


def frozen_clip(clip: Clip, record: dict[str, Any], vision: Any, processor: Any,
                 head: Any, state: dict[str, Any], config: BenchmarkConfig) -> dict[str, Any]:
    import torch

    torch.cuda.synchronize()
    started = time.perf_counter()
    images = budget_images(clip, record['budget'])
    batch = processor(images=images, return_tensors='pt',
                      size={'shortest_edge': config.pixels, 'longest_edge': config.pixels})
    tokens = int((batch['image_grid_thw'].prod(-1) // 4).sum())
    pre_ms = (time.perf_counter() - started) * 1000
    vectors, vision_ms = timed_vision_encode(vision, batch)
    vectors = vectors.astype('float32')
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    features = aggregate(vectors, 'TemporalDiffPool', 'raw') if record['head'] == HEADS[0] \
        else vectors
    features = ((features - state['mean']) / state['scale']).astype('float32')
    first, second = events()
    first.record()
    with torch.inference_mode():
        logits = head(torch.from_numpy(features[None]).cuda())
        correction = torch.from_numpy(np.log(state['prior'])).cuda()
        prediction = int((logits - record['tau'] * correction).argmax(1).item())
    second.record()
    torch.cuda.synchronize()
    return {'sample_id': clip.sample_id, 'vision_ms': vision_ms,
            'backend_ms': first.elapsed_time(second), 'visual_tokens': tokens,
            'preprocess_ms': pre_ms, 'e2e_ms': (time.perf_counter() - started) * 1000,
            'prediction': prediction}


def closed_clip(clip: Clip, record: dict[str, Any], model: Any, processor: Any,
                 ids: list[int]) -> dict[str, Any]:
    import torch

    torch.cuda.synchronize()
    started = time.perf_counter()
    batch, audit = prepare_batch(clip, record['representation'], processor, training=False)
    device = to_device(batch)
    pre_ms = (time.perf_counter() - started) * 1000
    vision_start, vision_end = events()
    total_start, total_end = events()
    visual = model.get_base_model().model.visual
    before = visual.register_forward_pre_hook(lambda module, args: vision_start.record())
    after = visual.register_forward_hook(lambda module, args, output: vision_end.record())
    try:
        total_start.record()
        with torch.inference_mode():
            logits = closed_logits(model, device, ids)
            prior = torch.tensor(record['prior'], device='cuda').log()
            prediction = int((logits - record['tau'] * prior).argmax(1).item())
        total_end.record()
        torch.cuda.synchronize()
    finally:
        before.remove()
        after.remove()
    vision_ms = vision_start.elapsed_time(vision_end)
    return {'sample_id': clip.sample_id, 'vision_ms': vision_ms,
            'backend_ms': max(0.0, total_start.elapsed_time(total_end) - vision_ms),
            'visual_tokens': audit['visual_tokens'], 'input_tokens': audit['input_tokens'],
            'preprocess_ms': pre_ms, 'e2e_ms': (time.perf_counter() - started) * 1000,
            'prediction': prediction}


def run(config: BenchmarkConfig = BenchmarkConfig()) -> None:
    import torch
    from ix.features.qwen import load_vision

    torch.set_num_threads(1)
    train = sorted([clip for clip in cpu_clips() if clip.role == 'train'],
                    key=lambda clip: (clip.video_id, clip.start))
    clips = [train[index] for index in np.rint(np.linspace(0, len(train) - 1, 50)).astype(int)]
    atomic_json(OUTPUT / 'latency_sample_plan.json', {
        'config': asdict(config), 'sample_ids': [clip.sample_id for clip in clips],
        'selection': 'uniform original training list sorted by video/start, labels unused',
        'feature_cache_used_for_inference': False, 'pixel_dedup_used': False,
        'vision_timing': 'sum CUDA events per vision forward, excludes CPU pooling and H2D',
        'e2e_timing': 'wall clock including decode, preprocessing, transfers and final score'})
    folder = OUTPUT / 'latency_points'
    folder.mkdir(exist_ok=True)
    results = {}
    vision, image_processor, _ = load_vision()
    locked = read_json(OUTPUT / 'temporal_heads/all_groups_locked.json')['groups']
    for name, record in locked.items():
        path = folder / f'{name}.json'
        if path.exists():
            results[name] = read_json(path)
            continue
        model, state = load_head(record, OUTPUT / 'temporal_heads')
        for clip in clips[:config.warmup]:
            frozen_clip(clip, record, vision, image_processor, model, state, config)
        torch.cuda.reset_peak_memory_stats()
        rows = [frozen_clip(clip, record, vision, image_processor, model, state, config)
                for clip in clips]
        result = {'name': name, 'kind': 'frozen_head', 'protocol': record['protocol'],
                  'summary': summarize(rows), 'peak_vram_gib': torch.cuda.max_memory_allocated() /
                                                                    2**30,
                  'records': rows, 'warmup_excluded': config.warmup}
        results[name] = result
        atomic_json(path, result)
        print('latency', name, result['summary']['e2e_ms'], flush=True)
        del model, state
        gc.collect()
        torch.cuda.empty_cache()
    del vision, image_processor
    gc.collect()
    torch.cuda.empty_cache()
    for protocol in ('official', 'cluster'):
        for family in ('B4', 'B5'):
            name = f'{protocol}__{family}'
            path = folder / f'{name}.json'
            if path.exists():
                results[name] = read_json(path)
                continue
            record = read_json(OUTPUT / 'closed_lora' / name / 'selection_locked.json')
            model, processor, ids, _ = load_closed(adapter=Path(record['adapter']))
            model.eval()
            for clip in clips[:config.warmup]:
                closed_clip(clip, record, model, processor, ids)
            torch.cuda.reset_peak_memory_stats()
            rows = [closed_clip(clip, record, model, processor, ids) for clip in clips]
            result = {'name': name, 'kind': 'closed_lora', 'protocol': protocol,
                      'summary': summarize(rows), 'peak_vram_gib':
                          torch.cuda.max_memory_allocated() / 2**30,
                      'records': rows, 'warmup_excluded': config.warmup}
            results[name] = result
            atomic_json(path, result)
            print('latency', name, result['summary']['e2e_ms'], flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    atomic_json(OUTPUT / 'latency_results.json', results)


if __name__ == '__main__':
    run()
