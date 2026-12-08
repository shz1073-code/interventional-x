"""Budgeted closed-set multimodal LoRA, dev-only checkpoint/tau choice and blind tests."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from ix.data.cathaction import Clip
from ix.data.observability import OUTPUT
from ix.obs.runtime import atomic_json, read_json, sha256
from ix.train.action_probe import adjust_logits, quick_f1, save_weights
from ix.train.closed_data import prepare_batch
from ix.train.closed_model import (
    ClosedConfig, balanced_closed_loss, class_weights, closed_logits, load_closed, to_device
)
from ix.train.temporal_heads import metrics, split_clips


def adapter_hashes(folder: Path) -> dict[str, str]:
    return {path.name: sha256(path) for path in sorted(folder.glob('*')) if path.is_file()}


def forward_clips(model: Any, processor: Any, ids: list[int], clips: list[Clip],
                   representation: str) -> np.ndarray:
    import torch

    model.eval()
    results = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = deque()
        iterator = iter(clips)
        for _ in range(min(2, len(clips))):
            clip = next(iterator)
            pending.append(executor.submit(prepare_batch, clip, representation, processor))
        with torch.inference_mode():
            for index in range(len(clips)):
                batch, _ = pending.popleft().result()
                following = next(iterator, None)
                if following:
                    pending.append(executor.submit(prepare_batch, following,
                                                    representation, processor))
                logits = closed_logits(model, to_device(batch), ids)
                results.append(logits.float().cpu().numpy()[0])
                if (index + 1) % 200 == 0:
                    print(f'closed inference {index + 1}/{len(clips)}', flush=True)
    return np.stack(results)


def evaluate_dev(model: Any, processor: Any, ids: list[int], dev: list[Clip],
                   representation: str, prior: np.ndarray, config: ClosedConfig
                   ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = time.monotonic()
    logits = forward_clips(model, processor, ids, dev, representation)
    target = np.array([clip.label for clip in dev])
    rows = []
    for tau in config.taus:
        prediction = adjust_logits(logits, prior, tau).argmax(1)
        rows.append({'tau': tau, 'dev_macro_f1': quick_f1(target, prediction),
                     'dev_predictions': prediction.tolist()})
    best = max(rows, key=lambda row: row['dev_macro_f1'])
    best = {**best, 'dev_seconds': time.monotonic() - started}
    return rows, best


def train_order(count: int, seed: int, epochs: int) -> np.ndarray:
    return np.concatenate([np.random.default_rng(seed + epoch).permutation(count)
                           for epoch in range(epochs)])


def train_and_select(protocol: str, family: str, folder: Path,
                       config: ClosedConfig) -> dict[str, Any]:
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    representation = 'gray8' if family == 'B4' else 'trgb8'
    data = split_clips(protocol)
    labels = np.array([clip.label for clip in data['train']])
    prior, weight = class_weights(labels)
    model, processor, ids, model_audit = load_closed(config)
    atomic_json(folder / 'model_audit.json', model_audit)
    optimizer = torch.optim.AdamW([value for value in model.parameters() if value.requires_grad],
                                 lr=config.learning_rate, weight_decay=config.weight_decay)
    weights = torch.from_numpy(weight).cuda()
    frozen = {name: value._version for name, value in model.named_parameters()
              if not value.requires_grad}
    order = train_order(len(data['train']), config.seed, config.epochs)
    cursor = 0
    updates = 0
    active_before = 0.0
    observed = Counter()
    augmentation_count = 0
    resume = folder / 'resume.pt'
    if resume.exists():
        saved = torch.load(resume, map_location='cpu', weights_only=False)
        set_peft_model_state_dict(model, saved['adapter'])
        optimizer.load_state_dict(saved['optimizer'])
        cursor, updates = saved['cursor'], saved['updates']
        active_before = saved['active_seconds']
        observed.update({int(key): value for key, value in saved['observed'].items()})
        augmentation_count = saved['augmentation_count']
        torch.set_rng_state(saved['torch_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
    started = time.monotonic()
    best_file = folder / 'best_selection.json'
    best = read_json(best_file) if best_file.exists() else {'dev_macro_f1': -1.0}
    history_file = folder / 'dev_history.json'
    history = read_json(history_file) if history_file.exists() else []
    last_validated = best.get('last_validated_update', -1)
    inference_seconds = read_json(OUTPUT / 'closed_scoring_contract.json')['warm_prefill_seconds']
    reserve = (len(data['dev']) + len(data['test'])) * inference_seconds * 1.7 + 90
    selection_limit = min(config.selection_budget_seconds, config.hard_timeout_seconds - reserve)
    assert selection_limit > 180, 'Insufficient time for honest dev/test under the 45min limit'
    latest_micro_seconds = 1.0

    def active() -> float:
        return active_before + time.monotonic() - started

    def snapshot() -> None:
        payload = {'adapter': {key: value.detach().cpu().clone()
                               for key, value in get_peft_model_state_dict(model).items()},
                   'optimizer': optimizer.state_dict(), 'cursor': cursor, 'updates': updates,
                   'active_seconds': active(), 'observed': dict(observed),
                   'augmentation_count': augmentation_count,
                   'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
        save_weights(resume, payload)

    def validation() -> None:
        nonlocal best, last_validated
        trials, candidate = evaluate_dev(model, processor, ids, data['dev'],
                                         representation, prior, config)
        history.append({'updates': updates, 'samples_seen': cursor,
                        'trials': trials, 'active_seconds': active()})
        atomic_json(folder / 'dev_history.json', history)
        last_validated = updates
        if candidate['dev_macro_f1'] > best['dev_macro_f1']:
            adapter = folder / 'checkpoints' / f'update_{updates:05d}' / 'adapter'
            model.save_pretrained(adapter, safe_serialization=True)
            best = {**candidate, 'updates': updates, 'samples_seen': cursor,
                    'adapter': str(adapter), 'adapter_sha256': adapter_hashes(adapter),
                    'protocol': protocol, 'family': family, 'representation': representation,
                    'prior': prior.tolist(), 'selected_unix': time.time(),
                    'config': json.loads(json.dumps(asdict(config)))}
        best['last_validated_update'] = updates
        atomic_json(best_file, best)
        print('closed dev', protocol, family, updates, candidate['dev_macro_f1'],
              'tau', candidate['tau'], 'active_seconds', active(), flush=True)

    while cursor < len(order):
        if active() + 8 * latest_micro_seconds > selection_limit:
            break
        group = order[cursor:cursor + config.accumulation]
        optimizer.zero_grad(set_to_none=True)
        model.train()
        model.get_base_model().model.visual.eval()
        group_start = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(prepare_batch, data['train'][int(index)], representation,
                                        processor, True, cursor + offset)
                       for offset, index in enumerate(group)]
            for index, future in zip(group, futures):
                clip = data['train'][int(index)]
                batch, input_audit = future.result()
                logits = closed_logits(model, to_device(batch), ids)
                loss = balanced_closed_loss(logits,
                    torch.tensor([clip.label], device='cuda'), weights) / len(group)
                assert torch.isfinite(loss)
                loss.backward()
                observed[clip.label] += 1
                augmentation_count += int(input_audit['augmented'])
        torch.nn.utils.clip_grad_norm_([value for value in model.parameters()
                                        if value.requires_grad], 1.0)
        factor = min(1.0, (updates + 1) / 16)
        for parameter_group in optimizer.param_groups:
            parameter_group['lr'] = config.learning_rate * factor
        optimizer.step()
        updates += 1
        cursor += len(group)
        torch.cuda.synchronize()
        latest_micro_seconds = (time.monotonic() - group_start) / len(group)
        if updates % 8 == 0:
            print('closed train', protocol, family, 'update', updates, 'seen', cursor,
                  'seconds', round(active(), 1), 'loss', float(loss.detach()) * len(group),
                  flush=True)
            atomic_json(folder / 'progress.json', {'updates': updates, 'samples_seen': cursor,
                        'active_seconds': active(), 'micro_seconds': latest_micro_seconds})
        if updates % 32 == 0:
            snapshot()
        if updates % config.validate_every_updates == 0:
            validation()
            snapshot()
    snapshot()
    if last_validated != updates:
        validation()
    assert best['dev_macro_f1'] >= 0
    assert all(value.grad is None and value._version == frozen[name]
               for name, value in model.named_parameters() if not value.requires_grad)
    best.update(locked_unix=time.time(), train_samples_total=len(data['train']),
                 samples_seen_total=cursor, unique_source_samples_seen=min(cursor, len(labels)),
                 selected_unique_source_samples_seen=min(best['samples_seen'], len(labels)),
                 updates_total=updates,
                 actual_training_class_draws=dict(observed), augmented_samples=augmentation_count,
                 active_selection_seconds=active(), train_selection_limit_seconds=selection_limit,
                 base_parameters_unchanged=True, external_selection=False,
                 stopped_by_budget=cursor < len(order),
                 peak_gpu_bytes=torch.cuda.max_memory_allocated())
    atomic_json(folder / 'selection_locked.json', best)
    del model, optimizer
    torch.cuda.empty_cache()
    return best


def run(protocol: str, family: str, config: ClosedConfig = ClosedConfig()) -> None:
    import torch

    folder = OUTPUT / 'closed_lora' / f'{protocol}__{family}'
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / 'selection_locked.json'
    record = read_json(lock) if lock.exists() else \
        train_and_select(protocol, family, folder, config)
    gc.collect()
    torch.cuda.empty_cache()
    data = split_clips(protocol)
    for name, digest in record['adapter_sha256'].items():
        assert sha256(Path(record['adapter']) / name) == digest
    receipt = folder / 'test_predictions_once.json'
    if receipt.exists():
        saved = read_json(receipt)
        assert saved['selection_sha256'] == sha256(lock)
        prediction = np.asarray(saved['predictions'])
    else:
        model, processor, ids, _ = load_closed(config, Path(record['adapter']))
        logits = forward_clips(model, processor, ids, data['test'], record['representation'])
        prediction = adjust_logits(logits, np.array(record['prior']), record['tau']).argmax(1)
        atomic_json(receipt, {'selection_sha256': sha256(lock), 'created_unix': time.time(),
                             'sample_ids': [clip.sample_id for clip in data['test']],
                             'predictions': prediction.tolist(), 'inference_attempts': 1})
        del model
        torch.cuda.empty_cache()
    result = {'selection': {key: value for key, value in record.items()
                            if key != 'dev_predictions'},
              'dev': metrics(data['dev'], np.asarray(record['dev_predictions']), protocol),
              'test': metrics(data['test'], prediction, protocol)}
    if protocol == 'official':
        ids = set(read_json(OUTPUT / 'observability_audit.json')['external_observable_sample_ids'])
        mask = np.array([clip.sample_id in ids for clip in data['test']])
        result['external_observable'] = metrics(
            [clip for clip in data['test'] if clip.sample_id in ids], prediction[mask], protocol)
    atomic_json(folder / 'metrics.json', result)
    print('closed experiment complete', protocol, family, result['test']['macro_f1'], flush=True)


if __name__ == '__main__':
    import sys

    run(sys.argv[1], sys.argv[2])
