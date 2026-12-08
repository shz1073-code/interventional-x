"""Train-only feature scaling, dev-only head/tau selection and locked test receipts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from ix.data.cathaction import Clip
from ix.data.cpu_protocol import cpu_clips
from ix.eval.action_metrics import evaluate, from_confusion
from ix.features.vlm_vision import KINDS, OUTPUT, load_feature
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256


@dataclass(frozen=True)
class ProbeConfig:
    seed: int = 42
    preprocess: tuple[str, ...] = ('raw', 'frame_l2_norm')
    heads: tuple[str, ...] = ('Linear', 'MLP')
    losses: tuple[str, ...] = ('standard', 'balanced')
    taus: tuple[float, ...] = (0.0, 0.5, 1.0)
    epochs: int = 100
    patience: int = 15
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    dropout: float = 0.3
    hidden_size: int = 128
    batch_size: int = 256


POOLINGS = ('MeanPool', 'TemporalDiffPool', 'DiffOnlyPool')


def aggregate(sequence: np.ndarray, pooling: str, preprocessing: str) -> np.ndarray:
    value = sequence.astype('float32')
    assert value.ndim == 2 and value.shape[0] >= 2
    if preprocessing == 'frame_l2_norm':
        value = value / np.maximum(np.linalg.norm(value, axis=1, keepdims=True), 1e-12)
    elif preprocessing != 'raw':
        raise ValueError(preprocessing)
    if pooling == 'MeanPool':
        return value.mean(0)
    changes = np.diff(value, axis=0)
    motion = [value.std(0), value[-1] - value[0],
              np.abs(changes).mean(0), changes.mean(0)]
    if pooling == 'TemporalDiffPool':
        return np.concatenate([value.mean(0), *motion])
    if pooling == 'DiffOnlyPool':
        return np.concatenate(motion)
    raise ValueError(pooling)


def adjust_logits(logits: np.ndarray, prior: np.ndarray, tau: float) -> np.ndarray:
    """Post-hoc prior removal, distinct from adding log priors during loss training."""
    assert np.all(prior > 0) and np.isclose(prior.sum(), 1)
    return logits - tau * np.log(prior)


def quick_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    matrix = np.bincount(labels * 6 + predictions, minlength=36).reshape(6, 6)
    return from_confusion(matrix)['macro_f1']


def fit_scaler(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(0, dtype='float64').astype('float32')
    scale = train.std(0, dtype='float64').astype('float32')
    scale[scale < 1e-8] = 1
    return mean, scale


def make_head(dimension: int, head: str, config: ProbeConfig) -> Any:
    from torch import nn

    if head == 'Linear':
        return nn.Linear(dimension, 6)
    if head == 'MLP':
        return nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, config.hidden_size),
                             nn.GELU(), nn.Dropout(config.dropout),
                             nn.Linear(config.hidden_size, 6))
    raise ValueError(head)


def fit_head(train: np.ndarray, labels: np.ndarray, dev: np.ndarray, targets: np.ndarray,
             head: str, loss_mode: str, config: ProbeConfig
             ) -> tuple[list[dict[str, Any]], dict[float, Any]]:
    import torch
    from torch.nn import functional as functional

    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    generator = torch.Generator(device='cuda').manual_seed(config.seed)
    model = make_head(train.shape[1], head, config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    x = torch.from_numpy(train).cuda()
    y = torch.from_numpy(labels).cuda()
    development = torch.from_numpy(dev).cuda()
    prior = np.bincount(labels, minlength=6).astype('float32')
    prior /= prior.sum()
    weights = torch.from_numpy(1 / (6 * prior)).cuda() if loss_mode == 'balanced' else None
    best = {tau: -1.0 for tau in config.taus}
    states = {}
    selected = {}
    last_improvement = 0
    started = time.monotonic()
    for epoch in range(config.epochs):
        model.train()
        permutation = torch.randperm(len(labels), device='cuda', generator=generator)
        for indices in permutation.split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indices])
            loss = functional.cross_entropy(logits, y[indices], weight=weights)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            dev_logits = model(development).float().cpu().numpy()
        improved = False
        for tau in config.taus:
            prediction = adjust_logits(dev_logits, prior, tau).argmax(1)
            value = quick_f1(targets, prediction)
            if value > best[tau]:
                best[tau] = value
                states[tau] = {key: tensor.detach().cpu().clone()
                               for key, tensor in model.state_dict().items()}
                selected[tau] = {'head': head, 'loss': loss_mode, 'tau': tau,
                                 'dev_macro_f1': value, 'epoch': epoch + 1,
                                 'dev_predictions': prediction.tolist()}
                improved = True
        if improved:
            last_improvement = epoch
        if epoch - last_improvement >= config.patience:
            break
    elapsed = time.monotonic() - started
    for record in selected.values():
        record.update(epochs_run=epoch + 1, fit_seconds=elapsed)
    del model, optimizer, x, y, development
    torch.cuda.empty_cache()
    return [selected[tau] for tau in config.taus], states


def matrix(clips: list[Clip], representation: str, pooling: str,
           preprocessing: str) -> np.ndarray:
    return np.stack([aggregate(load_feature(clip, representation), pooling, preprocessing)
                     for clip in clips])


def save_weights(path: Path, payload: dict[str, Any]) -> None:
    import torch

    temporary = path.with_suffix('.pt.tmp')
    with temporary.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def select_group(representation: str, pooling: str, train: list[Clip], dev: list[Clip],
                  folder: Path, config: ProbeConfig) -> dict[str, Any]:
    assert all(clip.role == 'train' for clip in train)
    assert all(clip.role == 'internal_dev' for clip in dev)
    assert not {clip.video_id for clip in train} & {clip.video_id for clip in dev}
    name = f'B2-{representation.split("_")[0]}-{pooling}'
    selection = folder / f'{name}.selection.json'
    if selection.exists():
        record = read_json(selection)
        assert record['config'] == read_json(OUTPUT / 'probe_config.json')
        assert record['input_manifest_sha256'] == sha256(OUTPUT / 'probe_inputs.json')
        assert sha256(folder / record['weight_file']) == record['weight_sha256']
        return record
    labels = np.array([clip.label for clip in train])
    targets = np.array([clip.label for clip in dev])
    best = -1.0
    trials = []
    winner = {}
    weight_path = folder / f'{name}.pt'
    for preprocessing in config.preprocess:
        raw = matrix(train, representation, pooling, preprocessing)
        dev_raw = matrix(dev, representation, pooling, preprocessing)
        mean, scale = fit_scaler(raw)
        x = (raw - mean) / scale
        development = (dev_raw - mean) / scale
        for head, loss in product(config.heads, config.losses):
            records, states = fit_head(x, labels, development, targets, head, loss, config)
            for record in records:
                record.update(preprocessing=preprocessing, representation=representation,
                              pooling=pooling)
                trials.append(record)
                if record['dev_macro_f1'] > best:
                    best = record['dev_macro_f1']
                    winner = dict(record)
                    save_weights(weight_path, {'model': states[record['tau']],
                                               'mean': mean, 'scale': scale,
                                               'prior': np.bincount(labels, minlength=6) /
                                                        len(labels), 'dimension': x.shape[1]})
            print(f'{name} {preprocessing} {head} {loss} '
                  f'best_dev={best:.5f} seconds={records[0]["fit_seconds"]:.1f}', flush=True)
    winner.update(name=name, trials=trials, weight_file=weight_path.name,
                  weight_sha256=sha256(weight_path), config=read_json(OUTPUT / 'probe_config.json'),
                  scaler_fit_role='train', selection_role='internal_dev',
                  input_manifest_sha256=sha256(OUTPUT / 'probe_inputs.json'),
                  tau_convention='posthoc logits - tau * log(train_prior)')
    atomic_json(selection, winner)
    return winner


def infer(record: dict[str, Any], clips: list[Clip], folder: Path,
          tau_diagnostics: bool = False) -> tuple[np.ndarray, dict]:
    if tau_diagnostics:
        assert all(clip.role == 'internal_dev' for clip in clips)
    if any(clip.role == 'external_test' for clip in clips):
        assert all(clip.role == 'external_test' for clip in clips)
        lock = read_json(folder / 'all_groups_locked.json')
        assert lock['no_external_selection']
        assert lock['groups'][record['name']]['weight_sha256'] == record['weight_sha256']
    import torch

    path = folder / record['weight_file']
    assert sha256(path) == record['weight_sha256']
    saved = torch.load(path, map_location='cpu', weights_only=False)
    features = matrix(clips, record['representation'], record['pooling'], record['preprocessing'])
    features = (features - saved['mean']) / saved['scale']
    model = make_head(saved['dimension'], record['head'],
                      ProbeConfig(**record['config'])).cuda().eval()
    model.load_state_dict(saved['model'])
    with torch.inference_mode():
        logits = model(torch.from_numpy(features.astype('float32')).cuda()).cpu().numpy()
    predictions = adjust_logits(logits, saved['prior'], record['tau']).argmax(1)
    sensitivity = {}
    if tau_diagnostics:
        assert all(clip.role == 'internal_dev' for clip in clips)
        labels = np.array([clip.label for clip in clips])
        for tau in (0.0, 0.5, 1.0):
            prediction = adjust_logits(logits, saved['prior'], tau).argmax(1)
            sensitivity[str(tau)] = {'macro_f1': quick_f1(labels, prediction),
                                     'class5_prediction_fraction': float(np.mean(prediction == 5))}
    del model
    torch.cuda.empty_cache()
    return predictions, sensitivity


def evaluate_clips(clips: list[Clip], predictions: np.ndarray) -> dict[str, Any]:
    if not clips:
        return {'count': 0, 'status': 'empty_clean_sensitivity_subset'}
    return evaluate(np.array([clip.label for clip in clips]), predictions,
                    np.array([clip.video_id for clip in clips]),
                    np.array([clip.length for clip in clips]))


def run(config: ProbeConfig = ProbeConfig()) -> None:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    clips = cpu_clips()
    train = [clip for clip in clips if clip.role == 'train']
    dev = [clip for clip in clips if clip.role == 'internal_dev']
    external = [clip for clip in clips if clip.role == 'external_test']
    clean = set(read_json(OUTPUT / 'internal_dev_clean.json')['clean_dev_sample_ids'])
    folder = OUTPUT / 'probes'
    folder.mkdir(exist_ok=True)
    inputs = {kind: sha256(OUTPUT / f'{kind}.protocol.json') for kind in KINDS}
    inputs['split_sha256'] = sha256(ROOT / 'outputs/v4_p01a/cathaction_p01a_split.json')
    input_path = OUTPUT / 'probe_inputs.json'
    if input_path.exists():
        assert read_json(input_path) == inputs
    else:
        atomic_json(input_path, inputs)
    config_path = OUTPUT / 'probe_config.json'
    config_value = json.loads(json.dumps(asdict(config)))
    if config_path.exists():
        assert read_json(config_path) == config_value
    else:
        atomic_json(config_path, asdict(config))
    lock = folder / 'all_groups_locked.json'
    if lock.exists():
        locked = read_json(lock)
        assert locked['config_sha256'] == sha256(config_path)
        assert locked['input_manifest_sha256'] == sha256(input_path)
    else:
        groups = {}
        for representation, pooling in product(KINDS, POOLINGS):
            record = select_group(representation, pooling, train, dev, folder, config)
            groups[record['name']] = record
        locked = {'groups': groups, 'locked_unix': time.time(),
                  'config_sha256': sha256(config_path), 'no_external_selection': True,
                  'input_manifest_sha256': sha256(input_path),
                  'clean_dev_used_for_selection': False,
                  'split_sha256': sha256(ROOT / 'outputs/v4_p01a/cathaction_p01a_split.json'),
                  'clean_mask_sha256': sha256(OUTPUT / 'internal_dev_clean.json')}
        locked['primary_dev_winner'] = max(groups, key=lambda name: groups[name]['dev_macro_f1'])
        atomic_json(lock, locked)
    results = {}
    for name, record in locked['groups'].items():
        _, dev_tau = infer(record, dev, folder, tau_diagnostics=True)
        receipt = folder / f'{name}.external_predictions_once.json'
        if receipt.exists():
            saved = read_json(receipt)
            assert saved['lock_sha256'] == sha256(lock)
            assert saved['sample_ids'] == [clip.sample_id for clip in external]
            prediction = np.asarray(saved['predictions'])
        else:
            prediction, _ = infer(record, external, folder)
            atomic_json(receipt, {'lock_sha256': sha256(lock), 'created_unix': time.time(),
                                  'sample_ids': [clip.sample_id for clip in external],
                                  'predictions': prediction.tolist(), 'inference_attempts': 1})
        dev_prediction = np.asarray(record['dev_predictions'])
        mask = np.array([clip.sample_id in clean for clip in dev])
        value = {'selection': {key: item for key, item in record.items()
                               if key not in ('trials', 'dev_predictions')},
                 'internal_dev': evaluate_clips(dev, dev_prediction),
                 'internal_dev_clean': evaluate_clips([clip for clip in dev
                                                       if clip.sample_id in clean],
                                                      dev_prediction[mask]),
                 'external_test': evaluate_clips(external, prediction)}
        value['fixed_checkpoint_dev_tau_diagnostics'] = dev_tau
        results[name] = value
        atomic_json(folder / f'{name}.metrics.json', value)
    atomic_json(OUTPUT / 'probe_results.json', {'groups': results,
                                               'lock_sha256': sha256(lock)})
    torch.cuda.empty_cache()


if __name__ == '__main__':
    run()
