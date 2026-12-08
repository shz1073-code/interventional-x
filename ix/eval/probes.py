"""Train-only scaling, dev-only selection and immutable final-test receipts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
import time
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as functional

from ix.data.cathaction import Clip, frozen_clips
from ix.eval.action_metrics import evaluate, from_confusion
from ix.features.motion import load_array
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256


@dataclass(frozen=True)
class ProbeConfig:
    family: str
    representation: str
    pooling: str = 'mean'
    head: str = 'linear'
    loss: str = 'standard'
    learning_rate: float = 0.01
    epochs: int = 60
    hidden_size: int = 64
    seed: int = 42


def aggregate(sequence: np.ndarray, pooling: str) -> np.ndarray:
    sequence = sequence.astype('float32')
    if pooling == 'mean':
        return sequence.mean(0)
    if pooling == 'temporal_diff':
        return np.concatenate([sequence.mean(0), sequence.std(0), sequence[-1] - sequence[0],
                               np.diff(sequence, axis=0).mean(0)])
    raise ValueError(pooling)


def feature_matrix(clips: list[Clip], config: ProbeConfig) -> np.ndarray:
    if config.representation == 'metadata':
        inventory = read_json(ROOT / 'outputs/v4_p01/source_audit.json')['frame_inventory']
        maximum = {video: inventory[video]['last'] for video in {clip.video_id for clip in clips}}
        return np.array([[np.log1p(clip.length), clip.start / maximum[clip.video_id],
                          clip.stop / maximum[clip.video_id]] for clip in clips], dtype='float32')
    if config.representation.startswith('motion'):
        rows = [load_array(clip, 'motion') for clip in clips]
        if config.representation == 'motion_length':
            rows = [np.append(row, np.log1p(clip.length)) for clip, row in zip(clips, rows)]
        return np.asarray(rows, dtype='float32')
    return np.stack([aggregate(load_array(clip, config.representation), config.pooling)
                     for clip in clips])


def quick_f1(y: np.ndarray, prediction: np.ndarray) -> float:
    matrix = np.bincount(y * 6 + prediction, minlength=36).reshape(6, 6)
    return from_confusion(matrix)['macro_f1']


def make_head(dimension: int, config: ProbeConfig) -> nn.Module:
    if config.head == 'linear':
        return nn.Linear(dimension, 6)
    return nn.Sequential(nn.Linear(dimension, config.hidden_size), nn.ReLU(),
                         nn.Linear(config.hidden_size, 6))


def fit_torch(train_x: np.ndarray, train_y: np.ndarray, dev_x: np.ndarray,
              dev_y: np.ndarray, config: ProbeConfig) -> tuple[dict, np.ndarray, float, int]:
    torch.manual_seed(config.seed)
    model = make_head(train_x.shape[1], config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.01)
    x = torch.from_numpy(train_x)
    y = torch.from_numpy(train_y)
    development = torch.from_numpy(dev_x)
    counts = np.bincount(train_y, minlength=6).astype('float32')
    assert np.all(counts > 0)
    prior = torch.from_numpy(counts / counts.sum())
    weights = 1 / prior
    weights /= weights.mean()
    best = -1.0
    best_state = {}
    best_prediction = np.zeros(len(dev_y), dtype=int)
    best_epoch = 0
    for epoch in range(config.epochs):
        model.train()
        permutation = torch.randperm(len(y))
        for indices in permutation.split(256):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indices])
            if config.loss == 'weighted_logit_adjusted':
                logits = logits + prior.log()
            weight = weights if config.loss != 'standard' else None
            loss = functional.cross_entropy(logits, y[indices], weight=weight)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            prediction = model(development).argmax(-1).numpy()
        value = quick_f1(dev_y, prediction)
        if value > best:
            best = value
            best_state = {key: tensor.detach().clone()
                          for key, tensor in model.state_dict().items()}
            best_prediction = prediction.copy()
            best_epoch = epoch + 1
    return best_state, best_prediction, best, best_epoch


def model_groups() -> dict[str, list[ProbeConfig]]:
    groups = {}
    for family, representation in [('B0-b', 'metadata'), ('B1-pure', 'motion'),
                                   ('B1+length', 'motion_length')]:
        for head in ('logistic', 'mlp'):
            name = f'{family}-{head}'
            groups[name] = [ProbeConfig(name, representation, head=head,
                                        loss='weighted', learning_rate=rate)
                            for rate in ([0.1, 1.0, 10.0] if head == 'logistic' else [0.001, 0.01])]
    for representation, pooling, head, loss in product(
        ['gray16', 'trgb8'], ['mean', 'temporal_diff'], ['linear', 'mlp'],
        ['standard', 'weighted', 'weighted_logit_adjusted']
    ):
        name = f'B2-{representation}-{pooling}-{head}-{loss}'
        groups[name] = [ProbeConfig(name, representation, pooling, head, loss, rate)
                        for rate in (0.001, 0.01)]
    return groups


def fit_group(name: str, configs: list[ProbeConfig], train: list[Clip],
              dev: list[Clip], folder: Path) -> dict[str, Any]:
    train_y = np.array([clip.label for clip in train])
    dev_y = np.array([clip.label for clip in dev])
    scaler = StandardScaler()
    train_x = scaler.fit_transform(feature_matrix(train, configs[0])).astype('float32')
    dev_x = scaler.transform(feature_matrix(dev, configs[0])).astype('float32')
    best = -1.0
    record = {}
    state = {}
    trials = []
    for config in configs:
        begin = time.monotonic()
        if config.head == 'logistic':
            model = LogisticRegression(C=config.learning_rate, class_weight='balanced',
                                       max_iter=500, random_state=config.seed)
            model.fit(train_x, train_y)
            prediction = model.predict(dev_x)
            value = quick_f1(dev_y, prediction)
            weights = {'coefficient': model.coef_, 'intercept': model.intercept_}
            epoch = None
        else:
            weights, prediction, value, epoch = fit_torch(train_x, train_y, dev_x, dev_y, config)
        trials.append({'config': asdict(config), 'dev_macro_f1': value,
                       'selected_epoch': epoch, 'seconds': time.monotonic() - begin})
        if value > best:
            best = value
            state = {'model': weights, 'mean': scaler.mean_, 'scale': scaler.scale_}
            record = {'config': asdict(config), 'dev_macro_f1': value, 'epoch': epoch,
                      'dev_predictions': prediction.tolist()}
        print(f'probe {name} lr={config.learning_rate} dev_f1={value:.4f}', flush=True)
    path = folder / f'{name}.pt'
    torch.save(state, path.with_suffix('.pt.tmp'))
    path.with_suffix('.pt.tmp').replace(path)
    record.update(weight_file=path.name, weight_sha256=sha256(path), trials=trials,
                  scaler_fit_role='train', selection_role='internal_dev')
    atomic_json(folder / f'{name}.selection.json', record)
    return record


def infer(record: dict[str, Any], clips: list[Clip], folder: Path) -> np.ndarray:
    config = ProbeConfig(**record['config'])
    path = folder / record['weight_file']
    assert sha256(path) == record['weight_sha256']
    state = torch.load(path, map_location='cpu', weights_only=False)
    features = feature_matrix(clips, config)
    features = ((features - state['mean']) / state['scale']).astype('float32')
    if config.head == 'logistic':
        return (features @ state['model']['coefficient'].T +
                state['model']['intercept']).argmax(-1)
    model = make_head(features.shape[1], config)
    model.load_state_dict(state['model'])
    model.eval()
    with torch.inference_mode():
        return model(torch.from_numpy(features)).argmax(-1).numpy()


def final_evaluate(name: str, record: dict, clips: list[Clip], predictions: np.ndarray,
                   role: str, folder: Path, strict_excluded: set[str]) -> dict[str, Any]:
    path = folder / f'{name}.{role}.json'
    if path.exists():
        previous = read_json(path)
        assert previous['selection_sha256'] == record['selection_sha256']
        return previous
    y = np.array([clip.label for clip in clips])
    videos = np.array([clip.video_id for clip in clips])
    lengths = np.array([clip.length for clip in clips])
    result = {'selection_sha256': record['selection_sha256'],
              'metrics': evaluate(y, predictions, videos, lengths),
              'predictions': [{'sample_id': clip.sample_id, 'video_id': clip.video_id,
                               'label': clip.label, 'prediction': int(prediction)}
                              for clip, prediction in zip(clips, predictions)]}
    if role == 'external_test':
        strict = np.array([clip.video_id not in strict_excluded for clip in clips])
        result['strict_deduplicated'] = (evaluate(y[strict], predictions[strict], videos[strict],
                                                 lengths[strict]) if strict.any()
                                          else {'count': 0, 'status': 'empty_after_exclusions'})
    atomic_json(path, result)
    return result


def run_probes() -> None:
    torch.set_num_threads(4)
    begin = time.monotonic()
    clips = frozen_clips()
    train = [clip for clip in clips if clip.role == 'train']
    dev = [clip for clip in clips if clip.role == 'internal_dev']
    external = [clip for clip in clips if clip.role == 'external_test']
    folder = ROOT / 'outputs/v4_p01/probes'
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / 'all_methods_locked.json'
    groups = model_groups()
    if lock.exists():
        locked = read_json(lock)
    else:
        selected = {}
        for name, configs in groups.items():
            selection = folder / f'{name}.selection.json'
            selected[name] = (read_json(selection) if selection.exists()
                              else fit_group(name, configs, train, dev, folder))
        majority = int(np.bincount([clip.label for clip in train], minlength=6).argmax())
        selected['B0-a'] = {'majority_class': majority,
                            'dev_predictions': [majority] * len(dev)}
        locked = {'locked_unix': time.time(), 'methods': selected,
                  'split_sha256': sha256(ROOT / 'outputs/v4_p01/cathaction_v4_split.json'),
                  'policy': 'all methods frozen before any v4 final external evaluation',
                  'logit_adjustment': 'weighted CE(logits + log(train_prior), y), '
                                      'tau=1, inference uses unadjusted logits',
                  'seed': 42, 'external_used_for_selection': False}
        atomic_json(lock, locked)
    lock_sha = sha256(lock)
    split = read_json(ROOT / 'outputs/v4_p01/cathaction_v4_split.json')
    strict_excluded = set(split['strict_external_excluded_videos'])
    results = {}
    for name, selection in locked['methods'].items():
        selection = {**selection, 'selection_sha256': lock_sha}
        dev_prediction = np.array(selection['dev_predictions'])
        development = final_evaluate(name, selection, dev, dev_prediction, 'internal_dev',
                                     folder, strict_excluded)
        final_path = folder / f'{name}.external_test.json'
        if final_path.exists():
            final = read_json(final_path)
            assert final['selection_sha256'] == lock_sha
        else:
            prediction_path = folder / f'{name}.external_predictions_once.json'
            if prediction_path.exists():
                cached = read_json(prediction_path)
                assert cached['selection_sha256'] == lock_sha
                prediction = np.array(cached['predictions'])
            else:
                prediction = (np.full(len(external), selection['majority_class'])
                              if name == 'B0-a' else infer(selection, external, folder))
                atomic_json(prediction_path, {'selection_sha256': lock_sha,
                                             'predictions': prediction.tolist(),
                                             'created_unix': time.time()})
            final = final_evaluate(name, selection, external, prediction, 'external_test',
                                  folder, strict_excluded)
        results[name] = {'internal_dev': development['metrics'],
                         'external_test': final['metrics'],
                         'strict_external': final['strict_deduplicated']}
    atomic_json(ROOT / 'outputs/v4_p01/baseline_results.json', {
        'results': results, 'lock_sha256': lock_sha, 'seconds_this_stage': time.monotonic() - begin
    })
