"""Thirty locked rig/official temporal-head groups on cached visual sequences."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from ix.data.cathaction import Clip
from ix.data.cpu_protocol import cpu_clips
from ix.data.observability import OUTPUT
from ix.eval.action_metrics import score
from ix.features.vlm_vision import KINDS, load_feature
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256
from ix.train.action_probe import (
    adjust_logits, aggregate, evaluate_clips, fit_scaler, quick_f1, save_weights
)

BUDGETS = {'gray4': (KINDS[0], 4), 'gray8': (KINDS[0], 8), 'gray16': (KINDS[0], 16),
           'trgb4': (KINDS[1], 4), 'trgb8': (KINDS[1], 8)}
HEADS = ('H1-MLP-Diff', 'H2-Temporal-1DConv', 'H3-Tiny-Transformer')


@dataclass(frozen=True)
class TemporalConfig:
    epochs: int = 100
    patience: int = 15
    batch_size: int = 128
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    losses: tuple[str, ...] = ('standard', 'balanced')
    taus: tuple[float, ...] = (0.0, 0.5, 1.0)
    feature_dropout: float = 0.1
    noise_std: float = 0.02
    seed: int = 42


def budget_indices(source_frames: int, target_frames: int) -> np.ndarray:
    assert 1 < target_frames <= source_frames
    return np.rint(np.linspace(0, source_frames - 1, target_frames)).astype(int)


def sequence(clip: Clip, budget: str) -> np.ndarray:
    kind, count = BUDGETS[budget]
    value = load_feature(clip, kind).astype('float32')
    value = value[budget_indices(len(value), count)]
    return value / np.maximum(np.linalg.norm(value, axis=1, keepdims=True), 1e-12)


def split_clips(protocol: str) -> dict[str, list[Clip]]:
    clips = cpu_clips()
    if protocol == 'official':
        return {role: [clip for clip in clips if clip.role == source]
                for role, source in (('train', 'train'), ('dev', 'internal_dev'),
                                     ('test', 'external_test'))}
    assert protocol == 'cluster'
    path = OUTPUT / 'rig_cluster_split.json'
    assert sha256(path) == read_json(OUTPUT / 'rig_cluster_split.sha256.json')['sha256']
    split = read_json(path)
    result = {}
    for role in ('train', 'dev', 'test'):
        ids = set(split['partitions'][f'cluster_{role}']['sample_ids'])
        result[role] = [clip for clip in clips if clip.sample_id in ids]
        assert all(clip.role != 'external_test' for clip in result[role])
    assert not {clip.video_id for clip in result['train']} & \
        {clip.video_id for clip in result['test']}
    return result


def feature_matrix(clips: list[Clip], budget: str, head: str) -> np.ndarray:
    rows = [sequence(clip, budget) for clip in clips]
    if head == HEADS[0]:
        return np.stack([aggregate(row, 'TemporalDiffPool', 'raw') for row in rows])
    return np.stack(rows)


def make_head(head: str, dimension: int, frames: int) -> Any:
    import torch
    from torch import nn

    if head == HEADS[0]:
        return nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, 128), nn.GELU(),
                             nn.Dropout(0.3), nn.Linear(128, 6))

    class TemporalConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projection = nn.Conv1d(dimension * 2, 128, 1)
            self.local = nn.Sequential(nn.Conv1d(128, 128, 3, padding=1, groups=128),
                                       nn.Conv1d(128, 128, 1), nn.GELU(), nn.Dropout(0.1),
                                       nn.Conv1d(128, 128, 3, padding=1), nn.GELU())
            self.attention = nn.Linear(128, 1)
            self.classifier = nn.Linear(128, 6)

        def forward(self, value: Any) -> Any:
            difference = torch.cat([torch.zeros_like(value[:, :1]),
                                     value[:, 1:] - value[:, :-1]], dim=1)
            channels = torch.cat([value, difference], -1).transpose(1, 2)
            encoded = self.local(self.projection(channels))
            encoded = encoded.transpose(1, 2)
            weights = self.attention(encoded).softmax(dim=1)
            return self.classifier((encoded * weights).sum(dim=1))

    class TinyTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.projection = nn.Linear(dimension, 192)
            self.cls = nn.Parameter(torch.zeros(1, 1, 192))
            self.position = nn.Parameter(torch.randn(1, frames + 1, 192) * 0.02)
            layer = nn.TransformerEncoderLayer(192, 4, 384, dropout=0.1, activation='gelu',
                                                batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.classifier = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 6))

        def forward(self, value: Any) -> Any:
            encoded = self.projection(value)
            encoded = torch.cat([self.cls.expand(len(value), -1, -1), encoded], 1)
            encoded = self.encoder(encoded + self.position)
            return self.classifier(encoded[:, 0])

    if head == HEADS[1]:
        return TemporalConv()
    if head == HEADS[2]:
        return TinyTransformer()
    raise ValueError(head)


def fit(train_x: np.ndarray, labels: np.ndarray, dev_x: np.ndarray, targets: np.ndarray,
         head: str, frames: int, loss_mode: str, config: TemporalConfig
         ) -> tuple[list[dict[str, Any]], dict[float, Any]]:
    import torch
    from torch.nn import functional as functional

    torch.manual_seed(config.seed)
    model = make_head(head, train_x.shape[-1], frames).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    x = torch.from_numpy(train_x).cuda()
    y = torch.from_numpy(labels).cuda()
    dev = torch.from_numpy(dev_x).cuda()
    prior = np.bincount(labels, minlength=6).astype('float32')
    prior /= prior.sum()
    weight = torch.from_numpy(1 / (6 * prior)).cuda() if loss_mode == 'balanced' else None
    best = {tau: -1.0 for tau in config.taus}
    records = {}
    states = {}
    last_improved = 0
    start = time.monotonic()
    for epoch in range(config.epochs):
        model.train()
        order = torch.randperm(len(labels), device='cuda')
        for indices in order.split(config.batch_size):
            augmented = functional.dropout(x[indices], p=config.feature_dropout, training=True)
            augmented = augmented + torch.randn_like(augmented) * config.noise_std
            optimizer.zero_grad(set_to_none=True)
            loss = functional.cross_entropy(model(augmented), y[indices], weight=weight)
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            logits = np.concatenate([model(chunk).cpu().numpy()
                                      for chunk in dev.split(config.batch_size)])
        improved = False
        for tau in config.taus:
            prediction = adjust_logits(logits, prior, tau).argmax(1)
            value = quick_f1(targets, prediction)
            if value > best[tau]:
                best[tau] = value
                records[tau] = {'tau': tau, 'dev_macro_f1': value, 'epoch': epoch + 1,
                                'dev_predictions': prediction.tolist(), 'loss': loss_mode}
                states[tau] = {name: value.detach().cpu().clone()
                               for name, value in model.state_dict().items()}
                improved = True
        if improved:
            last_improved = epoch
        if epoch - last_improved >= config.patience:
            break
    for row in records.values():
        row.update(epochs_run=epoch + 1, fit_seconds=time.monotonic() - start,
                   parameters=sum(value.numel() for value in model.parameters()))
    del model, optimizer, x, y, dev
    torch.cuda.empty_cache()
    return [records[tau] for tau in config.taus], states


def select(protocol: str, budget: str, head: str, folder: Path,
            config: TemporalConfig) -> dict[str, Any]:
    name = f'{protocol}__{budget}__{head}'
    path = folder / f'{name}.selection.json'
    if path.exists():
        record = read_json(path)
        assert sha256(folder / record['weight_file']) == record['weight_sha256']
        return record
    data = split_clips(protocol)
    raw = feature_matrix(data['train'], budget, head)
    raw_dev = feature_matrix(data['dev'], budget, head)
    mean, scale = fit_scaler(raw.reshape(-1, raw.shape[-1]))
    train_x = ((raw - mean) / scale).astype('float32')
    dev_x = ((raw_dev - mean) / scale).astype('float32')
    labels = np.array([clip.label for clip in data['train']])
    target = np.array([clip.label for clip in data['dev']])
    trials = []
    best = -1.0
    selected = {}
    for loss in config.losses:
        candidates, states = fit(train_x, labels, dev_x, target, head, BUDGETS[budget][1],
                                 loss, config)
        for row in candidates:
            trials.append(row)
            if row['dev_macro_f1'] > best:
                best = row['dev_macro_f1']
                selected = dict(row)
                save_weights(folder / f'{name}.pt', {'model': states[row['tau']],
                             'mean': mean, 'scale': scale, 'dimension': train_x.shape[-1],
                             'prior': np.bincount(labels, minlength=6).astype('float32') /
                                      len(labels)})
    selected.update(name=name, protocol=protocol, budget=budget, head=head, trials=trials,
                    weight_file=f'{name}.pt', weight_sha256=sha256(folder / f'{name}.pt'),
                    scaler_fit_role='train' if protocol == 'official' else 'cluster_train',
                    config=json.loads(json.dumps(asdict(config))))
    atomic_json(path, selected)
    print('selected', name, best, selected['loss'], selected['tau'], flush=True)
    return selected


def load_head(record: dict[str, Any], folder: Path) -> tuple[Any, dict[str, Any]]:
    import torch

    path = folder / record['weight_file']
    assert sha256(path) == record['weight_sha256']
    state = torch.load(path, map_location='cpu', weights_only=False)
    model = make_head(record['head'], state['dimension'],
                      BUDGETS[record['budget']][1]).cuda().eval()
    model.load_state_dict(state['model'])
    return model, state


def infer(record: dict[str, Any], clips: list[Clip], folder: Path) -> np.ndarray:
    import torch

    model, state = load_head(record, folder)
    features = feature_matrix(clips, record['budget'], record['head'])
    features = ((features - state['mean']) / state['scale']).astype('float32')
    with torch.inference_mode():
        logits = np.concatenate([model(chunk.cuda()).cpu().numpy()
                                  for chunk in torch.from_numpy(features).split(128)])
    result = adjust_logits(logits, state['prior'], record['tau']).argmax(1)
    del model
    torch.cuda.empty_cache()
    return result


def metrics(clips: list[Clip], prediction: np.ndarray, protocol: str) -> dict[str, Any]:
    result = evaluate_clips(clips, prediction)
    if protocol == 'cluster' and clips:
        mapping = read_json(OUTPUT / 'rig_cluster_split.json')['video_cluster']
        rig = score(np.array([clip.label for clip in clips]), prediction,
                     np.array([mapping[clip.video_id] for clip in clips]))
        result['rig_cluster_macro_f1_ci95'] = rig['macro_f1_ci95']
        result['rig_clusters'] = rig['videos']
    return result


def run(config: TemporalConfig = TemporalConfig()) -> None:
    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = OUTPUT / 'temporal_heads'
    folder.mkdir(exist_ok=True)
    lock = folder / 'all_groups_locked.json'
    if lock.exists():
        locked = read_json(lock)
    else:
        records = {}
        for protocol, budget, head in product(('cluster', 'official'), BUDGETS, HEADS):
            value = select(protocol, budget, head, folder, config)
            records[value['name']] = value
        locked = {'groups': records, 'locked_unix': time.time(), 'external_selection': False,
                  'split_sha256': sha256(OUTPUT / 'rig_cluster_split.json'),
                  'config': asdict(config)}
        locked['dev_winners_by_budget'] = {
            f'{protocol}__{budget}': max(
                [name for name, row in records.items()
                 if row['protocol'] == protocol and row['budget'] == budget],
                key=lambda name: records[name]['dev_macro_f1'])
            for protocol, budget in product(('cluster', 'official'), BUDGETS)
        }
        atomic_json(lock, locked)
    observation = read_json(OUTPUT / 'observability_audit.json')
    observable = set(observation['external_observable_sample_ids'])
    results = {}
    for name, record in locked['groups'].items():
        data = split_clips(record['protocol'])
        receipt = folder / f'{name}.test_predictions_once.json'
        if receipt.exists():
            saved = read_json(receipt)
            assert saved['lock_sha256'] == sha256(lock)
            prediction = np.asarray(saved['predictions'])
        else:
            prediction = infer(record, data['test'], folder)
            atomic_json(receipt, {'lock_sha256': sha256(lock), 'created_unix': time.time(),
                                 'sample_ids': [clip.sample_id for clip in data['test']],
                                 'predictions': prediction.tolist(), 'inference_attempts': 1})
        value = {'selection': {key: item for key, item in record.items()
                               if key not in ('trials', 'dev_predictions')},
                 'dev': metrics(data['dev'], np.asarray(record['dev_predictions']),
                                record['protocol']),
                 'test': metrics(data['test'], prediction, record['protocol'])}
        if record['protocol'] == 'official':
            mask = np.array([clip.sample_id in observable for clip in data['test']])
            value['external_observable'] = metrics(
                [clip for clip in data['test'] if clip.sample_id in observable],
                prediction[mask], 'official')
        results[name] = value
        atomic_json(folder / f'{name}.metrics.json', value)
    atomic_json(OUTPUT / 'temporal_results.json', results)
    torch.cuda.empty_cache()


if __name__ == '__main__':
    run()
