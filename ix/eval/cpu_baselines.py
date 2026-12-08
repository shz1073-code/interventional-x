"""Five CPU-only baselines with train-fitted scaling and locked test predictions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ix.data.cathaction import Clip
from ix.data.cpu_protocol import cpu_clips
from ix.eval.action_metrics import evaluate, from_confusion
from ix.features.motion_profile import load_features
from ix.obs.cpu_runtime import OUTPUT
from ix.obs.runtime import atomic_json, read_json, sha256


@dataclass(frozen=True)
class BaselineConfig:
    regularization_c: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    weights: tuple[str, ...] = ('standard', 'balanced')
    seed: int = 42
    max_iterations: int = 1000


def metadata_features(clips: list[Clip], position: bool) -> np.ndarray:
    inventory = read_json(OUTPUT / 'source_audit.json')['frame_inventory']
    rows = []
    for clip in clips:
        row = [float(clip.length), float(np.log1p(clip.length))]
        if position:
            first = inventory[clip.video_id]['first']
            last = inventory[clip.video_id]['last']
            denominator = max(last - first, 1)
            row += [(clip.start - first) / denominator, (clip.stop - first) / denominator]
        rows.append(row)
    return np.asarray(rows, dtype='float64')


def design_matrix(clips: list[Clip], method: str) -> np.ndarray:
    if method == 'B0-b1':
        return metadata_features(clips, position=False)
    if method == 'B0-b2':
        return metadata_features(clips, position=True)
    motion = np.stack([load_features(clip) for clip in clips])
    if method == 'B1-pure':
        return motion.astype('float64')
    if method == 'B1+meta':
        return np.concatenate([motion, metadata_features(clips, position=True)], axis=1)
    raise ValueError(method)


def macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    matrix = np.bincount(labels * 6 + predictions, minlength=36).reshape(6, 6)
    return from_confusion(matrix)['macro_f1']


def fit_method(method: str, train: list[Clip], dev: list[Clip], folder: Path,
               config: BaselineConfig) -> dict[str, Any]:
    scaler = StandardScaler()
    x = scaler.fit_transform(design_matrix(train, method))
    development = scaler.transform(design_matrix(dev, method))
    y = np.array([clip.label for clip in train])
    target = np.array([clip.label for clip in dev])
    best = -1.0
    selected = {}
    trials = []
    for weight in config.weights:
        for regularization in config.regularization_c:
            model = LogisticRegression(C=regularization,
                                       class_weight=None if weight == 'standard' else 'balanced',
                                       max_iter=config.max_iterations, random_state=config.seed)
            model.fit(x, y)
            assert np.array_equal(model.classes_, np.arange(6))
            prediction = model.predict(development)
            value = macro_f1(target, prediction)
            trial = {'C': regularization, 'class_weight': weight, 'dev_macro_f1': value,
                     'iterations': model.n_iter_.tolist()}
            trials.append(trial)
            print(f'{method} C={regularization} weight={weight} dev_F1={value:.5f}', flush=True)
            if value > best:
                best = value
                selected = {'method': method, 'C': regularization, 'class_weight': weight,
                            'dev_macro_f1': value, 'dev_predictions': prediction.tolist(),
                            'dimension': x.shape[1], 'mean': scaler.mean_.tolist(),
                            'scale': scaler.scale_.tolist(), 'coefficient': model.coef_.tolist(),
                            'intercept': model.intercept_.tolist(),
                            'scaler_fit_role': 'train', 'selection_role': 'internal_dev'}
    selected['trials'] = trials
    selected['training_ids_sha256'] = __import__('hashlib').sha256(
        '\n'.join(clip.sample_id for clip in train).encode()
    ).hexdigest()
    atomic_json(folder / f'{method}.selection.json', selected)
    return selected


def predict(record: dict[str, Any], clips: list[Clip]) -> np.ndarray:
    if record['method'] == 'B0-a':
        return np.full(len(clips), record['majority_class'], dtype=int)
    matrix = design_matrix(clips, record['method'])
    matrix = (matrix - np.asarray(record['mean'])) / np.asarray(record['scale'])
    return (matrix @ np.asarray(record['coefficient']).T +
            np.asarray(record['intercept'])).argmax(1)


def final_predictions(record: dict[str, Any], clips: list[Clip], folder: Path,
                      lock_sha: str) -> np.ndarray:
    path = folder / f'{record["method"]}.external_predictions_once.json'
    if path.exists():
        saved = read_json(path)
        assert saved['selection_sha256'] == lock_sha
        assert saved['sample_ids'] == [clip.sample_id for clip in clips]
        return np.asarray(saved['predictions'], dtype=int)
    values = predict(record, clips)
    atomic_json(path, {'selection_sha256': lock_sha, 'created_unix': time.time(),
                      'sample_ids': [clip.sample_id for clip in clips],
                      'predictions': values.tolist(), 'inference_attempts': 1})
    return values


def evaluate_role(clips: list[Clip], prediction: np.ndarray) -> dict[str, Any]:
    return evaluate(np.array([clip.label for clip in clips]), prediction,
                    np.array([clip.video_id for clip in clips]),
                    np.array([clip.length for clip in clips]))


def run_baselines(config: BaselineConfig = BaselineConfig()) -> None:
    clips = cpu_clips()
    train = [clip for clip in clips if clip.role == 'train']
    dev = [clip for clip in clips if clip.role == 'internal_dev']
    external = [clip for clip in clips if clip.role == 'external_test']
    folder = OUTPUT / 'baselines'
    folder.mkdir(exist_ok=True)
    lock = folder / 'all_methods_locked.json'
    if lock.exists():
        locked = read_json(lock)
        assert locked['split_sha256'] == sha256(OUTPUT / 'cathaction_p01a_split.json')
    else:
        majority = int(np.bincount([clip.label for clip in train], minlength=6).argmax())
        assert majority == 5
        methods = {'B0-a': {'method': 'B0-a', 'majority_class': majority,
                            'dev_predictions': [majority] * len(dev)}}
        for method in ('B0-b1', 'B0-b2', 'B1-pure', 'B1+meta'):
            methods[method] = fit_method(method, train, dev, folder, config)
        locked = {'methods': methods, 'locked_unix': time.time(), 'config': asdict(config),
                  'split_sha256': sha256(OUTPUT / 'cathaction_p01a_split.json'),
                  'no_external_selection': True, 'inference': 'CPU sklearn logistic only',
                  'historical_test_access': 'Previous P0-1 outputs are not inputs to selection'}
        atomic_json(lock, locked)
    results = {}
    for method, record in locked['methods'].items():
        receipt = folder / f'{method}.metrics.json'
        if receipt.exists():
            value = read_json(receipt)
            assert value['selection_sha256'] == sha256(lock)
        else:
            predictions = final_predictions(record, external, folder, sha256(lock))
            value = {'selection_sha256': sha256(lock),
                     'internal_dev': evaluate_role(dev, np.array(record['dev_predictions'])),
                     'external_test': evaluate_role(external, predictions),
                     'external_cases': [{'sample_id': clip.sample_id,
                                         'video_id': clip.video_id, 'label': clip.label,
                                         'prediction': int(prediction)}
                                        for clip, prediction in zip(external, predictions)]}
            atomic_json(receipt, value)
        results[method] = value
    atomic_json(OUTPUT / 'baseline_results.json', {'results': results,
                                                 'locked_sha256': sha256(lock)})
