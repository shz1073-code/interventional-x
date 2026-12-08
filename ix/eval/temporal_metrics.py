"""Class-aware temporal AP and class-agnostic proposal quality, without test fitting."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from ix.vision.temporal_localization import temporal_iou


def average_precision(targets: list[dict[str, Any]], predictions: list[dict[str, Any]],
                      threshold: float) -> tuple[float, float]:
    if not targets:
        return 0.0, 0.0
    by_video: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(targets):
        by_video[row['video_id']].append(index)
    matched = set()
    flags = []
    for prediction in sorted(predictions, key=lambda row: -row['score']):
        candidates = [(temporal_iou(prediction, targets[index]), index)
                      for index in by_video[prediction['video_id']] if index not in matched]
        best = max(candidates, default=(0, -1))
        hit = best[0] >= threshold
        flags.append(hit)
        if hit:
            matched.add(best[1])
    if not flags:
        return 0.0, 0.0
    correct = np.cumsum(flags)
    precision = correct / np.arange(1, len(flags) + 1)
    recall = correct / len(targets)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = np.sum(np.diff(np.r_[0, recall]) * envelope)
    return float(ap), len(matched) / len(targets)


def detection_metrics(targets: list[dict[str, Any]], predictions: list[dict[str, Any]],
                      labels: tuple[int, ...] = (0, 1, 2, 3, 4)) -> dict[str, Any]:
    result = {}
    recalls = []
    for threshold in (0.3, 0.5, 0.7):
        per_class = {}
        for label in labels:
            truth = [row for row in targets if row['label'] == label]
            predicted = [row for row in predictions if row['label'] == label]
            ap, recall = average_precision(truth, predicted, threshold)
            per_class[str(label)] = {'ap': ap, 'recall': recall, 'support': len(truth)}
            recalls.append(recall)
        result[str(threshold)] = {'mAP': float(np.mean([r['ap'] for r in per_class.values()])),
                                  'per_class': per_class}
    result['macro_ar'] = float(np.mean(recalls))
    result['targets'] = len(targets)
    result['predictions'] = len(predictions)
    return result


def with_bootstrap(targets: list[dict[str, Any]], predictions: list[dict[str, Any]],
                   videos: list[str], repeats: int = 1000) -> dict[str, Any]:
    result = detection_metrics(targets, predictions)
    by_video = {video: ([row for row in targets if row['video_id'] == video],
                        [row for row in predictions if row['video_id'] == video])
                for video in videos}
    rng = np.random.default_rng(20261208)
    samples = []
    for _ in range(repeats):
        truths = []
        outputs = []
        for position, video in enumerate(rng.choice(videos, len(videos), replace=True)):
            truth, predicted = by_video[video]
            truths.extend({**row, 'video_id': str(position)} for row in truth)
            outputs.extend({**row, 'video_id': str(position)} for row in predicted)
        metric = detection_metrics(truths, outputs)
        samples.append([metric[str(value)]['mAP'] for value in (0.3, 0.5, 0.7)])
    for index, threshold in enumerate((0.3, 0.5, 0.7)):
        result[str(threshold)]['ci95'] = np.percentile(np.array(samples)[:, index],
                                                      [2.5, 97.5]).tolist()
    agnostic_truth = [{**row, 'label': 0} for row in targets]
    unique = {}
    for row in predictions:
        key = (row['video_id'], row['start'], row['stop'])
        if key not in unique or row['score'] > unique[key]['score']:
            unique[key] = row
    agnostic_pred = [{**row, 'label': 0} for row in unique.values()]
    result['proposal_class_agnostic'] = detection_metrics(agnostic_truth, agnostic_pred, (0,))
    result['bootstrap'] = {'unit': 'video_id', 'repeats': repeats, 'seed': 20261208,
                            'videos': len(videos)}
    return result
