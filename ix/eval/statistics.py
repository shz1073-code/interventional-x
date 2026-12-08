"""Paired significance with explicit units, fixed seed and no SciPy dependency."""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Callable


@dataclass(frozen=True)
class ComparisonConfig:
    repeats: int = 1000
    seed: int = 20261208


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def exact_mcnemar(a_only: int, b_only: int) -> float:
    if min(a_only, b_only) < 0:
        raise ValueError('negative_discordant_count')
    total = a_only + b_only
    if not total:
        return 1.0
    tail = sum(math.comb(total, i) for i in range(min(a_only, b_only) + 1))
    # Integer arithmetic avoids intermediate overflow for large sample sets.
    return min(1.0, (2 * tail) / 2**total)


def paired_bootstrap(a: list[dict[str, Any]], b: list[dict[str, Any]],
                     metric: Callable[[list[dict[str, Any]]], float],
                     config: ComparisonConfig = ComparisonConfig(),
                     cluster_key: str | None = None) -> dict[str, Any]:
    if not a or len(a) != len(b):
        raise ValueError('invalid_paired_samples')
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(a):
        key = str(row[cluster_key]) if cluster_key else str(index)
        groups.setdefault(key, []).append(index)
    units = sorted(groups)
    generator = random.Random(config.seed)
    deltas = []
    for _ in range(config.repeats):
        indices = [i for key in generator.choices(units, k=len(units)) for i in groups[key]]
        deltas.append(metric([b[i] for i in indices]) - metric([a[i] for i in indices]))
    return {'delta_b_minus_a': metric(b) - metric(a),
            'ci95': [percentile(deltas, .025), percentile(deltas, .975)],
            'bootstrap_samples': config.repeats, 'seed': config.seed,
            'bootstrap_unit': cluster_key or 'sample', 'units': len(units)}


def mean_field(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return sum(values) / max(1, len(values))


def macro_f1(rows: list[dict[str, Any]]) -> float:
    result = []
    for label in range(6):
        tp = sum(row['label'] == row['prediction'] == label for row in rows)
        predicted = sum(row['prediction'] == label for row in rows)
        actual = sum(row['label'] == label for row in rows)
        result.append(2 * tp / max(1, predicted + actual))
    return sum(result) / 6
