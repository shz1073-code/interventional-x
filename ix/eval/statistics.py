"""Paired significance with explicit units, fixed seed, and zero SciPy dependency."""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Callable, Iterable


@dataclass(frozen=True)
class ComparisonConfig:
    repeats: int = 1000
    seed: int = 20261208


def percentile(values: list[float], probability: float) -> float | None:
    if not math.isfinite(probability) or not (0.0 <= probability <= 1.0):
        raise ValueError(f'invalid_percentile_probability:{probability}')
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def exact_mcnemar(a_only: int, b_only: int) -> float:
    """Exact two-sided binomial McNemar p-value (exact integer for n<=1000, log-space above)."""
    if min(a_only, b_only) < 0:
        raise ValueError('negative_discordant_count')
    total = a_only + b_only
    if not total:
        return 1.0
    k = min(a_only, b_only)
    if total <= 1000:
        tail = sum(math.comb(total, i) for i in range(k + 1))
        return min(1.0, (2 * tail) / (2 ** total))
    log_n_fact = math.lgamma(total + 1)
    log_half_n = total * math.log(2.0)
    log_terms = [
        log_n_fact - math.lgamma(i + 1) - math.lgamma(total - i + 1) - log_half_n
        for i in range(k + 1)
    ]
    max_log = max(log_terms)
    log_tail = max_log + math.log(sum(math.exp(t - max_log) for t in log_terms))
    log_p = math.log(2.0) + log_tail
    if log_p >= 0.0:
        return 1.0
    return min(1.0, math.exp(log_p))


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
    return {
        'delta_b_minus_a': metric(b) - metric(a),
        'ci95': [percentile(deltas, 0.025), percentile(deltas, 0.975)],
        'bootstrap_samples': config.repeats,
        'seed': config.seed,
        'bootstrap_unit': cluster_key or 'sample',
        'units': len(units),
    }


def mean_field(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return sum(values) / max(1, len(values))


def macro_f1(
    rows: list[dict[str, Any]],
    num_classes: int | None = 6,
    *,
    labels: Iterable[Any] | None = None,
) -> float:
    if labels is not None:
        label_set = list(dict.fromkeys(labels))
    elif num_classes is not None:
        if num_classes < 1:
            raise ValueError('invalid_num_classes')
        label_set = list(range(num_classes))
    else:
        seen: dict[Any, None] = {}
        for row in rows:
            seen[row['label']] = None
            seen[row['prediction']] = None
        label_set = list(seen.keys())
    if not label_set:
        return 0.0
    scores: list[float] = []
    for label in label_set:
        tp = sum(row['label'] == label and row['prediction'] == label for row in rows)
        predicted = sum(row['prediction'] == label for row in rows)
        actual = sum(row['label'] == label for row in rows)
        scores.append(2.0 * tp / max(1, predicted + actual))
    return sum(scores) / len(label_set)
