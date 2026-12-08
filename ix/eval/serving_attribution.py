"""2x2 serving drift attribution math: Exact Text, JSON Field, and Motion Slot."""
from __future__ import annotations

from typing import Any


def compare_load(reference: dict[str, Any], load: dict[str, Any]) -> dict[str, Any]:
    baseline = {(row['request_id'], row['repeat']): row for row in reference['rows']}
    texts = fields = field_count = motions = motion_count = 0
    details = []
    for row in load['rows']:
        before = baseline[(row['request_id'], row['repeat'])]
        if row['adapter_id'] != before['adapter_id']:
            raise ValueError('benchmark_adapter_route_changed')
        left, right = before['structured'], row['structured']
        keys = set(left) | set(right)
        matched = sum(key in left and key in right and left[key] == right[key] for key in keys)
        fields += matched
        field_count += len(keys)
        texts += row['text'] == before['text']
        for entity in ('catheter', 'guidewire'):
            if entity in left:
                motion_count += 1
                motions += left[entity]['motion'] == right.get(entity, {}).get('motion')
        details.append({'request_id': row['request_id'], 'repeat': row['repeat'],
                        'reference': before['structured'], 'candidate': right,
                        'exact_text': row['text'] == before['text']})
    return {'exact_text': texts / len(load['rows']), 'json_field_match': fields / field_count,
            'motion_match': motions / max(1, motion_count),
            'text_denominator': len(load['rows']),
            'field_denominator': field_count, 'motion_denominator': motion_count,
            'details': details}


def orthogonal_effects(cell1: float, cell2: float, cell3: float, cell4: float) -> dict[str, float]:
    """Return drift increase in percentage points relative to deterministic baseline cell1."""
    d1, d2, d3, d4 = (1.0 - x for x in (cell1, cell2, cell3, cell4))
    return {
        'capacity_alone_drift_pp': (d2 - d1) * 100.0,
        'prefix_alone_drift_pp': (d3 - d1) * 100.0,
        'interaction_drift_pp': (d4 - d2 - d3 + d1) * 100.0,
    }
