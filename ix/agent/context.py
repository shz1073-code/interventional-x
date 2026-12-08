"""Budget planning context separately from persisted full tool results."""
from __future__ import annotations

import json
from typing import Any, Protocol

from ix.tools.base import ToolResult


class Tokenizer(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


def bounded_context(question: str, history: list[dict[str, Any]], facts: list[dict[str, str]],
                    max_chars: int, tokenizer: Tokenizer | None = None,
                    max_tokens: int | None = None
                    ) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, int]]:
    if tokenizer is not None and (max_tokens is None or max_tokens < 256):
        raise ValueError('explicit_token_budget_required')
    budget = max_tokens if tokenizer is not None else max_chars
    assert budget is not None
    reserve = min(2048, budget // 4)
    limit = budget - reserve
    selected_history = list(history)
    kept = []

    def length(items: list[dict[str, str]]) -> int:
        text = json.dumps({'question': question, 'history': selected_history,
                           'facts': items}, ensure_ascii=False)
        return len(tokenizer.encode(text, add_special_tokens=False)) if tokenizer else len(text)

    while selected_history and length([]) > limit // 2:
        selected_history.pop(0)
    if length([]) > limit:
        raise ValueError('question_exceeds_context_budget')
    for fact in facts:
        if length(kept + [fact]) <= limit:
            kept.append(fact)
    unit = 'tokens' if tokenizer else 'chars'
    return selected_history, kept, {f'context_{unit}': length(kept), f'reserved_{unit}': reserve,
        'dropped_history_turns': len(history) - len(selected_history),
        'dropped_facts': len(facts) - len(kept)}


def planning_result(result: ToolResult) -> dict[str, Any]:
    data = result.data or {}
    facts = data.get('facts', [])[:2]
    return {'name': result.name, 'status': result.status, 'error_code': result.error_code,
            'facts': [{key: str(value)[:300] for key, value in fact.items()}
                      for fact in facts if isinstance(fact, dict)],
            'candidate_windows': [{'frame_range': row.get('frame_range')}
                                  for row in data.get('candidate_windows', [])[:4]],
            'observability': data.get('observability', {}).get('status')}
