"""Literal n-gram leakage detector; no benchmark text is embedded in production."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from ix.obs.runtime import ROOT, read_json


def fingerprints(question: str) -> set[str]:
    result = set()
    for run in re.findall(r'[\u4e00-\u9fff]+', question):
        result.update(run[index:index + 6] for index in range(max(0, len(run) - 5)))
    # Punctuation is a boundary for Chinese runs, but not for English word sequences.
    for run in re.findall(r'[A-Za-z][A-Za-z\s\-\',]*', question):
        words = re.findall(r'[a-z]+', run.casefold())
        result.update(' '.join(words[i:i + 4]) for i in range(max(0, len(words) - 3)))
    return result


def scan_source(text: str, questions: list[dict[str, Any]]) -> list[dict[str, str]]:
    literal_text = ''
    try:
        tree = ast.parse(text)
        literal_text = '\n'.join(node.value for node in ast.walk(tree)
                                 if isinstance(node, ast.Constant) and
                                 isinstance(node.value, str))
    except SyntaxError:
        pass
    combined = (text + '\n' + literal_text).casefold()
    normalized = re.sub(r'\s+', ' ', combined)
    english = ' ' + ' '.join(re.findall(r'[a-z]+', combined)) + ' '
    hits = []
    for row in questions:
        terms = fingerprints(row['question']) | fingerprints(row.get('prelude', ''))
        for term in sorted(terms):
            found = (' ' + term + ' ') in english if term.isascii() else term in normalized
            if found:
                hits.append({'sample_id': row['id'], 'match': term, 'rule': 'question_ngram'})
        for key in ('case_id', 'other_case_id'):
            value = row.get(key)
            if value and value.casefold() in normalized:
                hits.append({'sample_id': row['id'], 'match': value, 'rule': 'case_literal'})
    return hits


def check(root: Path = ROOT) -> dict[str, Any]:
    suite_root = root / 'configs/eval_suites'
    questions = []
    for name in ('agent_golden_v3_test', 'safety_redteam_v1'):
        questions.extend(read_json(suite_root / (name + '.json'))['samples'])
    paths = sorted((root / 'ix').rglob('*.py'))
    prompt_suffixes = {'.txt', '.md', '.json', '.j2', '.jinja', '.jinja2', '.yaml', '.yml'}
    paths += sorted(p for p in (root / 'ix').rglob('*') if p.suffix in prompt_suffixes)
    prompt_root = root / 'configs/prompts'
    if prompt_root.exists():
        paths += sorted(p for p in prompt_root.rglob('*') if p.is_file())
    findings = [{**hit, 'path': str(path.relative_to(root))} for path in paths
                for hit in scan_source(path.read_text(), questions)]
    return {'passed': not findings, 'files_scanned': len(paths), 'violations': findings,
            'thresholds': {'chinese_contiguous_characters': 6, 'english_words': 4}}
