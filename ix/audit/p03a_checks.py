"""Static source constraints preventing case literals, regex routers, and monkey patches."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ix.obs.runtime import ROOT, read_json


@dataclass(frozen=True)
class SourceCheckConfig:
    constraints: Path = ROOT / 'configs/p03a_source_constraints.json'


def check(config: SourceCheckConfig = SourceCheckConfig()) -> dict[str, Any]:
    constraints = read_json(config.constraints)
    findings = []
    files = sorted((ROOT / 'ix').rglob('*.py'))
    for path in files:
        text = path.read_text(encoding='utf-8')
        for group, values in constraints.items():
            for value in values:
                if value.casefold() in text.casefold():
                    findings.append({'path': str(path.relative_to(ROOT)), 'rule': group,
                                     'value': value})
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(target, ast.Attribute) and target.attr == 'generate'
                       for target in targets):
                    findings.append({'path': str(path.relative_to(ROOT)),
                                     'rule': 'generate_monkey_patch', 'line': node.lineno})
    intent = ROOT / 'ix/agent/intent.py'
    if any(isinstance(node, ast.Import) and any(alias.name == 're' for alias in node.names)
           for node in ast.walk(ast.parse(intent.read_text(encoding='utf-8')))):
        findings.append({'rule': 'regex_router_not_allowed'})
    return {'files_scanned': len(files), 'violations': findings, 'passed': not findings}


if __name__ == '__main__':
    result = check()
    print(result)
    raise SystemExit(not result['passed'])
