"""Read-only AST import closure and inherited method ownership report."""
from __future__ import annotations

import ast
from collections import Counter, deque
from pathlib import Path
from typing import Any

from ix.obs.runtime import ROOT, atomic_json, sha256

ENTRIES = ['scripts/serve_v32.py', 'demos/interventional_x/mcp_server.py',
           'demos/interventional_x/enterprise_agent.py']

RESPONSIBILITIES = {
    'enterprise_agent.py': {
        '__init__': 'Select HF/remote backend, instrument generation, resident retrieval',
        'classify_intent': 'Explicit requirement rule or constrained JSON intent decision',
        '_instrument_hf': 'Collect HF TTFT, TPOT and completion-token metrics',
        'route': 'Remote constrained routing or inherited HF routing, repeated-tool stop',
        'generate': 'Remote/HF dispatch with deterministic response language',
        'repair_answer': 'Remote/HF structured-answer repair dispatch',
        'close': 'Release resident retrieval and remote backend resources',
        'retrieve': 'Use resident retrieval with the original ranking question',
        'mask_tools': 'Restrict available tools according to request intent',
        'run_with_context': 'Intent policy, compliance gate, claim verification, local repair'
    },
    'agent_v2.py': {
        'run': 'Bind original question for retrieval and expose unified engineering modules',
        'retrieve': 'empty_then_intent recovery and persistent retrieval result',
        'run_with_context': 'Bind case/session context, reject concurrent requests, cleanup',
        'with_history': 'Inject bounded session history and persist prompt snapshots',
        'route': 'Repeated-rejection termination and one routing retry',
        'generate': 'Apply response language/history to answers, preserve vision prompts',
        'repair_answer': 'Apply language/history to structured repair'
    },
    'agent_video_workbench_retrieval.py': {
        'repair_answer': 'Disable description adapter for structured text answer repair',
        'retrieve': 'Base medical-reference retrieval tool boundary',
        'route': 'Model tool routing with structured-output constraints',
        'run': 'Main bounded tool loop, video observations, retrieval, answer checks/fallback'
    },
    'video_qa.py': {
        '__init__': 'Verify and load Qwen base, frozen visual-description LoRA and processor',
        'generate': 'Context budget, tokenization, HF generation and latency measurement',
        'run': 'Read frames, generate structured visual description and video QA'
    }
}


def resolve_module(name: str, caller: Path, level: int = 0) -> Path | None:
    if level:
        base = caller.parent
        for _ in range(level - 1):
            base = base.parent
        candidates = [base / name.replace('.', '/')]
    else:
        candidates = [ROOT / name.replace('.', '/'), caller.parent / name.replace('.', '/'),
                      ROOT / 'scripts' / name.replace('.', '/'),
                      ROOT / 'demos/interventional_x' / name.replace('.', '/')]
    for candidate in candidates:
        for path in (candidate.with_suffix('.py'), candidate / '__init__.py'):
            if path.is_file() and path.resolve().is_relative_to(ROOT):
                return path
    return None


def imports(path: Path) -> tuple[list[Path], list[dict]]:
    tree = ast.parse(path.read_text())
    resolved = []
    dynamic = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found = resolve_module(alias.name, path)
                if found:
                    resolved.append(found)
        elif isinstance(node, ast.ImportFrom):
            found = resolve_module(node.module or '', path, node.level)
            if found:
                resolved.append(found)
            for alias in node.names:
                module = '.'.join(filter(None, [node.module, alias.name]))
                submodule = resolve_module(module, path, node.level)
                if submodule:
                    resolved.append(submodule)
        elif isinstance(node, ast.Call):
            function = ast.unparse(node.func)
            if function in ('__import__', 'importlib.import_module'):
                argument = node.args[0] if node.args else None
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    found = resolve_module(argument.value, path)
                    if found:
                        resolved.append(found)
                else:
                    dynamic.append({'line': node.lineno, 'call': ast.unparse(node)})
    return sorted(set(resolved)), dynamic


def build_blueprint() -> dict[str, Any]:
    queue = deque(ROOT / entry for entry in ENTRIES)
    graph = {}
    dynamic = {}
    classes = {}
    while queue:
        path = queue.popleft()
        relative = str(path.relative_to(ROOT))
        if relative in graph:
            continue
        dependencies, unresolved = imports(path)
        graph[relative] = [str(item.relative_to(ROOT)) for item in dependencies]
        if unresolved:
            dynamic[relative] = unresolved
        queue.extend(dependencies)
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                methods = {item.name: {'line': item.lineno, 'doc': ast.get_docstring(item),
                                       'signature': ast.unparse(item.args)}
                           for item in node.body
                           if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))}
                classes[f'{relative}:{node.name}'] = {
                    'bases': [ast.unparse(base) for base in node.bases], 'methods': methods,
                    'doc': ast.get_docstring(node)
                }
    all_files = [path for folder in ('scripts', 'demos/interventional_x')
                 for path in (ROOT / folder).rglob('*.py')]
    archived = sorted(str(path.relative_to(ROOT)) for path in all_files
                      if 'archive' in path.relative_to(ROOT).parts)
    candidates = sorted(str(path.relative_to(ROOT)) for path in all_files
                        if str(path.relative_to(ROOT)) not in graph
                        and str(path.relative_to(ROOT)) not in archived)
    candidate_counts = dict(Counter(str(Path(path).parent) for path in candidates))
    result = {'entrypoints': ENTRIES, 'reachable': graph, 'dynamic_unresolved': dynamic,
              'unreachable_candidates': candidates, 'classes': classes,
              'archive_candidate_counts_by_directory': candidate_counts,
              'already_archived': archived,
              'source_sha256': {name: sha256(ROOT / name) for name in graph},
              'archive_status': 'candidates only, may be CLI/offline entrypoints, no files moved'}
    atomic_json(ROOT / 'outputs/v4_p01/dependency_graph.json', result)
    lines = ['# v4 P0-3 read-only refactor blueprint', '',
             f'Entrypoints: {", ".join(ENTRIES)}.', '',
             f'Reachable local Python modules: {len(graph)}. Offline/archive candidates: '
             f'{len(candidates)}. No old files moved.', '',
             f'Candidate counts by directory: {candidate_counts}.', '',
             f'Already in an archive directory: {len(archived)} files, counted separately.', '',
             'AST closure includes imports inside functions and literal dynamic imports. '
             'Subprocess paths, shell commands, runtime registries and nonliteral imports '
             'need runtime confirmation before any archive action.', '',
             '## Inheritance and method responsibilities', '']
    target_files = list(RESPONSIBILITIES)
    chain = []
    for filename in target_files:
        chain.extend((key, record) for key, record in classes.items()
                     if key.split(':')[0].endswith(filename))
    for position, (key, record) in enumerate(chain):
        filename = Path(key.split(':')[0]).name
        lines.extend([f'### {key}', '', f'Bases: {", ".join(record["bases"])}', '',
                      '| Method | Line | Responsibility / signature |', '|---|---:|---|'])
        for name, method in record['methods'].items():
            text = RESPONSIBILITIES[filename].get(name, method['doc'] or method['signature'])
            text = text.replace('\n', ' ').replace('|', '/')
            owners = [other for other, value in chain[position + 1:] if name in value['methods']]
            suffix = f' Overrides: {owners[0]}' if owners else ' Introduced at this layer.'
            lines.append(f'| `{name}` | {method["line"]} | {text}{suffix} |')
        lines.append('')
    lines.extend(['## Reachable import graph', '', '```text'])
    for caller, targets in sorted(graph.items()):
        lines.append(caller)
        lines.extend(f'  -> {target}' for target in targets)
    lines.extend(['```', '', '## Unreachable candidates (not deletion authorization)', '',
                  *[f'- `{path}`' for path in candidates], '',
                  'Machine-readable complete method/source-line inventory: '
                  '`outputs/v4_p01/dependency_graph.json`.'])
    (ROOT / 'reports/v4_p03_refactor_blueprint.md').write_text('\n'.join(lines) + '\n')
    return result
