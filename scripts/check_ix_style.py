"""Enforce ix source style: <=100 chars, no semicolon chaining, complete type annotations."""
from __future__ import annotations

import ast
import io
from pathlib import Path
import sys
import tokenize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def source_errors(text: str, name: str) -> list[str]:
    errors = []
    try:
        tree = ast.parse(text, filename=name)
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (SyntaxError, tokenize.TokenError) as error:
        return [f'{name}: parse error: {error}']
    comment_columns = {token.start[0]: token.start[1]
                       for token in tokens if token.type == tokenize.COMMENT}
    for number, line in enumerate(text.splitlines(), 1):
        comment_only = (number in comment_columns and
                        len(line[:comment_columns[number]].rstrip()) <= 100)
        url_line = 'https://' in line or 'http://' in line
        if len(line) > 100 and not (comment_only or url_line):
            errors.append(f'{name}:{number}: {len(line)} columns >100')
    for token in tokens:
        if token.type == tokenize.OP and token.string == ';':
            errors.append(f'{name}:{token.start[0]}: semicolon statement separator')
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        args += [a for a in (node.args.vararg, node.args.kwarg) if a is not None]
        missing = [a.arg for a in args if a.arg not in ('self', 'cls') and a.annotation is None]
        if missing or node.returns is None:
            errors.append(f'{name}:{node.lineno}: incomplete type annotations: {missing}')
    return errors


def main() -> None:
    paths = sorted((ROOT / 'ix').rglob('*.py'))
    paths += sorted((ROOT / 'tests/ix').rglob('*.py'))
    paths += sorted((ROOT / 'scripts').rglob('*.py'))
    errors = [e for p in paths for e in source_errors(p.read_text(encoding='utf-8'), str(p))]
    for error in errors:
        print(error)
    print(f'Checked {len(paths)} Python files, {len(errors)} violations')
    raise SystemExit(bool(errors))


if __name__ == '__main__':
    main()
