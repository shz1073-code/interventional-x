"""Dependency-free AST/token checks for the v4 source boundary."""
from __future__ import annotations

import ast
import io
from pathlib import Path
import tokenize

from ix.obs.runtime import ROOT, atomic_json


def check_source(path: Path) -> list[str]:
    text = path.read_text()
    errors = []
    try:
        ast.parse(text)
    except SyntaxError as error:
        return [f'{path}:{error.lineno}: {error.msg}']
    for index, line in enumerate(text.splitlines(), 1):
        if len(line) > 100:
            errors.append(f'{path}:{index}: line length {len(line)} >100')
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.OP and token.string == ';':
            errors.append(f'{path}:{token.start[0]}: semicolon statement separator')
    return errors


def main() -> None:
    paths = sorted((ROOT / 'ix').rglob('*.py'))
    paths += sorted((ROOT / 'tests').glob('test_v4*.py'))
    errors = [error for path in paths for error in check_source(path)]
    atomic_json(ROOT / 'outputs/v4_p01/style_check.json', {
        'files': len(paths), 'errors': errors, 'status': 'failed' if errors else 'passed',
        'checker': 'stdlib AST, tokenize OP semicolons and <=100 columns'
    })
    print('\n'.join(errors) if errors else f'{len(paths)} files passed')
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
