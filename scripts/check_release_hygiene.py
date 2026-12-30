"""Verify zero host paths, secrets, or disallowed artifacts exist in the repo."""
from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = (
    re.compile(r'/home/[a-zA-Z0-9._-]+/'),
    re.compile(r'/Users/[a-zA-Z0-9._-]+/'),
    re.compile(r'[A-Za-z]:\\Users\\[a-zA-Z0-9._-]+\\'),
    re.compile(r'/media/[a-zA-Z0-9._-]+/'),
    re.compile(r'/mnt/[a-zA-Z0-9._-]+/'),
    re.compile(r'ghp_[A-Za-z0-9]{20,}'),
    re.compile(r'github_pat_[A-Za-z0-9_]{20,}'),
    re.compile(r'sk-[A-Za-z0-9]{20,}'),
    re.compile(r'hf_[A-Za-z0-9]{20,}'),
    re.compile(r'AKIA[0-9A-Z]{16}'),
)
FORBIDDEN_SUFFIXES = {'.safetensors', '.pt', '.pth', '.ckpt', '.pdf', '.npy', '.npz', '.sqlite'}
TEXT_EXTS = {'.py', '.md', '.json', '.toml', '.yml', '.yaml', '.txt', '.cfg', '.ini', '.sh'}
MAX_FILE_BYTES = 5 * 1024 * 1024
SKIP_DIRS = {'.git', '__pycache__', '.pytest_cache', 'build', 'dist'}


def _should_skip(path: Path) -> bool:
    return any(part in SKIP_DIRS or part.endswith('.egg-info') for part in path.parts)


def main() -> None:
    self_path = Path(__file__).resolve()
    violations: list[str] = []
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file() or _should_skip(path):
            continue
        if path.resolve() == self_path:
            continue
        rel = path.relative_to(ROOT)
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(f'{rel}: forbidden artifact suffix {path.suffix}')
        if path.stat().st_size > MAX_FILE_BYTES:
            violations.append(f'{rel}: exceeds 5 MiB limit')
        if path.suffix.lower() in TEXT_EXTS:
            text = path.read_text(encoding='utf-8', errors='ignore')
            for pattern in FORBIDDEN:
                if pattern.search(text):
                    violations.append(f'{rel}: matched {pattern.pattern}')
    print(f'Hygiene check complete: {len(violations)} violations')
    if violations:
        print('\n'.join(violations))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
