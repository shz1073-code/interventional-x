"""Verify zero host paths, secrets, private IDs, or oversized binaries in public tree."""
from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = re.compile(
    r'kuka7|/media/|F01C59BD1C598010|zwllexplore|1979889135|MLLM-copy|'
    r'shz-interventional-x-recovery|enterprise-v31|enterprise-v32|ghp_[A-Za-z0-9]{10,}',
    re.IGNORECASE,
)
FORBIDDEN_SUFFIXES = {'.safetensors', '.pt', '.pth', '.ckpt', '.pdf', '.npy', '.npz', '.sqlite'}


def main() -> None:
    violations: list[str] = []
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file() or '.git' in path.parts or '__pycache__' in path.parts:
            continue
        rel = str(path.relative_to(ROOT))
        if rel == 'scripts/check_release_hygiene.py':
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            violations.append(f'{rel}: forbidden artifact suffix {path.suffix}')
        if path.stat().st_size > 5 * 1024 * 1024:
            violations.append(f'{rel}: file exceeds 5 MiB limit')
        if path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.gif', '.webp'}:
            continue
        text = path.read_text(encoding='utf-8', errors='ignore')
        match = FORBIDDEN.search(text)
        if match:
            violations.append(f'{rel}: forbidden string matched ({match.group(0)})')
    for item in violations:
        print(item)
    print(f'Hygiene check complete: {len(violations)} violations')
    raise SystemExit(bool(violations))


if __name__ == '__main__':
    main()
