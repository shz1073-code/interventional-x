"""Portable storage provenance, atomic JSON artifacts, and runtime checks."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RuntimeConfig:
    storage_root: Path = Path(os.environ.get('IX_STORAGE_ROOT', '.'))
    minimum_disk_bytes: int = 15 * 1024**3
    minimum_gpu_mib: int = 18 * 1024
    timeout_seconds: int = 5400


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def disk_free_bytes(path: Path = ROOT) -> int:
    return shutil.disk_usage(path).free


def gpu_ready(config: RuntimeConfig = RuntimeConfig()) -> dict[str, Any]:
    free = int(subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        text=True,
    ).splitlines()[0])
    processes = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True
    ).strip()
    if free <= config.minimum_gpu_mib or processes:
        raise RuntimeError(f'gpu_unavailable: free_mib={free}, compute_pids={processes}')
    return {'free_mib': free, 'compute_pids': processes}
