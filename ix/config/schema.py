"""Strict dependency-free dataclasses for the injected production composition root."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar('T')


def require(value: bool, code: str) -> None:
    if not value:
        raise ValueError(code)


def positive(value: int | float, name: str, allow_zero: bool = False) -> None:
    require(type(value) in (int, float), f'{name}: numeric type required')
    require(math.isfinite(value), f'{name}: finite value required')
    require(value >= 0 if allow_zero else value > 0, f'{name}: out of range')


@dataclass(frozen=True)
class ModelSpec:
    artifact_id: str
    kind: str
    path: str
    files: dict[str, str]
    status: str
    evaluation: dict[str, Any]

    def __post_init__(self) -> None:
        require(all(type(x) is str and x for x in
                    (self.artifact_id, self.kind, self.path, self.status)), 'invalid model strings')
        require(type(self.files) is dict and bool(self.files), 'missing file checksums')
        require(all(type(k) is str and type(v) is str and len(v) == 64
                    for k, v in self.files.items()), 'invalid SHA256 mapping')
        require(type(self.evaluation) is dict, 'evaluation must be an object')


@dataclass(frozen=True)
class ServingProfile:
    mode: str = 'deterministic'
    max_num_seqs: int = 1
    mm_processor_cache_gb: int = 0
    temperature: float = 0.0
    enable_prefix_caching: bool = False

    def __post_init__(self) -> None:
        require(self.mode in ('deterministic', 'throughput'), 'invalid serving mode')
        require(type(self.max_num_seqs) is int, 'invalid max_num_seqs type')
        positive(self.max_num_seqs, 'max_num_seqs')
        require(type(self.mm_processor_cache_gb) is int and self.mm_processor_cache_gb == 0,
                'multimodal processor cache must remain disabled')
        positive(self.temperature, 'temperature', True)
        require(type(self.enable_prefix_caching) is bool, 'invalid prefix cache flag')
        if self.mode == 'deterministic':
            require(self.max_num_seqs == 1 and self.temperature == 0,
                    'deterministic profile requires one sequence and temperature zero')


@dataclass(frozen=True)
class ToolPolicy:
    timeout_seconds: float = 10.0
    retries: int = 1
    breaker_failures: int = 3
    breaker_window_seconds: float = 60.0
    breaker_cooldown_seconds: float = 30.0
    max_workers: int = 4
    max_steps: int = 4
    max_result_bytes: int = 65536

    def __post_init__(self) -> None:
        for name in ('timeout_seconds', 'breaker_window_seconds', 'breaker_cooldown_seconds'):
            positive(getattr(self, name), name)
        for name in ('retries', 'breaker_failures', 'max_workers', 'max_steps', 'max_result_bytes'):
            value = getattr(self, name)
            require(type(value) is int, f'{name}: integer required')
            positive(value, name, name == 'retries')
        require(self.max_steps <= 16 and self.retries <= 3, 'unbounded tool policy')


@dataclass(frozen=True)
class ObservabilityConfig:
    exact_threshold: float = 0.001
    near_threshold: float = 0.05
    sampled_frames: int = 16

    def __post_init__(self) -> None:
        require(type(self.sampled_frames) is int and self.sampled_frames == 16,
                'observability contract requires 16 sampled frames')
        require(self.exact_threshold == 0.001 and self.near_threshold == 0.05,
                'P0-2 thresholds are frozen in raw 8-bit units')


@dataclass(frozen=True)
class AgentProfile:
    name: str
    model_id: str
    adapter_id: str
    serving: ServingProfile
    tools: ToolPolicy
    observability: ObservabilityConfig
    context_max_chars: int = 12000
    context_max_turns: int = 4
    guard_strategy: str = 'strict'
    retrieval_backend: str = 'curated_cards'
    retrieval_config: str | None = None

    def __post_init__(self) -> None:
        require(self.guard_strategy in ('strict', 'grounded'), 'invalid guard strategy')
        require(self.retrieval_backend in ('curated_cards', 'external_documents'),
                'invalid retrieval backend')
        if self.retrieval_backend == 'external_documents':
            require(type(self.retrieval_config) is str and bool(self.retrieval_config),
                    'external retrieval configuration required')
        require(all(type(x) is str and x for x in
                    (self.name, self.model_id, self.adapter_id)), 'invalid profile names')
        require(isinstance(self.serving, ServingProfile) and isinstance(self.tools, ToolPolicy)
                and isinstance(self.observability, ObservabilityConfig), 'invalid nested profile')
        for name in ('context_max_chars', 'context_max_turns'):
            require(type(getattr(self, name)) is int, f'{name}: integer required')
            positive(getattr(self, name), name)


def strict_construct(cls: type[T], data: dict[str, Any]) -> T:
    require(type(data) is dict, 'configuration must be an object')
    require(not set(data) - {field.name for field in fields(cls)}, 'unknown configuration field')
    return cls(**data)


def load_profile(path: Path) -> AgentProfile:
    data = json.loads(path.read_text())
    require(type(data) is dict, 'profile object required')
    for key, cls in (('serving', ServingProfile), ('tools', ToolPolicy),
                     ('observability', ObservabilityConfig)):
        data[key] = strict_construct(cls, data[key])
    return strict_construct(AgentProfile, data)


def profile_dict(profile: AgentProfile) -> dict[str, Any]:
    return asdict(profile)
