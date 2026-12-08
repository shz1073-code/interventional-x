"""The sole v4 composition root, requiring explicit artifacts, cases and capability ports."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from ix.agent.guards import GroundedSlotGuard, StrictCanonicalGuard
from ix.agent.observability_gate import ObservabilityGate
from ix.agent.context import Tokenizer
from ix.agent.orchestrator import Orchestrator
from ix.backends.base import ModelBackend
from ix.config.schema import ModelSpec, load_profile
from ix.obs.runtime import sha256
from ix.obs.tracer import Tracer
from ix.obs.turn_state import TurnState
from ix.registry.case_registry import CaseRegistry
from ix.registry.model_registry import ModelRegistry
from ix.serve.app import Application, HTTPConfig
from ix.tools.adapters import CapabilityAdapters, Locator, Observer, Retriever
from ix.tools.executor import ToolExecutor


def create_application(profile_path: Path, registry_path: Path, cases: CaseRegistry,
                       backend: ModelBackend, observer_factory: Callable[[ModelSpec], Observer],
                       retriever: Retriever, state_directory: Path, git_sha: str,
                       locator: Locator | None = None,
                       fast_scorer_id: str | None = None,
                       fast_scorer_factory: Callable[[ModelSpec], Callable[..., Any]] | None = None,
                       tokenizer: Tokenizer | None = None, tracer: Tracer | None = None
                       ) -> Application:
    profile = load_profile(profile_path)
    registry = ModelRegistry(registry_path)
    registry.resolve(profile.model_id, production_default=True)
    adapter = registry.resolve(profile.adapter_id, production_default=True)
    observer = observer_factory(adapter)
    fast_scorer = None
    if fast_scorer_factory is not None:
        if not fast_scorer_id:
            raise ValueError('explicit_fast_scorer_id_required')
        scorer_spec = registry.resolve(fast_scorer_id)
        if scorer_spec.kind != 'fast_scorer':
            raise ValueError('fast_scorer_artifact_kind_mismatch')
        fast_scorer = fast_scorer_factory(scorer_spec)
    capabilities = CapabilityAdapters(cases, ObservabilityGate(profile.observability), observer,
                                      retriever, locator, fast_scorer)
    tools = ToolExecutor(capabilities.tools(), profile.tools)
    tracer = tracer or Tracer(state_directory / 'spans.jsonl', git_sha, sha256(profile_path),
                              sha256(registry_path))
    verifier = GroundedSlotGuard() if profile.guard_strategy == 'grounded' else \
        StrictCanonicalGuard()
    orchestrator = Orchestrator(backend, tools, cases, profile, tracer, verifier=verifier,
                                tokenizer=tokenizer)
    return Application(orchestrator, TurnState(state_directory / 'turns.sqlite'),
                       HTTPConfig(max_inflight=profile.serving.max_num_seqs))
