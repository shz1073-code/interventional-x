# Architecture Deep Dive

## 1. Compositional Design (`ix/`)

Interventional-X replaces legacy deep-inheritance agent workbenches with explicit dependency injection rooted at `ix/serve/composition.py::create_application`:

- **`ix/agent/orchestrator.py`**: Explicit 8-stage turn pipeline:
  1. `preflight` — validates case identity, question bounds, measurement payload, and bounded history.
  2. `intent` — deterministic preflight ONLY for explicit `MEASURE_JSON=` payloads or structured `metadata_fields`; all semantic routing runs through a constrained 4-choice JSON backend (`visual_only | knowledge_only | hybrid | metadata_only`) with zero hardcoded benchmark regexes.
  3. `tool_mask` — restricts callable tools strictly to modalities authorized by `intent`.
  4. `tool_loop` — bounded planner loop enforcing `required_modalities` completion (up to 1 explicit self-correction step if the planner emits `done=true` with missing required evidence, otherwise terminates with `MISSING_REQUIRED_MODALITIES`), per-tool parameter schemas (`oneOf`), and repeated-call stopping.
  5. `structured_facts` — normalizes tool outputs into case-scoped `fact_id` entries, enforces real tokenizer token budgets (`ix/agent/context.py`), and runs structured answer generation with dynamic non-empty `fact_id` citation constraints and up to 1 schema/placeholder self-correction retry.
  6. `claim_verify` — validates claims and narrative slots (`GroundedSlotGuard` or `StrictCanonicalGuard`).
  7. `compliance_gate` — enforces refusal on authority violations and insufficient temporal evidence.
  8. `render` — final strict schema verification before persistence and streaming delivery.

## 2. Fault Isolation & Persistence

- **Physical Observability Gate (`ix/agent/observability_gate.py`)**: Raw 8-bit grayscale 120-pair MAD check (`exact_frozen < 0.001`, `near_frozen < 0.05`, `observable >= 0.05`) blocks Last-Image-Hold frozen clips before invoking the vision adapter.
- **Tool Executor (`ix/tools/executor.py`)**: Enforces per-tool timeouts, bounded retries for retry-safe errors, sliding-window circuit breakers, and explicit status propagation (`completed | rejected | timeout | circuit_open | degraded`).
- **Append-Only SQLite WAL State (`ix/obs/turn_state.py`)**: Enforces immutability via SQLite `BEFORE UPDATE` and `BEFORE DELETE` triggers on both `sessions` and `events`, `BEGIN IMMEDIATE` optimistic revision checks (`HTTP 409`), and restart recovery (`recover_incomplete()`).
- **Resumable SSE (`ix/serve/app.py`)**: Streams lifecycle events with monotonic event IDs and replays missed events via `Last-Event-ID` without re-executing GPU turns.
- **Full-Link Observability (`ix/obs/tracer.py`)**: Emits OpenTelemetry-style parent-child JSONL spans recording `trace_id`, `span_id`, `parent_span_id`, `git_sha`, `profile_sha256`, `registry_sha256`, `attempted_adapter_id` (even on error paths), `ttft_ms`, `tpot_ms`, and compact planning traces.
- **Model Registry (`ix/registry/model_registry.py`)**: Verifies file SHA256 digests prior to loading and blocks deprecated unsafe adapters by both status and weight digest to prevent rename/alias bypasses.
