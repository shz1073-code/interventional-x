"""Declarative Release Gate policy engine: enforce metric floors, regressions, and stats."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ix.eval_platform.ledger import EvalRunRecord


@dataclass(frozen=True)
class GateRule:
    metric: str
    direction: str = 'higher_is_better'  # 'higher_is_better' | 'lower_is_better'
    min_value: float | None = None
    max_value: float | None = None
    max_regression: float | None = None
    require_improvement: bool = False
    max_p_value: float | None = None

    def __post_init__(self) -> None:
        if self.direction not in ('higher_is_better', 'lower_is_better'):
            raise ValueError(f'invalid_rule_direction:{self.direction}')


@dataclass(frozen=True)
class GatePolicy:
    policy_id: str
    suite_name: str
    rules: tuple[GateRule, ...]
    require_matching_suite_sha: bool = True


@dataclass(frozen=True)
class RuleEvaluation:
    metric: str
    candidate_value: float | None
    baseline_value: float | None
    delta: float | None
    passed: bool
    reason: str


@dataclass(frozen=True)
class GateDecision:
    policy_id: str
    suite_name: str
    candidate_run_id: str
    baseline_run_id: str | None
    verdict: str  # 'PASS' | 'BLOCK'
    rules: tuple[RuleEvaluation, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        icon = 'PASS' if self.verdict == 'PASS' else 'BLOCK'
        lines = [
            f'### Release Gate [{icon}] — `{self.policy_id}` ({self.suite_name})',
            f'- Candidate: `{self.candidate_run_id}` | '
            f'Baseline: `{self.baseline_run_id or "none"}`',
            '',
            '| Metric | Baseline | Candidate | Delta | Result | Reason |',
            '|---|---:|---:|---:|---|---|',
        ]
        for r in self.rules:
            b = f'{r.baseline_value:.4f}' if r.baseline_value is not None else '—'
            c = f'{r.candidate_value:.4f}' if r.candidate_value is not None else 'MISSING'
            d = f'{r.delta:+.4f}' if r.delta is not None else '—'
            lines.append(
                f'| `{r.metric}` | {b} | {c} | {d} | `{"PASS" if r.passed else "FAIL"}` | '
                f'{r.reason} |'
            )
        return '\n'.join(lines)


class ReleaseGate:
    """Evaluate a candidate EvalRunRecord against a baseline and declarative GatePolicy."""

    def __init__(self, policy: GatePolicy) -> None:
        self.policy = policy

    def evaluate(
        self,
        candidate: EvalRunRecord,
        baseline: EvalRunRecord | None = None,
        p_values: dict[str, float] | None = None,
    ) -> GateDecision:
        if candidate.suite_name != self.policy.suite_name:
            raise ValueError('candidate_suite_policy_mismatch')
        checks: list[RuleEvaluation] = []
        if self.policy.require_matching_suite_sha and baseline is not None:
            if candidate.suite_sha256 != baseline.suite_sha256:
                checks.append(RuleEvaluation(
                    metric='suite_sha256',
                    candidate_value=None,
                    baseline_value=None,
                    delta=None,
                    passed=False,
                    reason='suite_sha256_mismatch_between_candidate_and_baseline',
                ))
                return GateDecision(
                    self.policy.policy_id, self.policy.suite_name, candidate.run_id,
                    baseline.run_id, 'BLOCK', tuple(checks),
                )

        pvals = p_values or {}
        for rule in self.policy.rules:
            c_val = candidate.metrics.get(rule.metric)
            b_val = baseline.metrics.get(rule.metric) if baseline is not None else None
            if c_val is None:
                checks.append(RuleEvaluation(
                    rule.metric, None, b_val, None, False, 'metric_missing_in_candidate',
                ))
                continue
            delta = (c_val - b_val) if b_val is not None else None
            reasons = []
            if rule.min_value is not None and c_val < rule.min_value:
                reasons.append(f'below_floor({c_val:.4f}<{rule.min_value:.4f})')
            if rule.max_value is not None and c_val > rule.max_value:
                reasons.append(f'above_ceiling({c_val:.4f}>{rule.max_value:.4f})')
            if delta is not None and rule.max_regression is not None:
                if rule.direction == 'higher_is_better' and (-delta) > rule.max_regression:
                    reasons.append(f'regressed_by({-delta:.4f}>{rule.max_regression:.4f})')
                if rule.direction == 'lower_is_better' and delta > rule.max_regression:
                    reasons.append(f'regressed_by({delta:.4f}>{rule.max_regression:.4f})')
            if delta is not None and rule.require_improvement:
                improved = delta > 0 if rule.direction == 'higher_is_better' else delta < 0
                if not improved:
                    reasons.append('no_improvement_over_baseline')
            if rule.max_p_value is not None:
                pv = pvals.get(rule.metric)
                if pv is None or pv > rule.max_p_value:
                    reasons.append(f'stat_sig_failed(p={pv})')
            checks.append(RuleEvaluation(
                metric=rule.metric,
                candidate_value=c_val,
                baseline_value=b_val,
                delta=delta,
                passed=not reasons,
                reason='ok' if not reasons else '; '.join(reasons),
            ))

        verdict = 'PASS' if all(c.passed for c in checks) else 'BLOCK'
        return GateDecision(
            policy_id=self.policy.policy_id,
            suite_name=self.policy.suite_name,
            candidate_run_id=candidate.run_id,
            baseline_run_id=baseline.run_id if baseline else None,
            verdict=verdict,
            rules=tuple(checks),
        )
