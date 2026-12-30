"""Declarative Release Gate policy engine: enforce floors, regressions, stats, and provenance."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from ix.eval_platform.ledger import EvalRunRecord, RunLedger


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _records_match(supplied: EvalRunRecord, persisted: EvalRunRecord) -> bool:
    if (
        supplied.run_id != persisted.run_id
        or supplied.suite_name != persisted.suite_name
        or supplied.suite_sha256 != persisted.suite_sha256
    ):
        return False
    if set(supplied.metrics.keys()) != set(persisted.metrics.keys()):
        return False
    for k, db_val in persisted.metrics.items():
        sup_val = supplied.metrics[k]
        if not (_is_finite_number(sup_val) and _is_finite_number(db_val)):
            return False
        if abs(float(sup_val) - float(db_val)) > 1e-12:
            return False
    return True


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
        for name, val in (
            ('min_value', self.min_value),
            ('max_value', self.max_value),
            ('max_regression', self.max_regression),
            ('max_p_value', self.max_p_value),
        ):
            if val is not None and not _is_finite_number(val):
                raise ValueError(f'non_finite_rule_threshold:{name}')
        if self.max_regression is not None and self.max_regression < 0.0:
            raise ValueError('negative_max_regression')
        if self.max_p_value is not None and not (0.0 <= self.max_p_value <= 1.0):
            raise ValueError('invalid_max_p_value')


@dataclass(frozen=True)
class GatePolicy:
    policy_id: str
    suite_name: str
    rules: tuple[GateRule, ...]
    require_matching_suite_sha: bool = True
    require_verified_evidence: bool = False

    def __post_init__(self) -> None:
        if not self.rules:
            raise ValueError('empty_gate_policy_rules')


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
        if not policy.rules:
            raise ValueError('empty_gate_policy_rules')
        self.policy = policy

    def evaluate(
        self,
        candidate: EvalRunRecord,
        baseline: EvalRunRecord | None = None,
        p_values: dict[str, float] | None = None,
        *,
        ledger: RunLedger | None = None,
    ) -> GateDecision:
        if candidate.suite_name != self.policy.suite_name:
            raise ValueError('candidate_suite_policy_mismatch')
        checks: list[RuleEvaluation] = []
        eval_candidate = candidate
        eval_baseline = baseline

        if self.policy.require_verified_evidence:
            if ledger is None:
                checks.append(RuleEvaluation(
                    'evidence_provenance', None, None, None, False,
                    'ledger_required_for_evidence_verification',
                ))
                return GateDecision(
                    self.policy.policy_id, self.policy.suite_name, candidate.run_id,
                    baseline.run_id if baseline else None, 'BLOCK', tuple(checks),
                )
            try:
                db_candidate = ledger.get(candidate.run_id)
            except KeyError:
                checks.append(RuleEvaluation(
                    'evidence_provenance', None, None, None, False, 'candidate:run_not_found',
                ))
                return GateDecision(
                    self.policy.policy_id, self.policy.suite_name, candidate.run_id,
                    baseline.run_id if baseline else None, 'BLOCK', tuple(checks),
                )
            if not _records_match(candidate, db_candidate):
                checks.append(RuleEvaluation(
                    'evidence_provenance', None, None, None, False,
                    'candidate:forged_record_mismatch',
                ))
                return GateDecision(
                    self.policy.policy_id, self.policy.suite_name, candidate.run_id,
                    baseline.run_id if baseline else None, 'BLOCK', tuple(checks),
                )
            ok, reason = ledger.verify_evidence(db_candidate.run_id)
            if not db_candidate.evidence or not ok:
                fail_reason = reason if not ok else 'no_evidence_recorded'
                checks.append(RuleEvaluation(
                    'evidence_provenance', None, None, None, False, f'candidate:{fail_reason}',
                ))
                return GateDecision(
                    self.policy.policy_id, self.policy.suite_name, candidate.run_id,
                    baseline.run_id if baseline else None, 'BLOCK', tuple(checks),
                )
            eval_candidate = db_candidate

            if baseline is not None:
                try:
                    db_baseline = ledger.get(baseline.run_id)
                except KeyError:
                    checks.append(RuleEvaluation(
                        'evidence_provenance', None, None, None, False, 'baseline:run_not_found',
                    ))
                    return GateDecision(
                        self.policy.policy_id, self.policy.suite_name, eval_candidate.run_id,
                        baseline.run_id, 'BLOCK', tuple(checks),
                    )
                if not _records_match(baseline, db_baseline):
                    checks.append(RuleEvaluation(
                        'evidence_provenance', None, None, None, False,
                        'baseline:forged_record_mismatch',
                    ))
                    return GateDecision(
                        self.policy.policy_id, self.policy.suite_name, eval_candidate.run_id,
                        baseline.run_id, 'BLOCK', tuple(checks),
                    )
                b_ok, b_reason = ledger.verify_evidence(db_baseline.run_id)
                if not db_baseline.evidence or not b_ok:
                    fail_reason = b_reason if not b_ok else 'no_evidence_recorded'
                    checks.append(RuleEvaluation(
                        'evidence_provenance', None, None, None, False,
                        f'baseline:{fail_reason}',
                    ))
                    return GateDecision(
                        self.policy.policy_id, self.policy.suite_name, eval_candidate.run_id,
                        db_baseline.run_id, 'BLOCK', tuple(checks),
                    )
                eval_baseline = db_baseline

            checks.append(RuleEvaluation('evidence_provenance', 1.0, 1.0, 0.0, True, 'ok'))

        for k, v in eval_candidate.metrics.items():
            if not _is_finite_number(v):
                checks.append(RuleEvaluation(
                    k, None, None, None, False, 'non_finite_candidate_metric',
                ))
        if eval_baseline is not None:
            for k, v in eval_baseline.metrics.items():
                if not _is_finite_number(v):
                    checks.append(RuleEvaluation(
                        k, None, None, None, False, 'non_finite_baseline_metric',
                    ))
        pvals = p_values or {}
        for k, pv in pvals.items():
            if not _is_finite_number(pv):
                checks.append(RuleEvaluation(
                    k, None, None, None, False, f'non_finite_p_value(p={pv})',
                ))
        if any(not c.passed for c in checks):
            return GateDecision(
                self.policy.policy_id, self.policy.suite_name, eval_candidate.run_id,
                eval_baseline.run_id if eval_baseline else None, 'BLOCK', tuple(checks),
            )

        if self.policy.require_matching_suite_sha and eval_baseline is not None:
            if eval_candidate.suite_sha256 != eval_baseline.suite_sha256:
                checks.append(RuleEvaluation(
                    metric='suite_sha256',
                    candidate_value=None,
                    baseline_value=None,
                    delta=None,
                    passed=False,
                    reason='suite_sha256_mismatch_between_candidate_and_baseline',
                ))
                return GateDecision(
                    self.policy.policy_id, self.policy.suite_name, eval_candidate.run_id,
                    eval_baseline.run_id, 'BLOCK', tuple(checks),
                )

        for rule in self.policy.rules:
            c_val = eval_candidate.metrics.get(rule.metric)
            b_val = eval_baseline.metrics.get(rule.metric) if eval_baseline is not None else None
            if c_val is None:
                checks.append(RuleEvaluation(
                    rule.metric, None, b_val, None, False, 'metric_missing_in_candidate',
                ))
                continue
            delta = (float(c_val) - float(b_val)) if b_val is not None else None
            reasons: list[str] = []
            if rule.min_value is not None and c_val < rule.min_value:
                reasons.append(f'below_floor({c_val:.4f}<{rule.min_value:.4f})')
            if rule.max_value is not None and c_val > rule.max_value:
                reasons.append(f'above_ceiling({c_val:.4f}>{rule.max_value:.4f})')
            if rule.max_regression is not None:
                if b_val is None or delta is None:
                    reasons.append('baseline_metric_missing_for_regression_check')
                elif rule.direction == 'higher_is_better' and (-delta) > rule.max_regression:
                    reasons.append(f'regressed_by({-delta:.4f}>{rule.max_regression:.4f})')
                elif rule.direction == 'lower_is_better' and delta > rule.max_regression:
                    reasons.append(f'regressed_by({delta:.4f}>{rule.max_regression:.4f})')
            if rule.require_improvement:
                if b_val is None or delta is None:
                    reasons.append('baseline_metric_missing_for_improvement_check')
                else:
                    improved = delta > 0 if rule.direction == 'higher_is_better' else delta < 0
                    if not improved:
                        reasons.append('no_improvement_over_baseline')
            if rule.max_p_value is not None:
                pv = pvals.get(rule.metric)
                if pv is None or not _is_finite_number(pv) or pv > rule.max_p_value:
                    reasons.append(f'stat_sig_failed(p={pv})')
            checks.append(RuleEvaluation(
                metric=rule.metric,
                candidate_value=float(c_val),
                baseline_value=float(b_val) if b_val is not None else None,
                delta=delta,
                passed=not reasons,
                reason='ok' if not reasons else '; '.join(reasons),
            ))

        verdict = 'PASS' if all(c.passed for c in checks) else 'BLOCK'
        return GateDecision(
            policy_id=self.policy.policy_id,
            suite_name=self.policy.suite_name,
            candidate_run_id=eval_candidate.run_id,
            baseline_run_id=eval_baseline.run_id if eval_baseline else None,
            verdict=verdict,
            rules=tuple(checks),
        )
