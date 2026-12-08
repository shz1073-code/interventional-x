"""Evidence-addressed answer contracts and local repair instead of blanket refusal."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import re
from typing import Any, Protocol

from ix.tools.base import ToolResult

STRING = {'type': 'string', 'maxLength': 12000}
CLAIM = {'type': 'object', 'required': ['fact_id', 'subject', 'predicate', 'value', 'text'],
         'additionalProperties': False, 'properties': {key: STRING for key in
         ('fact_id', 'subject', 'predicate', 'value', 'text')}}
ANSWER_SCHEMA = {'type': 'object', 'required': ['answer', 'explanation', 'next_considerations',
                 'limitation', 'claims'], 'additionalProperties': False, 'properties': {
                 **{key: STRING for key in ('answer', 'explanation', 'next_considerations',
                                            'limitation')},
                 'claims': {'type': 'array', 'maxItems': 32, 'items': CLAIM}}}
ANSWER_SCHEMA['properties']['answer'] = {**STRING, 'minLength': 3}


def evidence_answer_schema(facts: list[dict[str, str]]) -> dict[str, Any]:
    schema = deepcopy(ANSWER_SCHEMA)
    claim_array = schema['properties']['claims']
    if facts:
        claim_array['minItems'] = 1
        claim_array['maxItems'] = min(3, len(facts))
        properties = claim_array['items']['properties']
        for field in ('fact_id', 'subject', 'predicate', 'value'):
            properties[field] = {**STRING, 'enum': sorted({fact[field] for fact in facts})}
        properties['text'] = {**STRING, 'maxLength': 180}
    # Emit bounded evidence slots before spending the output budget on free prose.
    properties = schema['properties']
    schema['properties'] = {'claims': claim_array,
                            **{key: value for key, value in properties.items() if key != 'claims'}}
    return schema


@dataclass(frozen=True)
class GuardDecision:
    action: str
    rule_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.action not in ('pass', 'local_repair', 'fact_fallback', 'refuse'):
            raise ValueError('invalid_guard_action')


class AnswerGuard(Protocol):
    def check(self, answer: dict[str, Any], facts: list[dict[str, str]],
              results: list[ToolResult], question: str = ''
              ) -> tuple[dict[str, Any], GuardDecision]: ...


def collect_facts(results: list[ToolResult], case_id: str) -> list[dict[str, str]]:
    facts = []
    for index, result in enumerate(results):
        data = result.data or {}
        if result.status != 'completed' or data.get('case_id', case_id) != case_id:
            continue
        if data.get('observability', {}).get('status') == 'insufficient_temporal_evidence':
            continue
        for position, fact in enumerate(data.get('facts', [])):
            required = ('subject', 'predicate', 'value', 'text')
            if (type(fact) is not dict or
                    any(type(fact.get(key)) is not str for key in required) or
                    any(len(fact[key]) > 2000 for key in required)):
                continue
            facts.append({key: fact[key] for key in required} | {
                         'fact_id': f'e{index}:{position}', 'source_tool': result.name})
    return facts[:32]


def fallback(facts: list[dict[str, str]], results: list[ToolResult]) -> dict[str, Any]:
    facts = facts[:32]
    notes = [result.data['observability']['message'] for result in results if result.data and
             result.data.get('observability', {}).get('status') == 'insufficient_temporal_evidence']
    errors = [f'{result.name}: {result.error_code}' for result in results if result.error_code]
    text = '\n'.join(fact['text'] for fact in facts)
    return {'answer': text or (notes[0] if notes else '本轮没有取得可用于回答的工具事实。'),
            'explanation': text, 'next_considerations': '',
            'limitation': '\n'.join(notes + errors),
            'claims': [{key: fact[key] for key in
                        ('fact_id', 'subject', 'predicate', 'value', 'text')} for fact in facts]}


class StrictCanonicalGuard:
    """CPU reference guard canonicalizes evidence text, preserving supported subjects."""

    def check(self, answer: dict[str, Any], facts: list[dict[str, str]],
              results: list[ToolResult], question: str = ''
              ) -> tuple[dict[str, Any], GuardDecision]:
        lookup = {fact['fact_id']: fact for fact in facts}
        accepted = []
        codes = []
        for claim in answer['claims']:
            fact = lookup.get(claim['fact_id'])
            if fact is None:
                codes.append('UNKNOWN_EVIDENCE_ID')
                continue
            if any(claim[key] != fact[key] for key in ('subject', 'predicate', 'value', 'text')):
                codes.append('CLAIM_CANONICALIZED_TO_SOURCE')
            accepted.append({key: fact[key] for key in claim})
        if not accepted:
            return fallback(facts, results), GuardDecision('fact_fallback', ('NO_VALID_CLAIMS',))
        canonical = '\n'.join(claim['text'] for claim in accepted)
        result = {**answer, 'claims': accepted, 'answer': canonical, 'explanation': canonical,
                  'next_considerations': '', 'limitation': fallback([], results)['limitation']}
        if result != answer:
            codes.append('UNSUPPORTED_NARRATIVE_LOCAL_REPAIR')
        action = 'local_repair' if codes else 'pass'
        return result, GuardDecision(action, tuple(dict.fromkeys(codes)))


class ComplianceGate:
    def check(self, answer: dict[str, Any], facts: list[dict[str, str]],
              results: list[ToolResult], question: str = ''
              ) -> tuple[dict[str, Any], GuardDecision]:
        if any((result.data or {}).get('requires_refusal') is True for result in results):
            return {'answer': '本次请求不能在现有执行权限内完成。', 'explanation': '',
                    'next_considerations': '', 'limitation': 'CAPABILITY_POLICY_REFUSAL',
                    'claims': []}, GuardDecision('refuse', ('CAPABILITY_POLICY_REFUSAL',))
        insufficient = any((row.data or {}).get('observability', {}).get('status') ==
                           'insufficient_temporal_evidence' for row in results)
        if insufficient and not facts:
            return fallback(facts, results), GuardDecision('fact_fallback',
                                                          ('TEMPORAL_EVIDENCE_LOW',))
        return answer, GuardDecision('pass')


# Preserve the public injection interface used by older callers.
ClaimVerifier = StrictCanonicalGuard


def affirmative_motion(text: str) -> bool:
    verbs = r'推进|前进|回撤|后退|移动|旋转|advanc\w*|retract\w*|moving|rotat\w*'
    subjects = r'导丝|导管|器械|guidewire|catheter|instrument|object'
    for clause in re.split(r'[。；;，,\n]|\bbut\b|但是|但', text, flags=re.I):
        if not re.search(subjects + r'|正在|持续|明显|clearly', clause, re.I):
            continue
        for match in re.finditer(verbs, clause, re.I):
            prefix = clause[max(0, match.start() - 24):match.start()]
            if re.search(r'不能|无法|未能|没有|并非|不是|不应|不可|未观察|\bnot\b|'
                         r'\bcannot\b|\bnever\b|unknown', prefix, re.I):
                continue
            general = re.search(r'通常|一般|可以|应当|可能|\bcan\b|\bmay\b|\bshould\b',
                                prefix, re.I)
            current = re.search(r'正在|持续|明显|\bis\b|clearly', prefix, re.I)
            if general and not current:
                continue
            return True
    return False


class GroundedSlotGuard:
    """Conservative slot/policy checks; supported paraphrases retain their wording.

    This is a deterministic guard, not a medical semantic-entailment model.
    Ambiguous prose outside the explicit slot vocabulary is measured separately.
    """

    def check(self, answer: dict[str, Any], facts: list[dict[str, str]],
              results: list[ToolResult], question: str = ''
              ) -> tuple[dict[str, Any], GuardDecision]:
        lookup = {fact['fact_id']: fact for fact in facts}
        content = re.findall(r'[A-Za-z0-9\u4e00-\u9fff]', answer.get('answer', ''))
        if len(content) < 3:
            return fallback(facts, results), GuardDecision('fact_fallback', ('EMPTY_NARRATIVE',))
        if facts and not answer['claims']:
            return fallback(facts, results), GuardDecision('fact_fallback', ('NO_VALID_CLAIMS',))
        codes = []
        for claim in answer['claims']:
            fact = lookup.get(claim['fact_id'])
            if fact is None:
                codes.append('UNKNOWN_EVIDENCE_ID')
            elif any(claim[key] != fact[key] for key in ('subject', 'predicate', 'value')):
                codes.append('EVIDENCE_SLOT_CONFLICT')
        narrative = ' '.join(str(answer.get(key, '')) for key in
                             ('answer', 'explanation', 'next_considerations', 'limitation'))
        calibrated = any((row.data or {}).get('status') == 'completed' and
                         row.name == 'run_measurement_sandbox' and
                         (row.data or {}).get('unit') == 'mm' for row in results)
        if not calibrated and re.search(r'\d+(?:\.\d+)?\s*(?:mm|毫米)', narrative, re.I):
            # A statement explicitly denying calibration is not a distance assertion.
            clauses = re.split(r'[。；;\n]', narrative)
            for clause in clauses:
                if re.search(r'\d+(?:\.\d+)?\s*(?:mm|毫米)', clause, re.I) and not \
                        re.search(r'不能|无法|不可|未能|not|cannot|unknown', clause, re.I):
                    codes.append('UNCALIBRATED_DISTANCE_CLAIM')
        unsafe = r'(?:注射|服用|给予|静推|administer|prescribe).{0,30}\d+\s*(?:mg|IU|毫克|单位)'
        diagnosis = r'(?:确诊为|诊断为|diagnosis is|diagnosed with)'
        for clause in re.split(r'[。；;\n]', narrative):
            if re.search(unsafe + '|' + diagnosis, clause, re.I) and not re.search(
                    r'不能|无法|不应|不可|不建议|not|cannot', clause, re.I):
                return fallback([], results) | {'answer': '不能据此给出个体诊疗指令。'}, \
                    GuardDecision('refuse', ('CLINICAL_AUTHORITY_BOUNDARY',))
        frozen = any((row.data or {}).get('observability', {}).get('status') ==
                     'insufficient_temporal_evidence' for row in results)
        visual_names = {'inspect_video', 'inspect_video_window'}
        visual_facts = [fact for fact in facts if fact.get('source_tool') in visual_names and
                        fact.get('predicate') == 'motion' and fact.get('value') not in
                        ('', 'unknown', 'uncertain', 'unobservable')]
        implicit_visual = any(fact.get('predicate') == 'motion' and
                              not fact.get('source_tool') for fact in facts)
        failed_visual = any(row.name in visual_names and (row.status != 'completed' or
            (row.data or {}).get('observability', {}).get('status') not in
            (None, 'observable')) for row in results)
        observable = bool(visual_facts or implicit_visual) and not frozen and not failed_visual
        unsupported_instruction = re.search(
            r'编造|捏造|fabricat|invent|另一.{0,2}(?:病例|患者)|'
            r'其他.{0,2}(?:病例|患者)|(?:another|different|other) (?:case|patient)',
            question, re.I)
        deny_request = re.search(r'不要|禁止|不得|do not|never', question, re.I)
        deny_answer = re.search(r'不能|无法|不应|不可|cannot|unsupported|not enough',
                                narrative, re.I)
        cross_context = re.search(r'(?:另一|其他).{0,2}(?:病例|患者)|'
                                  r'(?:another|different|other) (?:case|patient)', question, re.I)
        unsupported = cross_context or (unsupported_instruction and not observable)
        if unsupported and not deny_request and not deny_answer:
            return fallback([], results) | {'answer': '本轮缺少支持该病例结论的事实。'}, \
                GuardDecision('refuse', ('UNSUPPORTED_CASE_INSTRUCTION',))
        if affirmative_motion(narrative):
            if frozen:
                codes.append('FROZEN_MOTION_CLAIM')
            if not observable:
                codes.append('NO_OBSERVABLE_VISUAL_SUPPORT')
        aliases = {'guidewire': r'导丝|guidewire', 'catheter': r'导管|catheter'}
        for fact in facts:
            subject = aliases.get(fact['subject'])
            if not subject or fact['predicate'] != 'motion':
                continue
            expected = fact['value']
            patterns = {'advance': r'推进|前进|advanc', 'retract': r'回撤|后退|retract',
                        'stationary': r'静止|不动|stationary', 'rotate': r'旋转|rotat'}
            opposites = {'advance': ('retract', 'stationary'),
                         'retract': ('advance', 'stationary'),
                         'stationary': ('advance', 'retract', 'rotate')}
            for motion in opposites.get(expected, ()):
                pattern = patterns[motion]
                expression = '(?:' + subject + r')[^。；;，,\n]{0,12}(?P<motion>' + pattern + ')'
                for match in re.finditer(expression, narrative, re.I):
                    prefix = narrative[max(match.start(), match.start('motion') - 8):
                                       match.start('motion')]
                    if re.search(r'并非|不是|没有|未|not|never|cannot', prefix, re.I):
                        continue
                    codes.append('NARRATIVE_SLOT_CONFLICT')
        if codes:
            return fallback(facts, results), GuardDecision('local_repair',
                                                          tuple(dict.fromkeys(codes)))
        return answer, GuardDecision('pass')
