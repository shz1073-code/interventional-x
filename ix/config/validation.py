"""Small strict JSON-schema subset used at every backend trust boundary."""
from __future__ import annotations

import json
import math
from typing import Any


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate(value: Any, schema: dict[str, Any], path: str = '$') -> Any:
    kind = schema.get('type')
    types = {'object': dict, 'array': list, 'string': str, 'boolean': bool, 'integer': int}
    if kind is not None:
        if kind == 'null':
            if value is not None:
                raise ValueError(f'{path}: expected null')
        elif kind == 'number':
            if not _is_finite_number(value):
                raise ValueError(f'{path}: finite number required')
        elif kind in types:
            if type(value) is not types[kind]:
                raise ValueError(f'{path}: expected {kind}')
        else:
            raise ValueError(f'{path}: unsupported schema type {kind!r}')
    if 'enum' in schema:
        if not any(
            value == choice and (type(value) is bool) == (type(choice) is bool)
            for choice in schema['enum']
        ):
            raise ValueError(f'{path}: not an allowed choice')
    if 'minimum' in schema:
        if not _is_finite_number(value) or value < schema['minimum']:
            raise ValueError(f"{path}: value {value} < minimum {schema['minimum']}")
    if 'maximum' in schema:
        if not _is_finite_number(value) or value > schema['maximum']:
            raise ValueError(f"{path}: value {value} > maximum {schema['maximum']}")
    if kind == 'object':
        properties = schema.get('properties', {})
        missing = set(schema.get('required', [])) - set(value)
        if missing:
            raise ValueError(f'{path}: missing {sorted(missing)}')
        if schema.get('additionalProperties') is False and set(value) - set(properties):
            raise ValueError(f'{path}: unknown fields {sorted(set(value) - set(properties))}')
        for key, item in value.items():
            if key in properties:
                validate(item, properties[key], f'{path}.{key}')
    if kind == 'array':
        if len(value) < schema.get('minItems', 0):
            raise ValueError(f'{path}: too few items')
        if len(value) > schema.get('maxItems', 10000):
            raise ValueError(f'{path}: too many items')
        for index, item in enumerate(value):
            validate(item, schema.get('items', {}), f'{path}[{index}]')
    if kind == 'string':
        if len(value) > schema.get('maxLength', 24000):
            raise ValueError(f'{path}: string too long')
        if len(value) < schema.get('minLength', 0):
            raise ValueError(f'{path}: string too short')
    if 'anyOf' in schema:
        any_errors: list[str] = []
        matched_any = False
        for subschema in schema['anyOf']:
            try:
                validate(value, subschema, path)
                matched_any = True
                break
            except ValueError as err:
                any_errors.append(str(err))
        if not matched_any:
            detail = any_errors[0] if any_errors else 'empty anyOf'
            raise ValueError(f'{path}: did not match anyOf ({detail})')
    if 'oneOf' in schema:
        one_matches = 0
        one_errors: list[str] = []
        for subschema in schema['oneOf']:
            try:
                validate(value, subschema, path)
                one_matches += 1
            except ValueError as err:
                one_errors.append(str(err))
        if one_matches != 1:
            if one_matches == 0:
                detail = one_errors[0] if one_errors else 'empty oneOf'
                raise ValueError(f'{path}: matched 0 oneOf schemas ({detail})')
            raise ValueError(f'{path}: matched {one_matches} oneOf schemas (expected 1)')
    return value


def parse_structured(value: Any, schema: dict[str, Any]) -> dict[str, Any]:
    parsed = json.loads(value) if isinstance(value, str) else value
    return validate(parsed, schema)
