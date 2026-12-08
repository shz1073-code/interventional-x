"""Small strict JSON-schema subset used at every backend trust boundary."""
from __future__ import annotations

import json
import math
from typing import Any


def validate(value: Any, schema: dict[str, Any], path: str = '$') -> Any:
    kind = schema.get('type')
    types = {'object': dict, 'array': list, 'string': str, 'boolean': bool, 'integer': int}
    if kind in types and type(value) is not types[kind]:
        raise ValueError(f'{path}: expected {kind}')
    if kind == 'number' and (type(value) not in (int, float) or not math.isfinite(value)):
        raise ValueError(f'{path}: finite number required')
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError(f'{path}: not an allowed choice')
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
    return value


def parse_structured(value: Any, schema: dict[str, Any]) -> dict[str, Any]:
    parsed = json.loads(value) if isinstance(value, str) else value
    return validate(parsed, schema)
