"""Restricted CodeAct NumPy sandbox: AST allowlist, seccomp, and PixelSpacing gate."""
from __future__ import annotations

import ast
import ctypes
import ctypes.util
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time
from typing import Any

FUNCTIONS = {'sqrt', 'sum', 'diff', 'abs', 'mean', 'min', 'max', 'square', 'cumsum'}
ALLOWED = (
    ast.Module, ast.Assign, ast.Name, ast.Load, ast.Store, ast.Constant, ast.BinOp,
    ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
    ast.Call, ast.Attribute, ast.Subscript, ast.Slice, ast.Tuple, ast.List, ast.keyword,
)


def check_code(code: str) -> ast.Module:
    if not isinstance(code, str) or not 1 <= len(code) <= 2000:
        raise ValueError('code_size')
    tree = ast.parse(code)
    if len(list(ast.walk(tree))) > 160:
        raise ValueError('ast_budget')
    names = {'points', 'times', 'np', 'result'}
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED):
            raise ValueError('forbidden_ast:' + type(node).__name__)
        if isinstance(node, ast.Assign):
            if (len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name) or
                    node.targets[0].id != 'result'):
                raise ValueError('only_result_assignment')
        if isinstance(node, ast.Name) and node.id not in names:
            raise ValueError('forbidden_name')
        if isinstance(node, ast.Attribute) and not (
                isinstance(node.value, ast.Name) and node.value.id == 'np' and
                node.attr in FUNCTIONS):
            raise ValueError('forbidden_attribute')
        if isinstance(node, ast.Call) and not (
                isinstance(node.func, ast.Attribute) and
                isinstance(node.func.value, ast.Name) and node.func.value.id == 'np' and
                node.func.attr in FUNCTIONS):
            raise ValueError('forbidden_call')
        if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and
                not (isinstance(node.right, ast.Constant) and
                     type(node.right.value) is int and node.right.value == 2)):
            raise ValueError('only_literal_square_exponent_allowed')
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
                node.func.attr == 'diff' and node.args and
                isinstance(node.args[0], ast.Name) and node.args[0].id == 'points'):
            axis = next((kw.value for kw in node.keywords if kw.arg == 'axis'), None)
            if axis is None and len(node.args) >= 3:
                axis = node.args[2]
            if not isinstance(axis, ast.Constant) or axis.value != 0:
                raise ValueError('point_sequence_requires_axis_0')
        if (isinstance(node, ast.Constant) and (type(node.value) not in (int, float) or
                not math.isfinite(node.value) or abs(node.value) > 1e6)):
            raise ValueError('invalid_constant')
    if not tree.body or not isinstance(tree.body[-1], ast.Assign):
        raise ValueError('missing_result')
    return tree


def native_arguments(args: dict[str, Any]) -> dict[str, Any]:
    result = dict(args)
    for key in ('points', 'times', 'pixel_spacing'):
        if key in result and isinstance(result[key], str):
            if len(result[key]) > 150000:
                raise ValueError('measurement_array_budget')
            result[key] = json.loads(result[key])
    return result


def requested_unit(question: str) -> str | None:
    prefix = question.split('MEASURE_JSON=', 1)[0]
    match = re.search(r'(?:单位|units?|in)\s*[:：=]?\s*(毫米|mm|像素|pixels?)\b',
                      prefix, re.I)
    if not match:
        return None
    return 'mm' if match[1].casefold() in ('mm', '毫米') else 'pixel'


def validate(args: dict[str, Any], evidence: dict[str, Any] | None = None) -> dict[str, Any]:
    allowed_keys = {'code', 'points', 'times', 'pixel_spacing', 'unit', 'quantity'}
    if (not isinstance(args, dict) or set(args) - allowed_keys or
            not {'code', 'points', 'unit'} <= set(args)):
        raise ValueError('measurement_schema')
    if args.get('quantity', 'displacement') not in ('displacement', 'speed'):
        raise ValueError('invalid_quantity')
    check_code(args['code'])
    points = args['points']
    if (not isinstance(points, list) or not 2 <= len(points) <= 4096 or
            any(not isinstance(p, list) or len(p) != 2 or
                any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1e6
                    for x in p) for p in points)):
        raise ValueError('invalid_points')
    times = args.get('times')
    if times is not None and (
            not isinstance(times, list) or len(times) != len(points) or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in times) or
            any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError('invalid_times')
    if args['unit'] not in ('pixel', 'mm'):
        raise ValueError('invalid_unit')
    spacing = args.get('pixel_spacing')
    if spacing is not None and (
            not isinstance(spacing, list) or len(spacing) != 2 or
            any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 or x > 100
                for x in spacing)):
        raise ValueError('invalid_pixel_spacing')
    if evidence is not None:
        for key in ('points', 'times', 'pixel_spacing'):
            if args.get(key) != evidence.get(key):
                raise ValueError('coordinate_or_calibration_not_in_evidence')
    return args


def validate_task(args: dict[str, Any], question: str) -> None:
    errors = []
    unit = requested_unit(question)
    if unit and args.get('unit') != unit:
        errors.append(f'requested_unit_is_{unit}')
    try:
        validate(args)
    except (ValueError, SyntaxError) as exc:
        errors.append(str(exc))
    if errors:
        raise ValueError('; '.join(errors))


def run_measurement_sandbox(args: dict[str, Any],
                            evidence: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        validate(args, evidence)
    except (ValueError, SyntaxError) as exc:
        return {'status': 'rejected', 'error_code': str(exc), 'executed': False}
    if args['unit'] == 'mm' and args.get('pixel_spacing') is None:
        return {'status': 'missing_calibration', 'error_code': 'missing_calibration',
                'executed': False, 'unit': 'mm'}
    if args.get('quantity') == 'speed' and args.get('times') is None:
        return {'status': 'missing_timebase', 'error_code': 'missing_timebase',
                'executed': False}
    started = time.monotonic()
    env = {'PATH': '/usr/bin:/bin', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    try:
        proc = subprocess.run(
            [sys.executable, '-I', os.path.abspath(__file__), '--worker'],
            input=json.dumps(args), text=True, capture_output=True, timeout=3,
            env=env, start_new_session=True,
        )
        if proc.returncode:
            return {'status': 'failed', 'error_code': 'sandbox_resource_or_execution_error',
                    'executed': True, 'exit_code': proc.returncode,
                    'seconds': time.monotonic() - started}
        return {**json.loads(proc.stdout), 'executed': True,
                'seconds': time.monotonic() - started,
                'coordinate_source': 'explicit_input',
                'spacing_convention': 'DICOM[row_mm,column_mm]',
                'scope': 'projected coordinates; not calibrated 3D insertion distance'}
    except subprocess.TimeoutExpired:
        return {'status': 'timeout', 'error_code': 'sandbox_timeout', 'executed': True,
                'seconds': time.monotonic() - started}


def _apply_seccomp() -> str:
    lib_name = ctypes.util.find_library('seccomp') or 'libseccomp.so.2'
    try:
        lib = ctypes.CDLL(lib_name)
    except OSError:
        return 'rlimit_only'
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                     ctypes.c_uint]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7fff0000)
    if not ctx:
        return 'rlimit_only'
    denied = ('socket', 'connect', 'bind', 'listen', 'accept', 'accept4', 'sendto', 'sendmsg',
              'recvfrom', 'recvmsg', 'execve', 'execveat', 'fork', 'vfork', 'clone', 'clone3',
              'ptrace')
    for name in denied:
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number >= 0:
            lib.seccomp_rule_add(ctx, 0x00050001, number, 0)
    if lib.seccomp_load(ctx) != 0:
        lib.seccomp_release(ctx)
        return 'rlimit_only'
    lib.seccomp_release(ctx)
    return 'seccomp_denied'


def worker() -> None:
    import numpy as np

    args = json.load(sys.stdin)
    validate(args)
    points = np.asarray(args['points'], dtype=float)
    times = np.asarray(args.get('times') or list(range(len(points))), dtype=float)
    if args['unit'] == 'mm':
        points = points * np.asarray(args['pixel_spacing'][::-1])
    if Path('/proc/self/statm').exists():
        vms = int(Path('/proc/self/statm').read_text().split()[0]) * os.sysconf('SC_PAGE_SIZE')
        resource.setrlimit(resource.RLIMIT_AS, (vms + 256 * 1024**2,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    network_mode = _apply_seccomp()
    namespace: dict[str, Any] = {'np': np, 'points': points, 'times': times}
    exec(compile(check_code(args['code']), '<measurement>', 'exec'),
         {'__builtins__': {}}, namespace)
    result = np.asarray(namespace['result'])
    if result.size > 8192 or not np.isfinite(result).all():
        raise ValueError('invalid_result')
    expected = np.sqrt(np.sum(np.square(np.diff(points, axis=0)), axis=1))
    if args.get('quantity') == 'speed':
        expected = expected / np.diff(times)
    if result.shape != expected.shape or not np.allclose(result, expected, rtol=1e-6, atol=1e-8):
        print(json.dumps({'status': 'invalid_output',
                          'error_code': 'measurement_quantity_mismatch'}))
        return
    unit = args['unit'] + ('/second' if args.get('quantity') == 'speed' else '')
    print(json.dumps({
        'status': 'completed', 'result': result.tolist(), 'unit': unit,
        'quantity': args.get('quantity', 'displacement'), 'memory_extra_limit_mib': 256,
        'network': network_mode,
        'code_sha256': hashlib.sha256(args['code'].encode()).hexdigest(),
    }, allow_nan=False))


if __name__ == '__main__' and '--worker' in sys.argv:
    worker()
