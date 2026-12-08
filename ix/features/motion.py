"""Duration-free optical-flow descriptors with fixed FOV and translation compensation."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from ix.data.cathaction import Clip, frozen_clips
from ix.features.images import clip_images, fixed_fov
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256


@dataclass(frozen=True)
class MotionConfig:
    frames: int = 16
    size: int = 192
    workers: int = 6
    version: str = 'fixed_fov_translation_flow_v1'


def clip_key(clip: Clip) -> str:
    return hashlib.sha256(clip.sample_id.encode()).hexdigest()[:24]


def paths(clip: Clip, kind: str) -> tuple[Path, Path]:
    folder = ROOT / 'outputs/v4_p01/features' / kind / clip.video_id
    return folder / f'{clip_key(clip)}.npy', folder / f'{clip_key(clip)}.json'


def cache_valid(clip: Clip, kind: str, expected: dict[str, Any]) -> bool:
    array, metadata = paths(clip, kind)
    if not array.exists() or not metadata.exists():
        return False
    record = read_json(metadata)
    return (record['sample_id'] == clip.sample_id and record['protocol'] == expected
            and sha256(array) == record['sha256'])


def save_array(clip: Clip, kind: str, array: np.ndarray, metadata: dict[str, Any]) -> None:
    path, sidecar = paths(clip, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.npy.tmp')
    with temporary.open('wb') as stream:
        np.save(stream, array, allow_pickle=False)
    temporary.replace(path)
    atomic_json(sidecar, {'sample_id': clip.sample_id, 'shape': list(array.shape),
                         'dtype': str(array.dtype), 'sha256': sha256(path), **metadata})


def load_array(clip: Clip, kind: str) -> np.ndarray:
    path, sidecar = paths(clip, kind)
    record = read_json(sidecar)
    assert record['sample_id'] == clip.sample_id and record['sha256'] == sha256(path)
    array = np.load(path, allow_pickle=False)
    assert list(array.shape) == record['shape'] and np.isfinite(array).all()
    return array


def pair_descriptor(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, dict]:
    height, width = first.shape
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    shift, response = cv2.phaseCorrelate(first.astype('float32'),
                                        second.astype('float32'), window)
    dx, dy = shift
    if response < 0.1 or abs(dx) > width / 8 or abs(dy) > height / 8:
        dx, dy = 0.0, 0.0
    matrix = np.float32([[1, 0, -dx], [0, 1, -dy]])
    aligned = cv2.warpAffine(second, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)
    residual = np.abs(aligned.astype('float32') - first) / 255
    margin = max(4, int(max(abs(dx), abs(dy))) + 2)
    residual[:margin] = 0
    residual[-margin:] = 0
    residual[:, :margin] = 0
    residual[:, -margin:] = 0
    flow = cv2.calcOpticalFlowFarneback(first, aligned, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    magnitude[:margin] = 0
    magnitude[-margin:] = 0
    magnitude[:, :margin] = 0
    magnitude[:, -margin:] = 0
    histogram, _ = np.histogram(angle, bins=8, range=(0, 2 * np.pi), weights=magnitude)
    histogram = histogram / max(float(histogram.sum()), 1e-8)
    energies = [residual[row * height // 2:(row + 1) * height // 2,
                         col * width // 2:(col + 1) * width // 2].mean()
                for row in range(2) for col in range(2)]
    yy, xx = np.mgrid[:height, :width]
    weight = residual / max(float(residual.sum()), 1e-8)
    centroid = [float((weight * xx / width).sum()), float((weight * yy / height).sum())]
    mask = (residual > max(0.03, float(np.percentile(residual, 95)))).astype('uint8')
    number, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if number > 1:
        region = stats[1:][np.argmax(stats[1:, cv2.CC_STAT_AREA])]
        area = float(region[4]) / (height * width)
        slenderness = float(max(region[2:4])) / max(1, min(region[2:4]))
    else:
        area, slenderness = 0.0, 0.0
    quantiles = np.percentile(magnitude, [25, 50, 75, 90, 99])
    descriptor = np.array(energies + quantiles.tolist() + histogram.tolist() + centroid +
                          [area, slenderness], dtype='float32')
    evidence = {'residual_energy': float(residual.mean()),
                'flow_median': float(np.median(magnitude)), 'direction': histogram.tolist(),
                'area': area, 'slenderness': slenderness, 'translation': [dx, dy]}
    return descriptor, evidence


def calculate(clip: Clip, config: MotionConfig) -> dict[str, Any]:
    cv2.setNumThreads(1)
    if cache_valid(clip, 'motion', config.__dict__):
        return {'sample_id': clip.sample_id, 'cached': True}
    fov = fixed_fov(clip)
    images = clip_images(clip, config.frames, fov['box_xyxy'])
    frames = [np.asarray(image.resize((config.size, config.size))) for image in images]
    descriptors = []
    evidence = []
    for first, second in zip(frames[:-1], frames[1:]):
        vector, record = pair_descriptor(first, second)
        descriptors.append(vector)
        evidence.append(record)
    matrix = np.stack(descriptors)
    centroid = matrix[:, 17:19]
    displacement = np.diff(centroid, axis=0)
    vector = np.concatenate([matrix.mean(0), matrix.std(0), displacement.mean(0),
                             displacement.var(0)]).astype('float32')
    save_array(clip, 'motion', vector, {'protocol': config.__dict__, 'fov': fov,
                                      'pair_evidence': evidence})
    return {'sample_id': clip.sample_id, 'cached': False}


def extract_motion(config: MotionConfig = MotionConfig()) -> None:
    begin = time.monotonic()
    clips = sorted(frozen_clips(), key=lambda clip: (clip.video_id, clip.start))
    with ProcessPoolExecutor(max_workers=config.workers) as executor:
        for index, _ in enumerate(executor.map(calculate, clips, [config] * len(clips))):
            if index % 100 == 0:
                print(f'motion {index}/{len(clips)} elapsed={time.monotonic()-begin:.1f}',
                      flush=True)
    atomic_json(ROOT / 'outputs/v4_p01/motion_audit.json', {
        'count': len(clips), 'seconds': time.monotonic() - begin,
        'protocol': config.__dict__, 'feature_dimension': int(load_array(clips[0], 'motion').size),
        'duration_in_features': False,
        'limitations': 'Uniform pairs can miss two-frame events. Flow is not instrument '
                       'segmentation, direction in pixels does not establish advance/retract.'
    })
