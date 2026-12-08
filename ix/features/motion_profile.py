"""All-training-clip anonymous profiles and inset-FOV physical feature caches."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from ix.data.cathaction import Clip
from ix.data.cpu_protocol import cpu_clips
from ix.features.images import clip_images
from ix.features.motion import clip_key, pair_descriptor
from ix.obs.cpu_runtime import OUTPUT
from ix.obs.runtime import atomic_json, read_json, sha256


@dataclass(frozen=True)
class ProfileConfig:
    frames: int = 16
    image_size: int = 192
    workers: int = 6
    version: str = 'p01a_inset5_physical46_v1'


def feature_paths(clip: Clip) -> tuple[Path, Path]:
    directory = OUTPUT / 'motion_features' / clip.video_id
    return directory / f'{clip_key(clip)}.npy', directory / f'{clip_key(clip)}.json'


def extract_clip(arguments: tuple[Clip, list[int], ProfileConfig]) -> str:
    clip, box, config = arguments
    cv2.setNumThreads(1)
    path, sidecar = feature_paths(clip)
    protocol = {**asdict(config), 'fixed_fov_xyxy': box}
    if path.exists() and sidecar.exists():
        record = read_json(sidecar)
        if record['protocol'] == protocol and sha256(path) == record['sha256']:
            return clip.sample_id
    images = clip_images(clip, config.frames, box)
    frames = [np.asarray(image.resize((config.image_size, config.image_size))) for image in images]
    vectors = []
    evidence = []
    for first, second in zip(frames[:-1], frames[1:]):
        vector, row = pair_descriptor(first, second)
        row['flow_p90'] = float(vector[7])
        vectors.append(vector)
        evidence.append(row)
    matrix = np.stack(vectors)
    changes = np.diff(matrix[:, 17:19], axis=0)
    features = np.concatenate([matrix.mean(0), matrix.std(0), changes.mean(0), changes.var(0)])
    features = features.astype('float32')
    assert features.shape == (46,) and np.isfinite(features).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.tmp').open('wb') as stream:
        np.save(stream, features, allow_pickle=False)
    path.with_suffix('.tmp').replace(path)
    atomic_json(sidecar, {'sample_id': clip.sample_id, 'sha256': sha256(path),
                         'protocol': protocol, 'pair_statistics': evidence,
                         'explicit_metadata_features': [], 'dimension': 46})
    return clip.sample_id


def load_features(clip: Clip) -> np.ndarray:
    path, sidecar = feature_paths(clip)
    record = read_json(sidecar)
    assert record['sample_id'] == clip.sample_id
    assert record['sha256'] == sha256(path)
    values = np.load(path, allow_pickle=False)
    assert values.shape == (46,) and np.isfinite(values).all()
    return values


def extract_features(config: ProfileConfig = ProfileConfig()) -> None:
    begin = time.monotonic()
    clips = sorted(cpu_clips(), key=lambda clip: (clip.video_id, clip.start))
    fovs = read_json(OUTPUT / 'video_fovs.json')
    arguments = [(clip, fovs[clip.video_id], config) for clip in clips]
    with ProcessPoolExecutor(max_workers=config.workers) as pool:
        for index, _ in enumerate(pool.map(extract_clip, arguments)):
            if index % 100 == 0:
                print(f'CPU inset motion {index}/{len(clips)} '
                      f'elapsed={time.monotonic()-begin:.1f}s', flush=True)
    atomic_json(OUTPUT / 'feature_audit.json', {
        'count': len(clips), 'dimension': 46, 'config': asdict(config),
        'seconds': time.monotonic() - begin, 'gpu_access': False,
        'explicit_length_or_position_in_features': False,
        'transform': 'fixed input-only per-video FOV plus5%, no fitted preprocessing statistics'
    })


def quantiles(values: list[float]) -> dict[str, float]:
    numbers = np.percentile(values, [0, 10, 50, 90, 100])
    return dict(zip(['min', 'p10', 'p50', 'p90', 'max'], numbers.tolist()))


def build_profile() -> dict[str, Any]:
    clips = [clip for clip in cpu_clips() if clip.role == 'train']
    assert len(clips) == 3296
    transitions = np.zeros((6, 6), dtype=int)
    for video in sorted({clip.video_id for clip in clips}):
        members = sorted([clip for clip in clips if clip.video_id == video],
                         key=lambda clip: (clip.start, clip.stop, clip.sample_id))
        for first, second in zip(members[:-1], members[1:]):
            transitions[first.label, second.label] += 1
    classes = {}
    for label in range(6):
        members = [clip for clip in clips if clip.label == label]
        pairs = [row for clip in members
                 for row in read_json(feature_paths(clip)[1])['pair_statistics']]
        valid_directions = [row for row in pairs
                            if row['flow_p90'] > 0.1 and row['residual_energy'] > 0.002]
        direction = Counter(int(np.argmax(row['direction'])) for row in valid_directions)
        histogram = [direction[index] for index in range(8)]
        classes[f'class_{label}'] = {
            'count': len(members), 'fraction': len(members) / len(clips),
            'length_frames': quantiles([clip.length for clip in members]),
            'under16_fraction': float(np.mean([clip.length < 16 for clip in members])),
            'physical_clip_count': len(members), 'sampled_pairs': len(pairs),
            'residual_energy': quantiles([row['residual_energy'] for row in pairs]),
            'flow_pair_pixel_p50': quantiles([row['flow_median'] for row in pairs]),
            'flow_pair_pixel_p90': quantiles([row['flow_p90'] for row in pairs]),
            'dominant_direction_counts_8bins': histogram,
            'dominant_direction_probability_8bins':
                [count / max(len(valid_directions), 1) for count in histogram],
            'direction_below_noise_pairs': len(pairs) - len(valid_directions),
            'high_response_component_aspect_ratio':
                quantiles([row['slenderness'] for row in pairs]),
            'high_response_component_area_fraction': quantiles([row['area'] for row in pairs])
        }
    result = {
        'scope': 'train_only_original_3296', 'classes': classes,
        'transition_counts': transitions.tolist(), 'transition_probabilities':
            (transitions / np.maximum(transitions.sum(1, keepdims=True), 1)).tolist(),
        'transition_rule': 'consecutive annotations by start time within video, gaps allowed',
        'statistic_unit': 'distribution across 15 sampled frame pairs per clip; flow_p50 '
                          'and flow_p90 are within-pair pixel quantiles, then summarized '
                          'across pairs, not pooled pixel-level quantiles',
        'flow_units': 'pixels per sampled pair after fixed192x192 resize, FPS unverified',
        'direction_noise_rule': 'flow pixel P90>0.1 and residual energy>0.002',
        'limitations': 'Pixel descriptors include non-instrument motion. Fixed count sampling '
                       'can retain implicit duration correlations and miss brief events.',
        'manual_review_used': False, 'semantic_names_assigned': False
    }
    atomic_json(OUTPUT / 'class_motion_profile.json', result)
    return result
