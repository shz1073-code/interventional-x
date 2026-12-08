"""Label-independent full-resolution FOV freezing audit on all 16 sampled frames."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import combinations
import time
from typing import Any

import cv2
import numpy as np

from ix.data.cathaction import Clip, sample_indices
from ix.data.cpu_protocol import cpu_clips
from ix.features.images import clip_images
from ix.features.motion import clip_key
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256

OUTPUT = ROOT / 'outputs/v4_p02'


@dataclass(frozen=True)
class ObservabilityConfig:
    sampled_frames: int = 16
    exact_threshold: float = 0.001
    near_threshold: float = 0.05
    workers: int = 6
    units: str = '8-bit grayscale intensity 0..255, full-resolution inner FOV, no resize'


def bucket(max_pair_mad: float, config: ObservabilityConfig) -> str:
    if max_pair_mad < config.exact_threshold:
        return 'exact_frozen'
    if max_pair_mad < config.near_threshold:
        return 'near_frozen'
    return 'observable'


def pixel_statistics(images: list[np.ndarray]) -> dict[str, Any]:
    assert len(images) == 16 and all(image.shape == images[0].shape for image in images)
    pixels = images[0].size
    distances = [float(cv2.norm(first, second, cv2.NORM_L1) / pixels)
                 for first, second in combinations(images, 2)]
    maximum = max(distances)
    return {'max_pair_mad': maximum,
            'end_mad': float(cv2.norm(images[0], images[-1], cv2.NORM_L1) / pixels),
            'max_pair_mad_normalized_0_1': maximum / 255,
            'all_sample_pixels_identical': maximum == 0.0, 'pairs_checked': len(distances),
            'effective_pixels': pixels}


def audit_clip(task: tuple[Clip, list[int], ObservabilityConfig]) -> dict[str, Any]:
    clip, box, config = task
    cv2.setNumThreads(1)
    path = OUTPUT / 'observability_clips' / clip.video_id / f'{clip_key(clip)}.json'
    if path.exists():
        saved = read_json(path)
        assert saved['sample_id'] == clip.sample_id and saved['config'] == asdict(config)
        assert saved['effective_box_xyxy'] == box
        return saved
    images = [np.asarray(image) for image in clip_images(clip, config.sampled_frames, box)]
    stats = pixel_statistics(images)
    record = {'sample_id': clip.sample_id, 'video_id': clip.video_id,
              'frame_indices': sample_indices(clip.start, clip.stop, 16),
              'effective_box_xyxy': box, 'config': asdict(config), **stats,
              'bucket': bucket(stats['max_pair_mad'], config),
              'classification_reads_labels': False}
    atomic_json(path, record)
    return record


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(record['bucket'] for record in records)
    return {'count': len(records), 'bucket_counts': dict(counts),
            'bucket_fractions': {name: counts[name] / max(len(records), 1)
                                 for name in ('exact_frozen', 'near_frozen', 'observable')},
            'exactly_zero_count': sum(record['all_sample_pixels_identical'] for record in records)}


def audit(config: ObservabilityConfig = ObservabilityConfig()) -> dict[str, Any]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    clips = cpu_clips()
    boxes = read_json(ROOT / 'outputs/v4_p01a/video_fovs.json')
    tasks = [(clip, boxes[clip.video_id], config) for clip in clips]
    records = []
    with ProcessPoolExecutor(max_workers=config.workers) as executor:
        for index, record in enumerate(executor.map(audit_clip, tasks, chunksize=4)):
            records.append(record)
            if (index + 1) % 200 == 0:
                print(f'observability {index + 1}/{len(clips)} '
                      f'elapsed={time.monotonic() - started:.1f}', flush=True)
    lookup = {record['sample_id']: record for record in records}
    groups = {}
    for role in ('train', 'internal_dev', 'external_test'):
        members = [clip for clip in clips if clip.role == role]
        groups[role] = {'all': summarize([lookup[clip.sample_id] for clip in members]),
                        'class_5': summarize([lookup[clip.sample_id] for clip in members
                                              if clip.label == 5]),
                        'class_0_to_4': summarize([lookup[clip.sample_id] for clip in members
                                                   if clip.label != 5])}
    external = [clip for clip in clips if clip.role == 'external_test']
    observable = [clip.sample_id for clip in external
                  if lookup[clip.sample_id]['bucket'] == 'observable']
    result = {'config': asdict(config), 'clips': len(clips), 'summaries': groups,
              'records': records, 'external_observable_sample_ids': observable,
              'external_all_count': 1109, 'external_observable_count': len(observable),
              'external_filter_reads_labels': False, 'elapsed_seconds': time.monotonic() - started,
              'fov_sha256': sha256(ROOT / 'outputs/v4_p01a/video_fovs.json'),
              'interpretation': 'Sampling observability, not proof of freezing between sampled '
                                'times. exact_frozen threshold permits nonzero MAD<0.001. '
                                'exactly_zero_count separately measures identical pixels.'}
    atomic_json(OUTPUT / 'observability_audit.json', result)
    return result


if __name__ == '__main__':
    audit()
