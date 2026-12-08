"""Conservative multi-frame perceptual similarity audit, not patient identification."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np

from ix.data.cathaction import Clip, sample_indices
from ix.features.images import open_gray, perceptual_hash
from ix.obs.runtime import ROOT, atomic_json, sha256
from scripts.action_fov import propose_clip_fov


@dataclass(frozen=True)
class DedupConfig:
    representatives: int = 5
    phash_threshold: int = 4
    dhash_threshold: int = 6
    required_aligned_matches: int = 3


def audit(clips: list[Clip], config: DedupConfig = DedupConfig()) -> dict[str, Any]:
    representatives = {}
    videos = sorted({clip.video_id for clip in clips})
    for position, video in enumerate(videos):
        members = [clip for clip in clips if clip.video_id == video]
        reference = members[0]
        indices = sample_indices(min(clip.start for clip in members),
                                 max(clip.stop for clip in members), config.representatives)
        # Some unannotated gaps are absent. Choose nearest available indexed frame.
        available = sorted(int(path.stem.rsplit('_', 1)[1])
                           for path in reference.frame_path(reference.start).parent.glob('*.jpg'))
        indices = [min(available, key=lambda value: abs(value - index)) for index in indices]
        images = [open_gray(reference, index) for index in indices]
        fov = propose_clip_fov(images)
        hashes = [perceptual_hash(image.crop(fov['box_xyxy'])) for image in images]
        representatives[video] = {
            'role': reference.role, 'indices': indices, 'hashes': hashes,
            'frame_sha256': [sha256(reference.frame_path(index)) for index in indices],
            'fov': fov
        }
        if position % 40 == 0:
            print(f'dedup representatives {position}/{len(videos)}', flush=True)
    parent = {video: video for video in videos}

    def find(video: str) -> str:
        while parent[video] != video:
            parent[video] = parent[parent[video]]
            video = parent[video]
        return video

    distances = []
    suspects = []
    loose = []
    for left, right in combinations(videos, 2):
        a = representatives[left]
        b = representatives[right]
        p = [(x[0] ^ y[0]).bit_count() for x, y in zip(a['hashes'], b['hashes'])]
        d = [(x[1] ^ y[1]).bit_count() for x, y in zip(a['hashes'], b['hashes'])]
        matches = sum(x <= config.phash_threshold and y <= config.dhash_threshold
                      for x, y in zip(p, d))
        distances.append(float(np.median(p)))
        row = {'left': left, 'right': right, 'aligned_phash_distances': p,
               'aligned_dhash_distances': d, 'matched_frames': matches,
               'cross_official_split': (a['role'] == 'external_test') !=
                                       (b['role'] == 'external_test')}
        if min(p) <= config.phash_threshold:
            loose.append(row)
        if matches >= config.required_aligned_matches:
            suspects.append(row)
            parent[find(right)] = find(left)
    groups = {}
    for video in videos:
        groups.setdefault(find(video), []).append(video)
    result = {
        'config': config.__dict__, 'videos': len(videos), 'representatives': representatives,
        'pair_count': len(distances), 'median_distance_percentiles':
            dict(zip(['p0', 'p10', 'p50', 'p90', 'p100'],
                     np.percentile(distances, [0, 10, 50, 90, 100]).tolist())),
        'suspected_pairs': suspects, 'loose_single_frame_candidates': loose,
        'cross_official_pairs': sum(row['cross_official_split'] for row in suspects),
        'suspected_clusters': [group for group in groups.values() if len(group) > 1],
        'limitation': 'Five aligned representative hashes can miss shifted copies. '
                      'Similar phantom scenes do not establish identical patients or procedures.'
    }
    atomic_json(ROOT / 'reports/v4_p01_dedup_audit.json', result)
    return result
