"""Fixed FOV plus 5% inset hashes: evidence candidates, never split decisions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any

import numpy as np
from PIL import Image

from ix.data.cathaction import sample_indices
from ix.data.cpu_protocol import cpu_clips
from ix.features.images import perceptual_hash
from ix.obs.cpu_runtime import OUTPUT
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256
from scripts.action_fov import propose_clip_fov


@dataclass(frozen=True)
class CandidateConfig:
    representatives: int = 5
    inset_fraction: float = 0.05
    thresholds: tuple[int, int] = (6, 8)
    version: str = 'fixed_video_fov_inner5_aligned_median_v1'


def inset_box(box: list[int], fraction: float = 0.05) -> list[int]:
    left, top, right, bottom = box
    x = max(1, round((right - left) * fraction))
    y = max(1, round((bottom - top) * fraction))
    result = [left + x, top + y, right - x, bottom - y]
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError('FOV too small after required inset')
    return result


def components(videos: list[str], pairs: list[dict[str, Any]], threshold: int) -> list[list[str]]:
    parent = {video: video for video in videos}

    def find(video: str) -> str:
        while parent[video] != video:
            parent[video] = parent[parent[video]]
            video = parent[video]
        return video

    for pair in pairs:
        if pair['phash_median'] <= threshold and pair['dhash_median'] <= threshold:
            parent[find(pair['right'])] = find(pair['left'])
    groups = {}
    for video in videos:
        groups.setdefault(find(video), []).append(video)
    return [group for group in groups.values() if len(group) > 1]


def audit_candidates(config: CandidateConfig = CandidateConfig()) -> dict[str, Any]:
    clips = cpu_clips()
    inventory = read_json(OUTPUT / 'source_audit.json')['frame_inventory']
    representatives = {}
    videos = sorted({clip.video_id for clip in clips})
    for number, video in enumerate(videos):
        clip = next(clip for clip in clips if clip.video_id == video)
        directory = clip.frame_path(clip.start).parent
        available = sorted(int(path.stem.rsplit('_', 1)[1]) for path in directory.glob('*.jpg'))
        indices = sample_indices(inventory[video]['first'], inventory[video]['last'], 5)
        indices = [min(available, key=lambda value: abs(value - index)) for index in indices]
        images = []
        for index in indices:
            with Image.open(clip.frame_path(index)) as source:
                source.load()
                images.append(source.convert('L'))
        fov = propose_clip_fov(images)
        effective = inset_box(fov['box_xyxy'], config.inset_fraction)
        crops = [image.crop(effective) for image in images]
        hashes = [perceptual_hash(image) for image in crops]
        representatives[video] = {
            'role': clip.role, 'frame_indices': indices, 'fov': fov,
            'effective_box_xyxy': effective, 'hashes_hex':
                [{'phash': f'{p:016x}', 'dhash': f'{d:016x}'} for p, d in hashes],
            'remaining_dark_fraction': [float(np.mean(np.asarray(image) <= 32)) for image in crops],
            'source_sha256': [sha256(clip.frame_path(index)) for index in indices]
        }
        if number % 40 == 0:
            print(f'inset FOV hash representatives {number}/{len(videos)}', flush=True)
    pairs = []
    all_p = []
    all_d = []
    for left, right in combinations(videos, 2):
        first = representatives[left]
        second = representatives[right]
        p = [(int(a['phash'], 16) ^ int(b['phash'], 16)).bit_count()
             for a, b in zip(first['hashes_hex'], second['hashes_hex'])]
        d = [(int(a['dhash'], 16) ^ int(b['dhash'], 16)).bit_count()
             for a, b in zip(first['hashes_hex'], second['hashes_hex'])]
        p_median = float(np.median(p))
        d_median = float(np.median(d))
        all_p.append(p_median)
        all_d.append(d_median)
        if p_median <= max(config.thresholds) or d_median <= max(config.thresholds):
            pairs.append({'left': left, 'right': right, 'phash_median': p_median,
                          'dhash_median': d_median, 'phash_distances': p, 'dhash_distances': d,
                          'cross_official': (first['role'] == 'external_test') !=
                                            (second['role'] == 'external_test'),
                          'cross_internal': {first['role'], second['role']} ==
                                            {'train', 'internal_dev'}})
    bands = {}
    for threshold in config.thresholds:
        selected = [pair for pair in pairs if pair['phash_median'] <= threshold
                    and pair['dhash_median'] <= threshold]
        bands[str(threshold)] = {
            'joint_pairs': len(selected), 'cross_official_pairs':
                sum(pair['cross_official'] for pair in selected),
            'cross_internal_pairs': sum(pair['cross_internal'] for pair in selected),
            'phash_only_pairs': sum(value <= threshold for value in all_p),
            'dhash_only_pairs': sum(value <= threshold for value in all_d),
            'phash_candidate_clusters': components(videos, selected, threshold)
        }
    result = {
        'config': asdict(config), 'videos': len(videos), 'pair_count': len(all_p),
        'representatives': representatives, 'candidate_pairs_union': pairs,
        'threshold_bands': bands, 'phash_median_percentiles':
            np.percentile(all_p, [0, 10, 50, 90, 100]).tolist(),
        'dhash_median_percentiles': np.percentile(all_d, [0, 10, 50, 90, 100]).tolist(),
        'status': 'candidate_screening_only_pending_P0_1B_embedding_cosine_review',
        'split_changed': False,
        'limitations': 'Aligned five-frame matching can miss temporal offsets. Inset reduces '
                       'border/UI influence but is not a validated field segmentation. Similar '
                       'acquisition views do not establish the same patient.'
    }
    atomic_json(ROOT / 'reports/v4_p01a_dedup_candidates.json', result)
    atomic_json(OUTPUT / 'video_fovs.json', {
        video: row['effective_box_xyxy'] for video, row in representatives.items()
    })
    return result
