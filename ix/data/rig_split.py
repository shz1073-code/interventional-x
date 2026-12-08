"""Freeze rig-similarity components and label-stratified whole-component partitions."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
from typing import Any

import numpy as np
from PIL import Image

from ix.data.cpu_protocol import cpu_clips
from ix.data.observability import OUTPUT
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256


@dataclass(frozen=True)
class RigConfig:
    phash_threshold: int = 8
    dhash_threshold: int = 8
    cosine_threshold: float = 0.99
    seed: int = 42
    candidate_assignments: int = 10000
    targets: tuple[float, ...] = (0.6, 0.2, 0.2)
    minimum_holdout_fraction: float = 0.15
    minimum_holdout_clusters: int = 4


def connected_components(videos: list[str], edges: list[tuple[str, str]]) -> list[list[str]]:
    parent = {video: video for video in videos}

    def find(video: str) -> str:
        while parent[video] != video:
            parent[video] = parent[parent[video]]
            video = parent[video]
        return video

    for first, second in edges:
        parent[find(first)] = find(second)
    result = {}
    for video in sorted(videos):
        result.setdefault(find(video), []).append(video)
    return sorted(result.values(), key=lambda group: group[0])


def assign_groups(histograms: np.ndarray, config: RigConfig) -> np.ndarray:
    assert histograms.ndim == 2 and histograms.shape[1] == 6
    generator = np.random.default_rng(config.seed)
    total = histograms.sum(0)
    assert np.all(total > 0)
    targets = np.asarray(config.targets)
    best = float('inf')
    assignment = None
    for _ in range(config.candidate_assignments):
        roles = generator.choice(3, len(histograms), p=targets)
        if any(np.sum(roles == role) < config.minimum_holdout_clusters for role in (1, 2)):
            continue
        counts = np.stack([histograms[roles == role].sum(0) for role in range(3)])
        fractions = counts.sum(1) / total.sum()
        if (counts.min() == 0 or min(fractions[1:]) < config.minimum_holdout_fraction or
                max(fractions[1:]) > 0.3 or fractions[0] < 0.4):
            continue
        value = float(np.square(counts / total - targets[:, None]).sum() +
                      4 * np.square(fractions - targets).sum())
        if value < best:
            best = value
            assignment = roles.copy()
    if assignment is None:
        raise ValueError('No valid whole-rig split. Do not break components to force a split.')
    return assignment


def freeze(config: RigConfig = RigConfig()) -> dict[str, Any]:
    clips = [clip for clip in cpu_clips() if clip.role != 'external_test']
    videos = sorted({clip.video_id for clip in clips})
    assert len(videos) == 192 and len(clips) == 4067
    resolution = {}
    for video in videos:
        clip = next(clip for clip in clips if clip.video_id == video)
        with Image.open(clip.frame_path(clip.start)) as image:
            resolution[video] = list(image.size)
    assert all(size == [1920, 1200] for size in resolution.values())
    vector_path = ROOT / 'outputs/v4_p01b/video_embedding_vectors.npz'
    vectors = np.load(vector_path, allow_pickle=False)
    positions = {video: index for index, video in enumerate(vectors['videos'].tolist())}
    rows = vectors['vectors'][[positions[video] for video in videos]]
    cosine = np.clip(rows @ rows.T, -1, 1)
    hashes = read_json(ROOT / 'reports/v4_p01a_dedup_candidates.json')
    edges = [(first, second) for i, first in enumerate(videos)
             for j, second in enumerate(videos[:i]) if cosine[i, j] >= config.cosine_threshold]
    for pair in hashes['candidate_pairs_union']:
        if (pair['left'] in videos and pair['right'] in videos and
                pair['phash_median'] <= config.phash_threshold and
                pair['dhash_median'] <= config.dhash_threshold):
            edges.append((pair['left'], pair['right']))
    components = connected_components(videos, edges)
    video_cluster = {video: f'rig_{index:03d}' for index, group in enumerate(components)
                     for video in group}
    histograms = np.array([
        [sum(clip.label == label and clip.video_id in group for clip in clips)
         for label in range(6)] for group in components
    ])
    assignment = assign_groups(histograms, config)
    names = ('cluster_train', 'cluster_dev', 'cluster_test')
    roles = {video: names[int(assignment[index])] for index, group in enumerate(components)
             for video in group}
    partitions = {}
    for name in names:
        members = [clip for clip in clips if roles[clip.video_id] == name]
        partitions[name] = {'sample_ids': [clip.sample_id for clip in members],
                            'videos': sorted({clip.video_id for clip in members}),
                            'clusters': sorted({video_cluster[clip.video_id] for clip in members}),
                            'count': len(members), 'fraction': len(members) / len(clips),
                            'class_counts': dict(Counter(clip.label for clip in members))}
    cross = [float(cosine[i, j]) for i, first in enumerate(videos)
             for j, second in enumerate(videos[:i])
             if video_cluster[first] != video_cluster[second]]
    cross_split = [float(cosine[i, j]) for i, first in enumerate(videos)
                   for j, second in enumerate(videos[:i]) if roles[first] != roles[second]]
    assert max(cross) < config.cosine_threshold
    assert all(roles[first] == roles[second] for first, second in edges)
    result = {'config': asdict(config), 'source_videos': len(videos), 'source_clips': len(clips),
              'cluster_count': len(components), 'components': components,
              'video_cluster': video_cluster, 'video_role': roles, 'partitions': partitions,
              'maximum_cross_cluster_cosine': max(cross),
              'maximum_cross_partition_cosine': max(cross_split),
              'edge_rule': '(phash<=8 and dhash<=8) OR cosine>=0.99',
              'cluster_identity': 'similarity-defined acquisition rig proxy, not patient identity',
              'external_used': False, 'vector_sha256': sha256(vector_path),
              'class_balance_used_for_split_only': True, 'performance_used_for_split': False}
    path = OUTPUT / 'rig_cluster_split.json'
    if path.exists():
        assert read_json(path) == json.loads(json.dumps(result))
    else:
        atomic_json(path, result)
    atomic_json(OUTPUT / 'rig_cluster_split.sha256.json', {'sha256': sha256(path)})
    print('rig clusters', len(components),
          {key: row['count'] for key, row in partitions.items()}, flush=True)
    return result


if __name__ == '__main__':
    freeze()
