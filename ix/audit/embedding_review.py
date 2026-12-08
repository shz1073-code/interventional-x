"""Video embedding similarity audit and a frozen dev-only sensitivity mask."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ix.data.cpu_protocol import cpu_clips
from ix.features.vlm_vision import KINDS, OUTPUT, load_feature
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256


@dataclass(frozen=True)
class EmbeddingReviewConfig:
    cosine_thresholds: tuple[float, ...] = (0.98, 0.99, 0.995)
    sensitivity_phash: float = 6.0
    sensitivity_dhash: float = 6.0
    sensitivity_cosine: float = 0.995
    external_top_k: int = 20


def normalized_mean(sequences: list[np.ndarray]) -> np.ndarray:
    mean = np.stack([value.astype('float32').mean(0) for value in sequences]).mean(0)
    return mean / max(float(np.linalg.norm(mean)), 1e-12)


def describe(values: list[float], thresholds: tuple[float, ...]) -> dict[str, Any]:
    return {'count': len(values), 'percentiles_min_p10_p50_p90_max':
            np.percentile(values, [0, 10, 50, 90, 100]).tolist() if values else [],
            'threshold_counts': {str(t): sum(value >= t for value in values) for t in thresholds}}


def review(config: EmbeddingReviewConfig = EmbeddingReviewConfig()) -> dict[str, Any]:
    clips = cpu_clips()
    videos = sorted({clip.video_id for clip in clips})
    grouped = {video: [clip for clip in clips if clip.video_id == video] for video in videos}
    vectors = np.stack([normalized_mean([load_feature(clip, KINDS[0]) for clip in grouped[video]])
                        for video in videos])
    similarity = np.clip(vectors @ vectors.T, -1, 1)
    positions = {video: index for index, video in enumerate(videos)}
    role = {video: grouped[video][0].role for video in videos}
    candidates = read_json(ROOT / 'reports/v4_p01a_dedup_candidates.json')
    audited = []
    removed = set()
    for pair in candidates['candidate_pairs_union']:
        if not pair['cross_internal']:
            continue
        left, right = pair['left'], pair['right']
        cosine = float(similarity[positions[left], positions[right]])
        selected = (pair['phash_median'] <= config.sensitivity_phash and
                    pair['dhash_median'] <= config.sensitivity_dhash and
                    cosine >= config.sensitivity_cosine)
        record = {**pair, 'cosine': cosine, 'sensitivity_exclusion': bool(selected),
                  'interpretation': 'high similarity candidate, not verified patient identity'}
        audited.append(record)
        if selected:
            removed.add(left if role[left] == 'internal_dev' else right)
    training = [video for video in videos if role[video] == 'train']
    external = [video for video in videos if role[video] == 'external_test']
    cross = similarity[np.ix_([positions[v] for v in training],
                              [positions[v] for v in external])]
    top = np.argsort(cross.ravel())[-config.external_top_k:][::-1]
    top_pairs = []
    joint_candidates = {frozenset((pair['left'], pair['right']))
                        for pair in candidates['candidate_pairs_union']
                        if pair['phash_median'] <= 8 and pair['dhash_median'] <= 8}
    for index in top:
        row, column = np.unravel_index(index, cross.shape)
        top_pairs.append({'train_video': training[row], 'external_video': external[column],
                          'cosine': float(cross[row, column]),
                          'phash_screen_joint_le8':
                              frozenset((training[row], external[column])) in joint_candidates})
    clean = [clip.sample_id for clip in clips
             if clip.role == 'internal_dev' and clip.video_id not in removed]
    mask = {'policy': asdict(config), 'removed_dev_video_ids': sorted(removed),
            'clean_dev_sample_ids': clean, 'clean_dev_count': len(clean),
            'original_dev_count': 771, 'primary_split_changed': False,
            'selection_uses_primary_internal_dev': True,
            'computed_without_labels_or_predictions': True,
            'interpretation': 'sensitivity subset only, not an identity adjudication'}
    atomic_json(OUTPUT / 'internal_dev_clean.json', mask)
    result = {'config': asdict(config), 'videos': len(videos),
              'aggregation': 'equal mean of clip frame-means, then one video L2 normalization',
              'train_dev_candidate_pairs': audited,
              'joint_le6': describe([row['cosine'] for row in audited
                                    if row['phash_median'] <= 6 and row['dhash_median'] <= 6],
                                   config.cosine_thresholds),
              'joint_le8': describe([row['cosine'] for row in audited
                                    if row['phash_median'] <= 8 and row['dhash_median'] <= 8],
                                   config.cosine_thresholds),
              'train_external_pair_count': int(cross.size), 'train_external_top20': top_pairs,
              'train_external_cosine_summary': describe(cross.ravel().tolist(),
                                                       config.cosine_thresholds),
              'clean_dev': mask, 'clean_mask_sha256': sha256(OUTPUT / 'internal_dev_clean.json'),
              'conclusion_scope': 'Cosine and hashes screen similarity. Neither proves source '
                                  'identity or establishes absence of leakage.',
              'primary_split_changed': False}
    atomic_json(ROOT / 'reports/v4_p01b_embedding_dedup_review.json', result)
    path = OUTPUT / 'video_embedding_vectors.npz'
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream, videos=np.asarray(videos), vectors=vectors)
    temporary.replace(path)
    print('embedding audit', result['joint_le6'], 'clean_dev', len(clean), flush=True)
    return result


if __name__ == '__main__':
    review()
