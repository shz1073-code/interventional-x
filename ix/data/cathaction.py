"""Verify the inherited CathAction protocol without changing source identities."""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ix.obs.runtime import ROOT, atomic_json, read_json, sha256


@dataclass(frozen=True)
class Clip:
    sample_id: str
    video_id: str
    start: int
    stop: int
    label: int
    role: str
    source: str
    csv_line: int

    @property
    def length(self) -> int:
        return self.stop - self.start + 1

    def frame_path(self, index: int) -> Path:
        return frame_root() / self.video_id / f'{self.video_id}_{index:010d}.jpg'


def frame_root() -> Path:
    return ROOT / 'data/raw/cathaction/video_action_understanding/video_frames'


def sample_indices(start: int, stop: int, count: int) -> list[int]:
    """Fixed-sized probes repeat short intervals explicitly, never extrapolate."""
    return np.rint(np.linspace(start, stop, count)).astype(int).tolist()


def load_clips() -> list[Clip]:
    directory = ROOT / 'data/processed/cathaction_video_holdout_v1'
    protocol = read_json(directory / 'protocol.json')
    clips = []
    files = [('training', 'train', 'train_samples.jsonl'),
             ('validation', 'internal_dev', 'validation_samples.jsonl'),
             ('external_validation', 'external_test', 'external_validation_samples.jsonl')]
    for old_role, role, filename in files:
        path = directory / filename
        assert sha256(path) == protocol['samples'][old_role]['sha256']
        import json

        for line in path.read_text().splitlines():
            record = json.loads(line)
            annotation = record['annotation']
            clips.append(Clip(
                record['sample_id'], annotation['video_id'], annotation['start_frame'],
                annotation['stop_frame'], record['raw_action_class'], role,
                record['split'], record['csv_line']
            ))
    assert len(clips) == 5176
    assert len({clip.sample_id for clip in clips}) == len(clips)
    assert len({clip.video_id for clip in clips}) == 477
    return clips


def verify_sources(clips: list[Clip]) -> dict[str, Any]:
    directory = ROOT / 'data/processed/cathaction_video_holdout_v1'
    protocol = read_json(directory / 'protocol.json')
    quarantine_path = ROOT / 'data/processed/cathaction_action_draft/quarantine.jsonl'
    import json

    quarantine = [json.loads(line) for line in quarantine_path.read_text().splitlines()]
    assert len(quarantine) == 23
    sources = {}
    accepted = {(clip.source, clip.csv_line): clip for clip in clips}
    excluded = {(row['split'], row['csv_line']) for row in quarantine}
    for source in ('training', 'validation'):
        path = frame_root().parent / f'{source}.csv'
        assert sha256(path) == protocol['sources'][source]['csv']['sha256']
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        for line, row in enumerate(rows, 2):
            key = (source, line)
            if key in excluded:
                assert key not in accepted
                continue
            clip = accepted[key]
            assert (row['video_id'], int(row['start_frame']), int(row['stop_frame']),
                    int(row['all_action_classes'])) == (
                        clip.video_id, clip.start, clip.stop, clip.label
                    )
        sources[source] = {'sha256': sha256(path), 'rows': len(rows)}
    inventories = {}
    for video in sorted({clip.video_id for clip in clips}):
        available = {int(path.stem.rsplit('_', 1)[1]): path.stat().st_size
                     for path in (frame_root() / video).glob('*.jpg')}
        assert available and all(size > 0 for size in available.values())
        for clip in (item for item in clips if item.video_id == video):
            assert all(index in available for index in range(clip.start, clip.stop + 1))
        inventories[video] = {'frames': len(available), 'first': min(available),
                              'last': max(available)}
    return {'sources': sources, 'quarantine_sha256': sha256(quarantine_path),
            'quarantined_rows': quarantine, 'frame_inventory': inventories,
            'frame_check': 'all interval filenames and nonzero sizes, sampled full decode later',
            'historical_external_role': protocol['evaluation_roles']['external_validation']}


def freeze_split(clips: list[Clip], dedup: dict[str, Any]) -> dict[str, Any]:
    """Preserve official test. Move linked train videos into dev, never the reverse."""
    dev = {clip.video_id for clip in clips if clip.role == 'internal_dev'}
    fit = {clip.video_id for clip in clips if clip.role == 'train'}
    external = {clip.video_id for clip in clips if clip.role == 'external_test'}
    for group in dedup['suspected_clusters']:
        if set(group) & dev:
            dev.update(set(group) & fit)
    moved = fit & dev
    fit -= dev
    roles = {video: 'train' for video in fit}
    roles.update({video: 'internal_dev' for video in dev})
    roles.update({video: 'external_test' for video in external})
    overlap = set()
    for group in dedup['suspected_clusters']:
        if set(group) & (fit | dev):
            overlap.update(set(group) & external)
    rows = [{**asdict(clip), 'role': roles[clip.video_id]} for clip in clips]
    result = {
        'version': 'v4_p01', 'clips': rows, 'moved_train_to_dev_videos': sorted(moved),
        'strict_external_excluded_videos': sorted(overlap),
        'source_protocol_sha256': sha256(
            ROOT / 'data/processed/cathaction_video_holdout_v1/protocol.json'
        ),
        'split_policy': 'official external unchanged, suspected clusters co-group internal',
        'external_policy': 'forward-locked, no fitting/tuning, one test per selected method',
        'historical_note': 'original external validation has prior project evaluations, '
                           'so it is not historically untouched',
        'dedup_sha256': sha256(ROOT / 'reports/v4_p01_dedup_audit.json')
    }
    path = ROOT / 'outputs/v4_p01/cathaction_v4_split.json'
    if path.exists():
        assert read_json(path) == result, 'Frozen split may not be overwritten'
    else:
        atomic_json(path, result)
    atomic_json(path.with_suffix('.sha256.json'), {'sha256': sha256(path)})
    return result


def frozen_clips() -> list[Clip]:
    path = ROOT / 'outputs/v4_p01/cathaction_v4_split.json'
    assert sha256(path) == read_json(path.with_suffix('.sha256.json'))['sha256']
    return [Clip(**row) for row in read_json(path)['clips']]
