"""Original video split frozen prospectively for the CPU phase, without hash-based moves."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from itertools import combinations

from ix.data.cathaction import Clip, load_clips, verify_sources
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256

OUTPUT = ROOT / 'outputs/cpu_protocol'


def prepare_protocol() -> None:
    clips = load_clips()
    source = verify_sources(clips)
    expected = {'train': 3296, 'internal_dev': 771, 'external_test': 1109}
    assert dict(Counter(clip.role for clip in clips)) == expected
    videos = {role: {clip.video_id for clip in clips if clip.role == role} for role in expected}
    assert len(videos['external_test']) == 285
    assert all(not videos[left] & videos[right] for left, right in combinations(videos, 2))
    atomic_json(OUTPUT / 'source_audit.json', source)
    path = OUTPUT / 'cathaction_p01a_split.json'
    result = {
        'version': 'p01a_original_split_v1', 'clips': [asdict(clip) for clip in clips],
        'counts': expected, 'videos': {role: sorted(ids) for role, ids in videos.items()},
        'protocol_sha256': sha256(
            ROOT / 'data/processed/cathaction_video_holdout_v1/protocol.json'
        ),
        'dedup_policy': 'candidates only, no exclusion or regrouping before P0-1B review',
        'class_names': [f'class_{number}' for number in range(6)],
        'external_policy': 'no fitting or selection, one final prediction per locked method',
        'history': 'This external validation had prior project evaluations. The P0-1A '
                   'protocol is prospectively locked and is not a newly unseen cohort.'
    }
    if path.exists():
        assert read_json(path) == result
    else:
        atomic_json(path, result)
    atomic_json(OUTPUT / 'split_sha256.json', {'sha256': sha256(path)})


def cpu_clips() -> list[Clip]:
    path = OUTPUT / 'cathaction_p01a_split.json'
    assert sha256(path) == read_json(OUTPUT / 'split_sha256.json')['sha256']
    return [Clip(**row) for row in read_json(path)['clips']]
