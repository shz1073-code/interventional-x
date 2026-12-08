"""Read-only proof that frozen cropped cases still equal their original source pixels."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

from ix.data.cathaction import Clip, sample_indices
from ix.obs.runtime import ROOT, atomic_json, read_json, sha256


@dataclass(frozen=True)
class InputAuditConfig:
    cases: Path = ROOT / 'outputs/v4_p04/cases.json'
    output: Path = ROOT / 'outputs/v4_p04/input_audit.json'


def verify(config: InputAuditConfig = InputAuditConfig()) -> dict[str, Any]:
    pin = read_json(ROOT / 'configs/eval_suites/sha256.json')
    if sha256(config.cases) != pin['case_manifest_sha256']:
        raise ValueError('case_manifest_digest_changed')
    manifest = read_json(config.cases)
    records = []
    for case in manifest['cases']:
        clip = Clip(**case['metadata']['source_clip'])
        frames = case['frames']
        for name, frame_index in zip(frames, sample_indices(clip.start, clip.stop, len(frames))):
            source = clip.frame_path(frame_index)
            destination = Path(case['frame_root']) / name
            with Image.open(source) as image:
                expected = image.convert('L').crop(case['metadata']['source_fov_xyxy'])
            with Image.open(destination) as image:
                actual = image.convert('L')
                mismatch = actual.size != expected.size
                if mismatch or ImageChops.difference(actual, expected).getbbox():
                    raise ValueError('case_pixels_differ_from_original_source')
            records.append({'case_id': case['case_id'], 'frame_index': frame_index,
                            'source_sha256': sha256(source), 'input_sha256': sha256(destination),
                            'path': str(destination)})
    suite = read_json(ROOT / 'configs/eval_suites/doc_rag_v1.json')
    index = Path(suite['index'])
    index_manifest = read_json(index / 'manifest.json')
    if sha256(index / 'vectors.npy') != index_manifest['vectors_sha256']:
        raise ValueError('external_vector_digest_changed')
    result = {'passed': True, 'cases': len(manifest['cases']), 'frames': len(records),
              'case_manifest_sha256': sha256(config.cases), 'source_pixels_exact': True,
              'external_vectors_sha256': sha256(index / 'vectors.npy'), 'records': records}
    atomic_json(config.output, result)
    return result


if __name__ == '__main__':
    result = verify()
    print({key: value for key, value in result.items() if key != 'records'})
