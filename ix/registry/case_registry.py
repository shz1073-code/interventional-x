"""Case manifests are explicit data; no case identifiers are compiled into production."""
from __future__ import annotations

from dataclasses import dataclass, replace
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from ix.obs.runtime import sha256


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    frame_root: Path
    frames: tuple[str, ...]
    fov_xyxy: tuple[int, int, int, int]
    metadata: dict[str, Any]
    frame_sha256: tuple[str, ...] = ()


class CaseRegistry:
    def __init__(self, allowed_roots: tuple[Path, ...]) -> None:
        self.allowed_roots = tuple(path.resolve(strict=True) for path in allowed_roots)
        self.cases: dict[str, CaseSpec] = {}

    def register(self, record: dict[str, Any]) -> CaseSpec:
        if set(record) - {'case_id', 'frame_root', 'frames', 'fov_xyxy', 'metadata'}:
            raise ValueError('unknown_case_fields')
        root = Path(record['frame_root']).resolve(strict=True)
        if not any(root.is_relative_to(allowed) for allowed in self.allowed_roots):
            raise ValueError('case_root_outside_boundary')
        case_id = record['case_id']
        if type(case_id) is not str or not case_id or len(case_id) > 128:
            raise ValueError('invalid_case_id')
        frames = record['frames']
        if (type(frames) is not list or not 1 <= len(frames) <= 10000 or
                any(type(name) is not str for name in frames)):
            raise ValueError('invalid_frames')
        box = record['fov_xyxy']
        metadata = record.get('metadata', {})
        if type(metadata) is not dict:
            raise ValueError('invalid_metadata')
        json.dumps(metadata, allow_nan=False)
        if 'source_frames' in metadata:
            source = metadata['source_frames']
            if (type(source) is not list or
                    [item.get('path') for item in source] != frames or
                    any(type(item.get('frame_index')) is not int for item in source)):
                raise ValueError('source_frames_not_bound_to_registered_files')
        if (len(box) != 4 or any(type(x) is not int for x in box) or min(box) < 0 or
                box[2] <= box[0] or box[3] <= box[1]):
            raise ValueError('invalid_fixed_fov')
        sizes = set()
        checksums = []
        for name in frames:
            path = (root / name).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError('frame_path_escape')
            with Image.open(path) as image:
                if image.width * image.height > 16_000_000:
                    raise ValueError('decoded_frame_pixel_limit')
                image.verify()
            with Image.open(path) as image:
                sizes.add(image.size)
            checksums.append(sha256(path))
        if len(sizes) != 1:
            raise ValueError('mixed_frame_dimensions')
        width, height = next(iter(sizes))
        if box[2] > width or box[3] > height:
            raise ValueError('fov_out_of_bounds')
        spec = CaseSpec(case_id, root, tuple(frames), tuple(box), deepcopy(metadata),
                        tuple(checksums))
        if case_id in self.cases and self.cases[case_id] != spec:
            raise ValueError('case_id_already_bound')
        self.cases[case_id] = spec
        return self.get(case_id)

    def load(self, path: Path) -> None:
        document = json.loads(path.read_text())
        for record in document['cases']:
            self.register(record)

    def import_directory(self, directory: Path) -> None:
        for path in sorted(directory.glob('*/case.json')):
            record = json.loads(path.read_text())
            self.register(record)

    def get(self, case_id: str) -> CaseSpec:
        spec = self.cases[case_id]
        return replace(spec, metadata=deepcopy(spec.metadata))

    def frames(self, case_id: str, window: tuple[int, int] | None = None) -> list[np.ndarray]:
        spec = self.get(case_id)
        start, stop = window if window is not None else (0, len(spec.frames) - 1)
        if not 0 <= start <= stop < len(spec.frames):
            raise ValueError('window_out_of_case_bounds')
        images = []
        for index in np.rint(np.linspace(start, stop, 16)).astype(int):
            path = (spec.frame_root / spec.frames[index]).resolve(strict=True)
            if not path.is_relative_to(spec.frame_root):
                raise ValueError('frame_path_escape')
            if sha256(path) != spec.frame_sha256[index]:
                raise ValueError('registered_frame_content_changed')
            with Image.open(path) as image:
                if image.width < spec.fov_xyxy[2] or image.height < spec.fov_xyxy[3]:
                    raise ValueError('frame_dimensions_changed')
                crop = image.convert('L').crop(spec.fov_xyxy)
                frame = np.frombuffer(crop.tobytes(), dtype=np.uint8)
                images.append(frame.reshape((crop.height, crop.width)).copy())
        return images
