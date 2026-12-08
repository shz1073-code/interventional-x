"""Content-verified model selection without importing a model runtime."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ix.config.schema import ModelSpec, strict_construct
from ix.obs.runtime import read_json, sha256


class UnsafeArtifactError(ValueError):
    """An unsafe or unapproved artifact was requested as a production default."""


class ModelRegistry:
    def __init__(self, path: Path) -> None:
        self.path = path
        document = read_json(path)
        self.default_adapter = document['default_adapter']
        self.models = {key: strict_construct(ModelSpec, value)
                       for key, value in document['models'].items()}
        self.unsafe_digests = {digest for spec in self.models.values()
                               if spec.status.startswith('deprecated_unsafe')
                               for name, digest in spec.files.items()
                               if name.endswith('.safetensors')}
        if any(key != spec.artifact_id for key, spec in self.models.items()):
            raise ValueError('registry_key_mismatch')
        self.resolve(self.default_adapter, production_default=True, verify=False)

    def resolve(self, artifact_id: str, production_default: bool = False,
                verify: bool = True) -> ModelSpec:
        spec = self.models[artifact_id]
        unsafe_alias = any(digest in self.unsafe_digests for name, digest in spec.files.items()
                           if name.endswith('.safetensors'))
        if production_default and (spec.status not in ('approved_candidate', 'base_verified') or
                                   unsafe_alias):
            raise UnsafeArtifactError(f'Unsafe production default status: {spec.status}')
        if verify:
            self.verify(spec)
        return spec

    def verify(self, spec: ModelSpec) -> None:
        root = Path(spec.path).resolve(strict=True)
        for relative, digest in spec.files.items():
            path = (root / relative).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError('artifact_path_escape')
            if sha256(path) != digest:
                raise ValueError(f'artifact_checksum_mismatch: {spec.artifact_id}/{relative}')

    def audit(self) -> dict[str, Any]:
        for spec in self.models.values():
            self.verify(spec)
        return {'artifacts': len(self.models), 'registry_sha256': sha256(self.path),
                'default_adapter': self.default_adapter, 'checksums_verified': True}
