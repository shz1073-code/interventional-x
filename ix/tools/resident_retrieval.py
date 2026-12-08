"""Verified in-process resident retrieval, preserving the accepted empty-only recovery."""
from __future__ import annotations

import threading
from typing import Any

from ix.registry.model_registry import ModelRegistry


class ResidentRetrieval:
    def __init__(self, registry: ModelRegistry) -> None:
        registry.resolve('qwen3_embedding_06b', production_default=True)
        registry.resolve('qwen3_reranker_06b', production_default=True)
        from resident_retrieval import RetrievalCore

        self.core = RetrievalCore()
        self.lock = threading.Lock()

    def retrieve(self, query: str, question: str) -> dict[str, Any]:
        with self.lock:
            return self.core.retrieve(query, question)

    def close(self) -> None:
        import gc
        import torch

        del self.core
        gc.collect()
        torch.cuda.empty_cache()
