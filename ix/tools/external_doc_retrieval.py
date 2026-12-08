"""Read-only document retrieval with resident models and original-query relevance checks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import time
from typing import Any

from ix.obs.runtime import ROOT, read_json, sha256
from ix.registry.model_registry import ModelRegistry
from ix.tools.sparse_retrieval import SparseConfig, SparseIndex, weighted_rrf


@dataclass(frozen=True)
class ExternalRetrievalConfig:
    index: Path
    manifest_sha256: str
    sparse_weight: float = 0.35
    limit: int = 3
    max_text_characters: int = 1800

    def __post_init__(self) -> None:
        if len(self.manifest_sha256) != 64 or not 1 <= self.limit <= 12:
            raise ValueError('invalid_document_retrieval_config')
        if not 100 <= self.max_text_characters <= 1800:
            raise ValueError('invalid_reference_context_budget')


def ranked_references(rag: Any, sparse: SparseIndex, query: str,
                      question: str) -> dict[str, Any]:
    from query_intent_guard import prune_by_intent

    lexical = sparse.rank(query)
    vector, _ = rag.encoder.encode([query], query=True)
    scores = (vector @ rag.vectors.T)[0]
    dense = [rag.children[index]['id'] for index in
             sorted(range(len(scores)), key=lambda index: -float(scores[index]))[:12]]
    fused = weighted_rrf(lexical, dense, sparse.config)
    reranked = rag.reranker.score([(query, rag.byid[key]) for key in fused], batch_size=2)
    selected = [row['id'] for row in sorted(reranked, key=lambda row: -row['score'])
                if row['score'] >= 0.5][:12]
    intent = None
    if selected:
        original_scores = rag.reranker.score([(question, rag.byid[key]) for key in selected],
                                            batch_size=2)
        guarded = prune_by_intent({'references': [rag.byid[key] for key in selected]},
                                  original_scores)
        selected = [row['id'] for row in guarded['references']]
        intent = guarded['intent_selection']
    return {'references': [rag.byid[key] for key in selected], 'lexical_candidates': lexical,
            'dense_candidates': dense, 'fused_candidates': fused,
            'rerank_scores': reranked, 'intent_guard': intent}


def reference_facts(references: list[dict[str, Any]], maximum: int
                    ) -> list[dict[str, str]]:
    # The citation identity is the slot value; the passage stays in text, never in a command.
    return [{'subject': 'general_principle', 'predicate': 'reference',
             'value': reference['id'], 'text': reference['text'][:maximum]}
            for reference in references]


class ExternalDocRetrieval:
    def __init__(self, registry: ModelRegistry, config: ExternalRetrievalConfig) -> None:
        registry.resolve('qwen3_embedding_06b', production_default=True)
        registry.resolve('qwen3_reranker_06b', production_default=True)
        if sha256(config.index / 'manifest.json') != config.manifest_sha256:
            raise ValueError('external_index_manifest_changed')
        sys.path.insert(0, str(ROOT / 'demos/interventional_x'))
        from hybrid_doc_rag import HybridDocRAG

        self.config = config
        self.rag = HybridDocRAG(config.index)
        self.sparse = SparseIndex(self.rag.children,
                                   SparseConfig(tokenizer='bigram', weight=config.sparse_weight))
        self.lock = threading.Lock()

    def retrieve(self, query: str, question: str) -> dict[str, Any]:
        if not query.strip() or not question.strip():
            raise ValueError('empty_retrieval_query')
        started = time.perf_counter()
        with self.lock:
            result = ranked_references(self.rag, self.sparse, query, question)
            initial = None
            if not result['references'] and query.strip() != question.strip():
                initial = result
                result = ranked_references(self.rag, self.sparse, question, question)
        references = result['references'][:self.config.limit]
        return {**result, 'status': 'completed', 'outcome': 'hits' if references else 'empty',
                'count': len(references), 'references': references,
                'facts': reference_facts(references, self.config.max_text_characters),
                'card_scope': 'general_principle', 'backend': 'A4_bigram_rerank_guard',
                'recovery': {'strategy': 'empty_then_intent',
                             'attempted': initial is not None, 'initial': initial},
                'manifest_sha256': self.config.manifest_sha256,
                'latency_ms': (time.perf_counter() - started) * 1000}

    def close(self) -> None:
        import gc
        import torch

        del self.rag
        gc.collect()
        torch.cuda.empty_cache()


def configured_retrieval(registry: ModelRegistry, path: Path) -> ExternalDocRetrieval:
    config = read_json(path)
    config['index'] = Path(config['index'])
    return ExternalDocRetrieval(registry, ExternalRetrievalConfig(**config))
