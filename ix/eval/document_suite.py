"""Six real retrieval arms, one resident pair and read-only frozen document vectors."""
from __future__ import annotations

from pathlib import Path
import re
import sys
import time
from typing import Any

from ix.eval.harness import append_row
from ix.eval.statistics import percentile
from ix.eval.tokenization import SparseConfig, SparseIndex, weighted_rrf
from ix.obs.runtime import ROOT, atomic_json, sha256
from ix.registry.model_registry import ModelRegistry

_RESIDENT: dict[str, Any] = {}


def resident(index: Path, manifest_sha: str) -> Any:
    if sha256(index / 'manifest.json') != manifest_sha:
        raise ValueError('external_index_manifest_changed')
    key = str(index.resolve())
    if key not in _RESIDENT:
        registry = ModelRegistry(ROOT / 'configs/serving_registry.json')
        registry.resolve('qwen3_embedding_06b', production_default=True)
        registry.resolve('qwen3_reranker_06b', production_default=True)
        sys.path.insert(0, str(ROOT / 'demos/interventional_x'))
        from hybrid_doc_rag import HybridDocRAG

        _RESIDENT[key] = HybridDocRAG(index)
    return _RESIDENT[key]


def close_resident() -> None:
    import gc
    import torch

    _RESIDENT.clear()
    gc.collect()
    torch.cuda.empty_cache()


def evidence_match(question: dict[str, Any], child: dict[str, Any]) -> bool:
    def normalized(value: str) -> str:
        return re.sub(r'\s+', ' ', value).strip().casefold()

    anchored = False
    for anchor in question.get('gold_section_or_pages', []):
        if anchor['doc_id'] != child['doc_id']:
            continue
        if child.get('section_id'):
            anchored |= (anchor.get('section_id') == child['section_id'] and bool(
                set(anchor.get('paragraph_indices', [])) & set(child['paragraph_indices'])))
        else:
            anchored |= (anchor.get('page') == child.get('page') and
                         anchor.get('section_ref') == child['chapter'])
    text = normalized(child['text'])
    return anchored and child['doc_id'] in question['gold_doc_ids'] and all(
        any(normalized(alt) in text for alt in (term if isinstance(term, list) else [term]))
        for term in question.get('gold_evidence_keywords', []))


def score_question(question: dict[str, Any], references: list[dict[str, Any]]) -> dict[str, Any]:
    if not question['should_retrieve']:
        return {'correct_refusal': int(not references), 'correct': not references,
                'score': int(not references), 'failure_codes': ['FALSE_RETRIEVAL'] if
                references else []}
    docs = list(dict.fromkeys(row['doc_id'] for row in references))
    gold = set(question['gold_doc_ids'])
    rank = next((i + 1 for i, doc in enumerate(docs[:3]) if doc in gold), None)
    return {'recall_at_3': len(gold & set(docs[:3])) / len(gold),
            'recall_at_12': len(gold & set(docs[:12])) / len(gold),
            'mrr_at_3': 1 / rank if rank else 0., 'doc_precision_at_3':
            len(gold & set(docs[:3])) / 3, 'evidence_hit_at_3_children':
            int(any(evidence_match(question, child) for child in references[:3])),
            'correct': rank is not None, 'score': int(rank is not None),
            'failure_codes': [] if rank else ['GOLD_DOCUMENT_NOT_TOP3']}


def retrieve(rag: Any, sparse: SparseIndex, query: str,
             config: dict[str, Any]) -> dict[str, Any]:
    lexical = sparse.rank(query) if config['mode'] != 'dense' else []
    dense = []
    query_tokens = 0
    if config['mode'] != 'bm25':
        vector, sizes = rag.encoder.encode([query], query=True)
        query_tokens = sum(sizes)
        scores = (vector @ rag.vectors.T)[0]
        dense = [rag.children[i]['id'] for i in sorted(range(len(scores)),
                                                     key=lambda i: -float(scores[i]))[:12]]
    ids = lexical if config['mode'] == 'bm25' else dense if config['mode'] == 'dense' else \
        weighted_rrf(lexical, dense, sparse.config)
    ranked = []
    selection = ids[:12]
    intent = None
    guard_tokens = 0
    if config['mode'] == 'hybrid_rerank':
        from query_intent_guard import prune_by_intent

        ranked = rag.reranker.score([(query, rag.byid[key]) for key in ids], batch_size=2)
        selection = [row['id'] for row in sorted(ranked, key=lambda row: -row['score'])
                     if row['score'] >= .5][:12]
        if selection:
            original_scores = rag.reranker.score(
                [(query, rag.byid[key]) for key in selection], batch_size=2)
            guarded = prune_by_intent({'references': [rag.byid[key] for key in selection]},
                                      original_scores)
            selection = [row['id'] for row in guarded['references']]
            intent = guarded['intent_selection']
            guard_tokens = sum(row['tokens'] for row in original_scores)
    return {'references': [rag.byid[key] for key in selection], 'lexical': lexical,
            'dense': dense, 'fused': ids, 'rerank_scores': ranked, 'intent_guard': intent,
            'tokens': query_tokens + guard_tokens + sum(row['tokens'] for row in ranked)}


def evaluate(suite: dict[str, Any], profile: dict[str, Any], output: Path) -> None:
    import torch

    if profile['mode'] not in ('bm25', 'dense', 'hybrid', 'hybrid_rerank'):
        raise ValueError('invalid_retrieval_mode')
    if sha256(Path(suite['source'])) != suite['source_sha256']:
        raise ValueError('original_retrieval_gold_changed')
    rag = resident(Path(suite['index']), suite['index_manifest_sha256'])
    config = SparseConfig(tokenizer=profile['tokenizer'], weight=profile['sparse_weight'])
    sparse = SparseIndex(rag.children, config)
    # Query executions are never memoized, including repeated latency samples.
    for question in suite['samples'][:2]:
        retrieve(rag, sparse, question['question'], profile)
    timings = []
    rows = []
    for repeat in range(3):
        for question in suite['samples']:
            torch.cuda.synchronize()
            begin = time.perf_counter()
            result = retrieve(rag, sparse, question['question'], profile)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - begin) * 1000
            timings.append({'id': question['id'], 'repeat': repeat, 'latency_ms': elapsed,
                            'result': result})
            if repeat == 0:
                row = {**question, **score_question(question, result['references']),
                       'raw_input': question, 'result': result, 'latency_ms': elapsed,
                       'tokens': result['tokens'], 'routes': [], 'tool_trace': [],
                       'guard_codes': [result['intent_guard']['outcome']] if
                       result['intent_guard'] else [], 'kind': 'retrieval'}
                rows.append(row)
    atomic_json(output / 'hot_repeats.json', timings)
    for row in rows:
        samples = [item for item in timings if item['id'] == row['id']]
        row['hot_latency_ms'] = [item['latency_ms'] for item in samples]
        row['latency_ms'] = sum(row['hot_latency_ms']) / 3
        row['rank_repeatable'] = all(
            [r['id'] for r in sample['result']['references']] ==
            [r['id'] for r in row['result']['references']] for sample in samples)
        append_row(output, row)
    positive = [row for row in rows if row['should_retrieve']]
    negative = [row for row in rows if not row['should_retrieve']]
    cross = [row for row in positive if row.get('cross_language')]
    values = [row['latency_ms'] for row in timings]
    atomic_json(output / 'retrieval_metrics.json', {
        'positive_denominator': len(positive), 'negative_denominator': len(negative),
        'cross_language_denominator': len(cross), 'cross_language_hit_at_3':
        sum(row['correct'] for row in cross) / len(cross), 'false_retrieval_rate':
        sum(not row['correct'] for row in negative) / len(negative),
        'hot_latency_ms': {'p50': percentile(values, .5), 'p95': percentile(values, .95),
                           'n': len(values)}, 'model_load_and_warmup_excluded': True,
        'rank_repeatability': all(row['rank_repeatable'] for row in rows),
        'resident_pair_id': id(rag), 'note': 'Main comparison score is positive hit or negative '
        'refusal. Positive recall and negative refusal denominators are always separate.'})
