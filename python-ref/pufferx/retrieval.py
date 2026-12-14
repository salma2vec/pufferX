"""Counted one-pass IVF/hot retrieval and inspectable reciprocal-rank fusion."""
import copy
from numbers import Integral
import math
import numpy as np
from .validation import query_vector, positive_int
from .ivf_index import IVFIndex


def search_report(namespace, query, k=10, *, nprobe=16, exact=False, max_distances=None,
                  metadata_filter=None, text_query=None, candidate_limit=None, rrf_constant=60.):
    query = query_vector(query, namespace.dimension)
    k = positive_int(k, 'k'); nprobe = positive_int(nprobe, 'nprobe')
    if max_distances is not None and (isinstance(max_distances, bool) or not isinstance(max_distances, Integral) or max_distances < 0):
        raise ValueError('max_distances must be a nonnegative integer or None')
    if not isinstance(exact, bool):
        raise ValueError('exact must be boolean')
    if not math.isfinite(rrf_constant) or rrf_constant <= 0:
        raise ValueError('rrf_constant must be positive and finite')
    if metadata_filter is not None and not isinstance(metadata_filter, dict):
        raise ValueError('metadata_filter must be a dictionary')
    if text_query is not None and not isinstance(text_query, str):
        raise ValueError('text_query must be a string or None')
    limit = positive_int(candidate_limit if candidate_limit is not None else max(k * 4, 16), 'candidate_limit')
    if limit < k:
        raise ValueError('candidate_limit must be at least k')
    if namespace.use_cosine:
        norm = np.linalg.norm(query); query = query / norm if norm else query
    hot = {i: (v, m) for i, v, m, _ in namespace.hot_index.hot_vectors}
    cold = namespace.ivf_index
    eligible_hot = {i for i, (_, meta) in hot.items() if IVFIndex._matches_filter(meta, metadata_filter)}
    eligible_cold = set() if cold is None else {i for i in cold._locations if i not in hot and IVFIndex._matches_filter(cold.vector_metadata[i], metadata_filter)}
    eligible = eligible_hot | eligible_cold
    scores = {}
    stats = {'distance_evaluations': 0, 'centroid_evaluations': 0, 'vector_evaluations': 0,
             'list_expansions': 0, 'rows_examined': 0, 'eligible_vectors': len(eligible),
             'metadata_rows_tested': (len(hot) + (len(set(cold._locations) - set(hot)) if cold is not None else 0)) if metadata_filter else 0,
             'snapshot_seq': namespace._snapshot_seq, 'visible_seq': namespace._last_seq}
    exhausted = False
    class Exhausted(Exception):
        pass
    def distance(vector, centroid=False):
        if max_distances is not None and stats['distance_evaluations'] >= max_distances:
            raise Exhausted()
        value = float(namespace.hot_index.distance_fn(query, vector))
        if not math.isfinite(value):
            raise ValueError('nonfinite vector distance')
        stats['distance_evaluations'] += 1
        stats['centroid_evaluations' if centroid else 'vector_evaluations'] += 1
        return value
    try:
        for i in sorted(eligible_hot):
            scores[i] = (distance(hot[i][0]), hot[i][1])
        if eligible_cold:
            centers = [(distance(center, True), cid) for cid, center in enumerate(cold.centroids)]
            centers.sort()
            probes = cold.nlist if exact else min(nprobe, cold.nlist)
            for _, cid in centers[:probes]:
                stats['list_expansions'] += 1
                for i, vector in cold.inverted_lists[cid]:
                    stats['rows_examined'] += 1
                    if i in eligible_cold:
                        scores[i] = (distance(vector), cold.vector_metadata[i])
    except Exhausted:
        exhausted = True
    vector_exact = eligible <= scores.keys()
    status = 'exact' if vector_exact else 'budget_exhausted' if exhausted else 'approximate'
    vector_rows = sorted(scores.items(), key=lambda row: (row[1][0], row[0]))[:limit]
    text_rows = namespace.bm25_index.search(text_query, k=limit, metadata_filter=metadata_filter) if text_query else []
    stats['text_postings_visited'] = sum(len(namespace.bm25_index.postings.get(term, {})) for term in namespace.bm25_index.tokenizer.tokenize(text_query or ''))
    results = {}
    for rank, (i, (value, metadata)) in enumerate(vector_rows, 1):
        results[i] = {'id': i, 'distance': value, 'metadata': copy.deepcopy(metadata), 'vector_rank': rank,
                      'text_rank': None, 'vector_contribution': 1. / (rrf_constant + rank), 'text_contribution': 0.}
    for rank, (i, bm25, metadata) in enumerate(text_rows, 1):
        row = results.setdefault(i, {'id': i, 'distance': None, 'metadata': copy.deepcopy(metadata),
                                     'vector_rank': None, 'vector_contribution': 0.})
        row.update(text_rank=rank, text_contribution=1. / (rrf_constant + rank), bm25=bm25)
    for row in results.values():
        row['score'] = -(row['vector_contribution'] + row['text_contribution']) if text_query else row['distance']
    ordered = sorted(results.values(), key=lambda row: (row['score'], row['id']))[:k]
    return {'results': ordered, 'status': status, 'vector_exact': vector_exact, 'stats': stats,
            'ranking': {'method': 'reciprocal_rank_fusion' if text_query else 'vector_distance',
                        'rrf_constant': rrf_constant if text_query else None, 'candidate_limit_per_modality': limit,
                        'scope': 'RRF over truncated modality candidate pools' if text_query else 'visible vector IDs'}}
