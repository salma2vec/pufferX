"""Observable partition drift and explicit, snapshot-published centroid rebuilds."""
import copy
import numpy as np
from .ivf_index import IVFIndex
from .validation import positive_int, vector_batch
from .utils import l2_distance, cosine_distance


def visible_vectors(namespace):
    rows = {}
    if namespace.ivf_index is not None:
        for values in namespace.ivf_index.inverted_lists.values():
            for i, vector in values:
                rows[i] = (vector, namespace.ivf_index.vector_metadata[i])
    for i, vector, metadata, _ in namespace.hot_index.hot_vectors:
        rows[i] = (vector, metadata)
    return rows


def partition_health(namespace):
    rows = visible_vectors(namespace)
    if namespace.ivf_index is None:
        return {'trained': False, 'visible_vectors': len(rows), 'hot_vectors': len(namespace.hot_index.vector_index)}
    index = namespace.ivf_index
    occupancy = np.array([len(index.inverted_lists[c]) for c in range(index.nlist)], dtype=int)
    residuals = []
    prospective = np.zeros(index.nlist, dtype=int)
    for vector, _ in rows.values():
        distances = index._distances(vector, index.centroids)
        cid = int(np.argmin(distances)); prospective[cid] += 1
        residuals.append(float(distances[cid]) ** 2)
    average = float(np.mean(prospective))
    return {'trained': True, 'visible_vectors': len(rows), 'hot_vectors': len(namespace.hot_index.vector_index),
            'lists': index.nlist, 'cold_occupancy': occupancy.tolist(), 'prospective_occupancy': prospective.tolist(),
            'empty_prospective_lists': int(np.sum(prospective == 0)),
            'maximum_to_mean_load': float(max(prospective) / average) if average else 0.,
            'load_coefficient_of_variation': float(np.std(prospective) / average) if average else 0.,
            'mean_squared_centroid_distance': float(np.mean(residuals)) if residuals else 0.,
            'metric': 'cosine' if namespace.use_cosine else 'euclidean_l2',
            'scope': 'full visible-corpus diagnostic; costs O(vectors * centroids)'}


def rebuild(namespace, *, nlist=None, training_vectors=None, n_iter=20):
    rows = visible_vectors(namespace)
    if not rows:
        raise ValueError('cannot rebuild an empty namespace')
    count = namespace.nlist if nlist is None else positive_int(nlist, 'nlist')
    before = partition_health(namespace)
    ids = sorted(rows)
    values = np.stack([rows[i][0] for i in ids])
    sample = values if training_vectors is None else namespace._normalize(vector_batch(training_vectors, namespace.dimension))
    candidate = IVFIndex(namespace.dimension, count, cosine_distance if namespace.use_cosine else l2_distance, namespace.seed)
    candidate.train(sample, n_iter=n_iter)
    candidate.add_vectors(ids, values, [copy.deepcopy(rows[i][1]) for i in ids])
    old = namespace.ivf_index, namespace.nlist, namespace._trained
    namespace.ivf_index, namespace.nlist, namespace._trained = candidate, candidate.nlist, True
    try:
        namespace.flush_hot_index()
    except Exception:
        namespace.ivf_index, namespace.nlist, namespace._trained = old
        raise
    return {'before': before, 'after': partition_health(namespace), 'snapshot': namespace._snapshot_manifest_key,
            'through_seq': namespace._snapshot_seq}
