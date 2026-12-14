"""Shared input validation. Validate whole batches before mutating an index."""
import copy
import json
import numbers
import numpy as np


def vector_batch(vectors, dimension):
    values = np.array(vectors, dtype=np.float32, copy=True)
    if values.ndim != 2 or values.shape[1] != dimension:
        raise ValueError(f"vectors must have shape (n, {dimension})")
    if not np.all(np.isfinite(values)):
        raise ValueError("vectors must be finite")
    return values


def query_vector(query, dimension):
    values = np.asarray(query, dtype=np.float32)
    if values.shape != (dimension,) or not np.all(np.isfinite(values)):
        raise ValueError(f"query must be a finite vector with shape ({dimension},)")
    return values


def ids_and_metadata(ids, count, metadata=None):
    ids = list(ids)
    if len(ids) != count:
        raise ValueError("IDs and values length mismatch")
    if any(isinstance(i, bool) or not isinstance(i, numbers.Integral) for i in ids):
        raise ValueError("IDs must be integers")
    ids = [int(i) for i in ids]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate IDs within a batch")
    metadata = [{} for _ in ids] if metadata is None else list(metadata)
    if len(metadata) != count or any(not isinstance(m, dict) for m in metadata):
        raise ValueError("metadata must contain one dictionary per ID")
    json.dumps(metadata, allow_nan=False)
    return ids, copy.deepcopy(metadata)


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)
