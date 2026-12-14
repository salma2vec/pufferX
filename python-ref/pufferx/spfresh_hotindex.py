"""hot in-memory index for immediate write visibility"""

import json
import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Callable
from collections import deque
import time
import copy

from .utils import seeded_rng, l2_distance
from .io_formats import ChunkHeader, serialize_vectors
from .storage import Storage
from .validation import query_vector, ids_and_metadata, positive_int


class SPFreshHotIndex:
    """Exact in-memory hot buffer. Namespace orchestrates durable writes and flushes."""

    def __init__(
        self,
        dimension: int,
        max_hot_vectors: int = 10000,
        distance_fn: Callable[[np.ndarray, np.ndarray], float] = l2_distance,
        seed: Optional[int] = None,
    ):
        if dimension <= 0:
            raise ValueError(f"dimension must be > 0, got {dimension}")
        if max_hot_vectors <= 0:
            raise ValueError(f"max_hot_vectors must be > 0, got {max_hot_vectors}")

        self.dimension = dimension
        self.max_hot_vectors = max_hot_vectors
        self.distance_fn = distance_fn
        self.seed = seed

        self.hot_vectors: List[Tuple[int, np.ndarray, Dict[str, Any], float]] = []
        self.vector_index: Dict[int, int] = {}
        self.wal_entries: deque = deque()

    def add_vector(
        self, vector_id: int, vector: np.ndarray, metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """add/update vector, returns False if full"""
        if not isinstance(vector, np.ndarray):
            raise TypeError(f"vector must be numpy array, got {type(vector)}")
        if vector.ndim != 1:
            raise ValueError(f"vector must be 1D array, got shape {vector.shape}")
        if vector.shape[0] != self.dimension:
            raise ValueError(f"Vector dimension {vector.shape[0]} != {self.dimension}")

        vector = query_vector(vector, self.dimension)
        ids, metas = ids_and_metadata([vector_id], 1, [metadata or {}])
        vector_id, meta = ids[0], metas[0]
        timestamp = time.time()

        if vector_id in self.vector_index:
            idx = self.vector_index[vector_id]
            self.hot_vectors[idx] = (vector_id, vector.copy(), meta, timestamp)
            self.wal_entries.append((vector_id, vector.copy(), copy.deepcopy(meta), timestamp))
            return True

        if len(self.hot_vectors) >= self.max_hot_vectors:
            return False

        self.hot_vectors.append((vector_id, vector.copy(), meta, timestamp))
        self.vector_index[vector_id] = len(self.hot_vectors) - 1
        self.wal_entries.append((vector_id, vector.copy(), meta, timestamp))

        return True

    def search(
        self, query: np.ndarray, k: int = 10, metadata_filter: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[int, float, Dict[str, Any]]]:
        """search hot index only"""
        query = query_vector(query, self.dimension)
        k = positive_int(k, "k")
        candidates = []
        for vector_id, vector, metadata, _ in self.hot_vectors:
            if metadata_filter:
                if not self._matches_filter(metadata, metadata_filter):
                    continue

            distance = self.distance_fn(query, vector)
            candidates.append((vector_id, distance, copy.deepcopy(metadata)))

        candidates.sort(key=lambda x: (x[1], x[0]))
        return candidates[:k]

    def _matches_filter(self, metadata: Dict[str, Any], filter_dict: Dict[str, Any]) -> bool:
        """equality matching"""
        for key, value in filter_dict.items():
            if key not in metadata or metadata[key] != value:
                return False
        return True

    def flush_wal_to_storage(self, storage: Storage, wal_key: str) -> int:
        """flush wal to storage, append to existing if present"""
        if not self.wal_entries:
            return 0

        wal_data = []
        for vector_id, vector, metadata, timestamp in self.wal_entries:
            entry = {
                "vector_id": int(vector_id),
                "vector": vector.tolist(),
                "metadata": metadata,
                "timestamp": float(timestamp),
            }
            wal_data.append(entry)

        count = len(wal_data)

        try:
            existing_wal_data = storage.get_chunk(wal_key)
            existing_wal = json.loads(existing_wal_data.decode("utf-8"))
            if not isinstance(existing_wal, list):
                raise ValueError(f"Corrupted WAL at {wal_key}: expected list, got {type(existing_wal)}")
            wal_data = existing_wal + wal_data
        except KeyError:
            pass

        try:
            wal_bytes = json.dumps(wal_data, allow_nan=False).encode("utf-8")
            storage.put_chunk(wal_key, wal_bytes, "wal")
        except OSError as e:
            raise OSError(f"Failed to flush WAL to {wal_key}: {e}") from e

        self.wal_entries.clear()
        return count

    def get_flush_batch(self) -> List[Tuple[int, np.ndarray, Dict[str, Any]]]:
        """get all hot vectors for merging"""
        return [(vid, vec.copy(), copy.deepcopy(meta)) for vid, vec, meta, _ in self.hot_vectors]

    def delete(self, ids):
        ids = set(ids)
        before = len(self.hot_vectors)
        self.hot_vectors = [row for row in self.hot_vectors if row[0] not in ids]
        self.vector_index = {row[0]: i for i, row in enumerate(self.hot_vectors)}
        self.wal_entries = deque(row for row in self.wal_entries if row[0] not in ids)
        return before - len(self.hot_vectors)

    def clear(self):
        """clear after successful flush"""
        self.hot_vectors.clear()
        self.vector_index.clear()
        self.wal_entries.clear()

    def get_stats(self) -> Dict[str, Any]:
        return {
            "num_vectors": len(self.hot_vectors),
            "max_vectors": self.max_hot_vectors,
            "utilization": len(self.hot_vectors) / self.max_hot_vectors if self.max_hot_vectors > 0 else 0.0,
            "wal_entries": len(self.wal_entries),
        }
