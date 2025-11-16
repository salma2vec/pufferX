"""hot in-memory index for immediate write visibility"""

import json
import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Callable
from collections import deque
import time

from .utils import seeded_rng, l2_distance
from .io_formats import ChunkHeader, serialize_vectors
from .storage import Storage


class SPFreshHotIndex:
    """spfresh-style hot index: writes visible immediately, flushed async"""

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

        timestamp = time.time()
        meta = metadata.copy() if metadata else {}

        if vector_id in self.vector_index:
            idx = self.vector_index[vector_id]
            self.hot_vectors[idx] = (vector_id, vector.copy(), meta, timestamp)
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
        candidates = []
        for vector_id, vector, metadata, _ in self.hot_vectors:
            if metadata_filter:
                if not self._matches_filter(metadata, metadata_filter):
                    continue

            distance = self.distance_fn(query, vector)
            candidates.append((vector_id, distance, metadata))

        candidates.sort(key=lambda x: x[1])
        return candidates[:k]

    def _matches_filter(self, metadata: Dict[str, Any], filter_dict: Dict[str, Any]) -> bool:
        """equality matching"""
        for key, value in filter_dict.items():
            if key not in metadata or metadata[key] != value:
                return False
        return True

    def flush_wal_to_storage(self, storage: Storage, wal_key: str) -> Tuple[int, int]:
        """flush wal to storage, append to existing if present"""
        if not self.wal_entries:
            return 0, 0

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
        except (json.JSONDecodeError, ValueError):
            pass

        try:
            wal_bytes = json.dumps(wal_data).encode("utf-8")
            storage.put_chunk(wal_key, wal_bytes, "wal")
        except OSError as e:
            raise OSError(f"Failed to flush WAL to {wal_key}: {e}") from e

        self.wal_entries.clear()
        return count, len(wal_bytes)

    def get_flush_batch(self) -> List[Tuple[int, np.ndarray, Dict[str, Any]]]:
        """get all hot vectors for merging"""
        return [(vid, vec, meta) for vid, vec, meta, _ in self.hot_vectors]

    def clear(self):
        """clear after successful flush"""
        self.hot_vectors.clear()
        self.vector_index.clear()

    def get_stats(self) -> Dict[str, Any]:
        return {
            "num_vectors": len(self.hot_vectors),
            "max_vectors": self.max_hot_vectors,
            "utilization": len(self.hot_vectors) / self.max_hot_vectors if self.max_hot_vectors > 0 else 0.0,
            "wal_entries": len(self.wal_entries),
        }
