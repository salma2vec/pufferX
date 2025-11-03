"""server/namespace orchestration"""

from typing import Optional, Dict, Any, List, Tuple
import numpy as np

from .storage import Storage, LocalObjectStorageAdapter
from .ivf_index import IVFIndex
from .spfresh_hotindex import SPFreshHotIndex
from .utils import l2_distance


class Namespace:
    """isolated search index: hot + cold indices"""

    def __init__(
        self,
        name: str,
        dimension: int,
        storage: Storage,
        nlist: int = 1024,
        max_hot_vectors: int = 10000,
        seed: Optional[int] = None,
    ):
        self.name = name
        self.dimension = dimension
        self.storage = storage
        self.seed = seed

        self.ivf_index: Optional[IVFIndex] = None
        self.hot_index = SPFreshHotIndex(dimension=dimension, max_hot_vectors=max_hot_vectors, seed=seed)
        self.nlist = nlist
        self._trained = False

    def add_vectors(
        self,
        vector_ids: List[int],
        vectors: np.ndarray,
        metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """add vectors to hot index"""
        if len(vector_ids) != vectors.shape[0]:
            raise ValueError(
                f"vector_ids length {len(vector_ids)} != vectors.shape[0] {vectors.shape[0]}"
            )
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dimension {vectors.shape[1]} != namespace dimension {self.dimension}"
            )
        if metadata is not None and len(metadata) != len(vector_ids):
            raise ValueError(
                f"metadata length {len(metadata)} != vector_ids length {len(vector_ids)}"
            )

        for i, vector_id in enumerate(vector_ids):
            vec_meta = metadata[i] if metadata else {}
            if not self.hot_index.add_vector(vector_id, vectors[i], vec_meta):
                raise RuntimeError(
                    f"Hot index full ({self.hot_index.max_hot_vectors} vectors). "
                    "Call flush_hot_index() before adding more vectors."
                )

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        nprobe: int = 16,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[int, float, Dict[str, Any]]]:
        """search both hot and cold, merge results (hot wins on dupes)"""
        if query.shape != (self.dimension,):
            raise ValueError(
                f"Query shape {query.shape} != namespace dimension {self.dimension}"
            )
        if k <= 0:
            raise ValueError(f"k must be > 0, got {k}")

        hot_results = self.hot_index.search(
            query, k=min(k * 2, self.hot_index.max_hot_vectors), metadata_filter=metadata_filter
        )

        cold_results = []
        if self.ivf_index is not None and self._trained:
            cold_results = self.ivf_index.search(
                query, k=k * 2, nprobe=nprobe, metadata_filter=metadata_filter
            )

        # merge: hot wins on duplicates
        all_results = {}
        for vid, dist, meta in hot_results:
            all_results[vid] = (vid, dist, meta)
        for vid, dist, meta in cold_results:
            if vid not in all_results or dist < all_results[vid][1]:
                all_results[vid] = (vid, dist, meta)

        sorted_results = sorted(all_results.values(), key=lambda x: x[1])
        return sorted_results[:k]

    def train(self, vectors: np.ndarray, n_iter: int = 20):
        """train ivf index"""
        self.ivf_index = IVFIndex(dimension=self.dimension, nlist=self.nlist, seed=self.seed)
        self.ivf_index.train(vectors, n_iter=n_iter)
        self._trained = True

    def flush_hot_index(self):
        """flush hot index (todo: merge into ivf)"""
        self.hot_index.flush_wal_to_storage(self.storage, f"{self.name}/wal.json")
        batch = self.hot_index.get_flush_batch()
        self.hot_index.clear()


class Server:
    """manages multiple namespaces"""

    def __init__(self, storage_adapter=None, cache_size_bytes: int = 1024 * 1024 * 1024):
        from .storage import LocalCache, LocalObjectStorageAdapter

        if storage_adapter is None:
            storage_adapter = LocalObjectStorageAdapter()
        self.storage_adapter = storage_adapter
        self.cache = LocalCache(max_size_bytes=cache_size_bytes)
        self.namespaces: Dict[str, Namespace] = {}

    def get_namespace(
        self,
        name: str,
        dimension: int,
        nlist: int = 1024,
        max_hot_vectors: int = 10000,
        seed: Optional[int] = None,
    ) -> Namespace:
        """get or create namespace"""
        if name not in self.namespaces:
            storage = Storage(self.storage_adapter, self.cache, namespace=name)
            self.namespaces[name] = Namespace(
                name=name,
                dimension=dimension,
                storage=storage,
                nlist=nlist,
                max_hot_vectors=max_hot_vectors,
                seed=seed,
            )
        return self.namespaces[name]
