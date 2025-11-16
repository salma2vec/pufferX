"""server/namespace orchestration"""

from typing import Optional, Dict, Any, List, Tuple
import numpy as np

from .storage import Storage, LocalObjectStorageAdapter
from .ivf_index import IVFIndex
from .spfresh_hotindex import SPFreshHotIndex
from .bm25_index import BM25Index, SimpleTokenizer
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
        use_cosine: bool = False,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        bm25_stopwords: Optional[set] = None,
    ):
        self.name = name
        self.dimension = dimension
        self.storage = storage
        self.seed = seed
        self.use_cosine = use_cosine

        self.ivf_index: Optional[IVFIndex] = None
        self.hot_index = SPFreshHotIndex(dimension=dimension, max_hot_vectors=max_hot_vectors, seed=seed)
        tokenizer = SimpleTokenizer(stopwords=bm25_stopwords) if bm25_stopwords is not None else None
        self.bm25_index: Optional[BM25Index] = BM25Index(k1=bm25_k1, b=bm25_b, tokenizer=tokenizer)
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
            vec = vectors[i]
            if self.use_cosine:
                norm = np.linalg.norm(vec)
                vec = vec / norm if norm > 0 else vec
            if not self.hot_index.add_vector(vector_id, vec, vec_meta):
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
        text_query: Optional[str] = None,
    ) -> List[Tuple[int, float, Dict[str, Any]]]:
        """search vector (hot+cold) and optionally text; merge results (hot wins on dupes)"""
        if query.shape != (self.dimension,):
            raise ValueError(
                f"Query shape {query.shape} != namespace dimension {self.dimension}"
            )
        if self.use_cosine:
            qn = np.linalg.norm(query)
            query = query / qn if qn > 0 else query
        if k <= 0:
            raise ValueError(f"k must be > 0, got {k}")
        if k > 1000:
            k = 1000

        hot_results = self.hot_index.search(
            query, k=min(k * 2, self.hot_index.max_hot_vectors), metadata_filter=metadata_filter
        )

        cold_results = []
        if self.ivf_index is not None and self._trained:
            # adaptive nprobe escalation to reach candidate target
            target_candidates = max(2000, k * 50)
            nprobe_cap = min(max(1, nprobe), 32)
            probe = min(nprobe_cap, 8)
            while True:
                results, scanned = self.ivf_index.search_with_stats(
                    query, k=k * 2, nprobe=probe, metadata_filter=metadata_filter
                )
                cold_results = results
                if scanned >= target_candidates or probe >= nprobe_cap:
                    break
                probe = min(nprobe_cap, probe * 2)

        # merge vector results: hot wins on duplicates
        all_results = {}
        for vid, dist, meta in hot_results:
            all_results[vid] = (vid, dist, meta)
        for vid, dist, meta in cold_results:
            if vid not in all_results or dist < all_results[vid][1]:
                all_results[vid] = (vid, dist, meta)

        vector_sorted = sorted(all_results.values(), key=lambda x: x[1])

        # optional text search with simple fusion (Reciprocal Rank Fusion)
        if text_query and self.bm25_index is not None:
            text_results = self.bm25_index.search(text_query, k=k * 4, metadata_filter=metadata_filter)
            # build rank maps
            rvec: Dict[int, int] = {vid: idx for idx, (vid, _, _) in enumerate(vector_sorted, start=1)}
            rtxt: Dict[int, int] = {vid: idx for idx, (vid, _, _) in enumerate(text_results, start=1)}
            # RRF score: sum 1/(k + rank)
            k_rrf = 60
            scores: Dict[int, float] = {}
            metas: Dict[int, Dict[str, Any]] = {}
            for vid, _, meta in vector_sorted:
                scores[vid] = scores.get(vid, 0.0) + 1.0 / (k_rrf + rvec[vid])
                metas[vid] = meta
            for vid, _, meta in text_results:
                scores[vid] = scores.get(vid, 0.0) + 1.0 / (k_rrf + rtxt[vid])
                metas.setdefault(vid, meta)
            fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            out: List[Tuple[int, float, Dict[str, Any]]] = []
            for vid, s in fused[:k]:
                out.append((vid, float(-s), metas.get(vid, {})))
            return out
        else:
            return vector_sorted[:k]

    def train(self, vectors: np.ndarray, n_iter: int = 20):
        """train ivf index"""
        train_vectors = vectors
        if self.use_cosine:
            norms = np.linalg.norm(train_vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            train_vectors = train_vectors / norms
        self.ivf_index = IVFIndex(dimension=self.dimension, nlist=self.nlist, seed=self.seed)
        self.ivf_index.train(train_vectors, n_iter=n_iter)
        self._trained = True

    def add_documents(self, doc_ids: List[int], texts: List[str], metadata: Optional[List[Dict[str, Any]]] = None) -> None:
        """add text documents to BM25 index"""
        if self.bm25_index is None:
            self.bm25_index = BM25Index()
        self.bm25_index.add_documents(doc_ids, texts, metadata)

    def flush_hot_index(self):
        """flush hot index: append hot vectors into cold IVF and persist; WAL for durability"""
        wal_count, wal_size = self.hot_index.flush_wal_to_storage(self.storage, f"{self.name}/wal.json")
        batch = self.hot_index.get_flush_batch()
        if batch and self.ivf_index is not None and self._trained:
            vector_ids: List[int] = []
            vectors = []
            metadata_list: List[Dict[str, Any]] = []
            for vid, vec, meta in batch:
                vector_ids.append(int(vid))
                vectors.append(vec)
                metadata_list.append(meta or {})
            import numpy as np
            vectors_np = np.stack(vectors, axis=0) if vectors else None
            if vectors_np is not None and vectors_np.size > 0:
                self.ivf_index.add_vectors(vector_ids, vectors_np, metadata_list)
                # persist updated IVF and record in manifest
                ivf_meta = self.ivf_index.save_to_storage(self.storage, f"{self.name}/ivf")
                self._update_manifest_from_chunks(ivf_meta.get("chunks", []))
        self.hot_index.clear()
        # record WAL segment in manifest
        if wal_count > 0 and wal_size > 0:
            self._update_manifest_from_chunks([{
                "key": f"{self.name}/wal.json",
                "checksum": "",  # unknown here
                "size": wal_size,
                "type": "wal",
            }])

    def _update_manifest_from_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """extend manifest with provided chunk descriptors (best-effort)"""
        from .io_formats import Manifest
        manifest = self.storage.get_manifest()
        if manifest is None:
            manifest = Manifest(namespace=self.storage.namespace, chunks=[])
        for c in chunks:
            key = c.get("key")
            checksum = c.get("checksum", "")
            size = int(c.get("size", 1))
            ctype = c.get("type", "unknown")
            try:
                manifest.add_chunk(key=key, checksum=checksum or "unknown", size=size if size > 0 else 1, chunk_type=ctype)
            except Exception:
                continue
        self.storage.put_manifest(manifest)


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

    def run_background_tasks(self):
        """coarse background task runner: trigger flush based on simple heuristic.
        More sophisticated scheduling will be added later.
        """
        for ns in self.namespaces.values():
            stats = ns.hot_index.get_stats()
            # flush when utilization > 0.8
            if stats.get("utilization", 0.0) > 0.8 or stats.get("wal_entries", 0) > 0:
                ns.flush_hot_index()
