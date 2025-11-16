"""ivf index with kmeans++ clustering"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Callable
from sklearn.cluster import KMeans

from .utils import seeded_rng, l2_distance
from .io_formats import ChunkHeader, serialize_vectors, deserialize_vectors


class IVFIndex:
    """inverted file index: cluster vectors, probe top nprobe clusters"""

    def __init__(
        self,
        dimension: int,
        nlist: int = 1024,
        distance_fn: Callable[[np.ndarray, np.ndarray], float] = l2_distance,
        seed: Optional[int] = None,
    ):
        if dimension <= 0:
            raise ValueError(f"dimension must be > 0, got {dimension}")
        if nlist <= 0:
            raise ValueError(f"nlist must be > 0, got {nlist}")

        self.dimension = dimension
        self.nlist = nlist
        self.distance_fn = distance_fn
        self.seed = seed
        self.rng = seeded_rng(seed)

        self.centroids: Optional[np.ndarray] = None
        self.inverted_lists: Dict[int, List[Tuple[int, np.ndarray]]] = {}
        self.vector_metadata: Dict[int, Dict[str, Any]] = {}

    def _kmeans_plusplus_init(self, vectors: np.ndarray, n_clusters: int) -> np.ndarray:
        """kmeans++ init: pick centroids far from each other"""
        n_vectors, dim = vectors.shape
        if n_clusters > n_vectors:
            raise ValueError(f"n_clusters ({n_clusters}) > n_vectors ({n_vectors})")

        centroids = np.zeros((n_clusters, dim), dtype=vectors.dtype)

        # first centroid: random
        first_idx = self.rng.integers(0, n_vectors)
        centroids[0] = vectors[first_idx].copy()

        # subsequent: sample with prob ~ distance^2 (favors far points)
        for i in range(1, n_clusters):
            distances = np.full(n_vectors, np.inf)

            for j in range(n_vectors):
                for k in range(i):
                    dist = self.distance_fn(vectors[j], centroids[k])
                    distances[j] = min(distances[j], dist)

            probabilities = distances**2
            sum_probs = probabilities.sum()
            if sum_probs == 0:
                idx = self.rng.integers(0, n_vectors)
            else:
                probabilities /= sum_probs
                idx = self.rng.choice(n_vectors, p=probabilities)

            centroids[i] = vectors[idx].copy()

        return centroids

    def train(self, vectors: np.ndarray, n_iter: int = 20, init: str = "kmeans++") -> None:
        """cluster vectors, build inverted lists"""
        if vectors.size == 0:
            raise ValueError("Cannot train on empty vector set")
        if vectors.ndim != 2:
            raise ValueError(f"vectors must be 2D array, got {vectors.ndim}D")

        n_vectors, dim = vectors.shape
        if dim != self.dimension:
            raise ValueError(f"Vector dimension {dim} != expected {self.dimension}")
        if n_vectors < self.nlist:
            raise ValueError(
                f"Need at least {self.nlist} vectors for {self.nlist} clusters, got {n_vectors}"
            )

        if init == "kmeans++":
            initial_centroids = self._kmeans_plusplus_init(vectors, self.nlist)
        elif init == "random":
            indices = self.rng.choice(n_vectors, size=self.nlist, replace=False)
            initial_centroids = vectors[indices].copy()
        else:
            raise ValueError(f"Invalid init method: {init}, must be 'kmeans++' or 'random'")

        try:
            kmeans = KMeans(
                n_clusters=self.nlist,
                init=initial_centroids,
                n_init=1,
                max_iter=n_iter,
                random_state=self.seed,
            )
            kmeans.fit(vectors)
        except Exception as e:
            raise RuntimeError(f"KMeans clustering failed: {e}") from e

        self.centroids = kmeans.cluster_centers_.astype(vectors.dtype)

        self.inverted_lists = {i: [] for i in range(self.nlist)}
        labels = kmeans.labels_
        for vector_id, label in enumerate(labels):
            if label < 0 or label >= self.nlist:
                continue
            self.inverted_lists[label].append((vector_id, vectors[vector_id]))

    def add_vectors(self, vector_ids: List[int], vectors: np.ndarray, metadata: Optional[List[Dict[str, Any]]] = None):
        """add vectors to nearest cluster"""
        if self.centroids is None:
            raise ValueError("Index not trained. Call train() first.")

        n_vectors = len(vector_ids)
        if vectors.shape[0] != n_vectors:
            raise ValueError("Mismatch between vector_ids and vectors length")

        for i, vector_id in enumerate(vector_ids):
            vector = vectors[i]
            nearest_cluster = self._find_nearest_cluster(vector)
            self.inverted_lists[nearest_cluster].append((vector_id, vector))

            if metadata:
                self.vector_metadata[vector_id] = metadata[i]

    def _find_nearest_cluster(self, vector: np.ndarray) -> int:
        """linear scan to find nearest centroid"""
        if self.centroids is None:
            raise ValueError("Index not trained")
        if vector.shape != (self.dimension,):
            raise ValueError(
                f"Vector shape {vector.shape} != expected ({self.dimension},)"
            )

        distances = np.array([
            self.distance_fn(vector, centroid) for centroid in self.centroids
        ])
        return int(np.argmin(distances))

    def search(
        self,
        query: np.ndarray,
        k: int = 10,
        nprobe: int = 16,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[int, float, Dict[str, Any]]]:
        """search: probe top nprobe clusters, scan vectors"""
        results, _ = self.search_with_stats(query, k=k, nprobe=nprobe, metadata_filter=metadata_filter)
        return results

    def search_with_stats(
        self,
        query: np.ndarray,
        k: int = 10,
        nprobe: int = 16,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Tuple[int, float, Dict[str, Any]]], int]:
        """search with stats: returns (results, scanned_candidates)"""
        if self.centroids is None:
            raise ValueError("Index not trained. Call train() first.")
        if query.shape != (self.dimension,):
            raise ValueError(f"Query shape {query.shape} != expected ({self.dimension},)")
        if k <= 0:
            raise ValueError(f"k must be > 0, got {k}")
        if nprobe <= 0 or nprobe > self.nlist:
            raise ValueError(f"nprobe must be in [1, {self.nlist}], got {nprobe}")

        # find nearest clusters
        cluster_distances = [
            (i, self.distance_fn(query, centroid))
            for i, centroid in enumerate(self.centroids)
        ]
        cluster_distances.sort(key=lambda x: x[1])
        clusters_to_probe = [cid for cid, _ in cluster_distances[:nprobe]]
        
        if not clusters_to_probe:
            return [], 0

        # scan vectors in probed clusters
        candidates = []
        for cluster_id in clusters_to_probe:
            cluster_vectors = self.inverted_lists.get(cluster_id, [])
            for vector_id, vector in cluster_vectors:
                if metadata_filter:
                    vec_meta = self.vector_metadata.get(vector_id, {})
                    if not self._matches_filter(vec_meta, metadata_filter):
                        continue

                distance = self.distance_fn(query, vector)
                candidates.append((vector_id, distance, self.vector_metadata.get(vector_id, {})))

        candidates.sort(key=lambda x: x[1])
        scanned = len(candidates)
        return candidates[:k], scanned

    def _matches_filter(self, metadata: Dict[str, Any], filter_dict: Dict[str, Any]) -> bool:
        """equality matching only for now"""
        if not filter_dict:
            return True

        for key, value in filter_dict.items():
            if key not in metadata or metadata[key] != value:
                return False
        return True

    def save_to_storage(self, storage, chunk_prefix: str) -> Dict[str, Any]:
        """save centroids + inverted lists"""
        if self.centroids is None:
            raise ValueError("Cannot save untrained index")

        chunks = []

        centroids_data = serialize_vectors(self.centroids)
        header = ChunkHeader("centroids", {"nlist": self.nlist, "dimension": self.dimension})
        centroids_chunk = header.to_bytes() + centroids_data
        checksum = storage.put_chunk(f"{chunk_prefix}/centroids", centroids_chunk, "centroids")
        chunks.append({"key": f"{chunk_prefix}/centroids", "checksum": checksum, "type": "centroids", "size": len(centroids_chunk)})

        for cluster_id, vectors_list in self.inverted_lists.items():
            if not vectors_list:
                continue

            vector_ids, vectors = zip(*vectors_list)
            vector_array = np.array(vectors)

            list_data = serialize_vectors(vector_array)
            header = ChunkHeader("ivf_list", {"cluster_id": cluster_id, "count": len(vectors_list)})
            list_chunk = header.to_bytes() + list_data

            list_key = f"{chunk_prefix}/list_{cluster_id}"
            checksum = storage.put_chunk(list_key, list_chunk, "ivf_list")
            chunks.append({"key": list_key, "checksum": checksum, "type": "ivf_list", "size": len(list_chunk)})

            # store vector ids as a parallel chunk (persist-vector-ids)
            import json as _json
            ids_payload = _json.dumps({"cluster_id": int(cluster_id), "ids": [int(i) for i in vector_ids]}).encode("utf-8")
            ids_header = ChunkHeader("ivf_ids", {"cluster_id": cluster_id, "count": len(vector_ids)})
            ids_chunk = ids_header.to_bytes() + ids_payload
            ids_key = f"{chunk_prefix}/list_{cluster_id}_ids"
            checksum_ids = storage.put_chunk(ids_key, ids_chunk, "ivf_ids")
            chunks.append({"key": ids_key, "checksum": checksum_ids, "type": "ivf_ids", "size": len(ids_chunk)})

        return {"chunks": chunks}

    def load_from_storage(self, storage, chunk_prefix: str, chunk_metadata: Dict[str, Any]):
        """load index from storage"""
        centroids_data = storage.get_chunk(f"{chunk_prefix}/centroids")
        header, offset = ChunkHeader.from_bytes(centroids_data)
        centroids = deserialize_vectors(centroids_data[offset:])
        self.centroids = centroids
        self.nlist = centroids.shape[0]

        self.inverted_lists = {i: [] for i in range(self.nlist)}
        # prepare ids mapping from optional ids chunks
        ids_by_cluster: Dict[int, List[int]] = {}
        for chunk_info in chunk_metadata["chunks"]:
            if chunk_info["type"] == "ivf_ids":
                raw = storage.get_chunk(chunk_info["key"])
                ids_header, ids_offset = ChunkHeader.from_bytes(raw)
                import json as _json
                payload = _json.loads(raw[ids_offset:].decode("utf-8"))
                cid = int(payload.get("cluster_id"))
                ids_by_cluster[cid] = [int(x) for x in payload.get("ids", [])]

        for chunk_info in chunk_metadata["chunks"]:
            if chunk_info["type"] == "ivf_list":
                list_data = storage.get_chunk(chunk_info["key"])
                header, offset = ChunkHeader.from_bytes(list_data)
                cluster_id = header.metadata["cluster_id"]
                vectors = deserialize_vectors(list_data[offset:])

                # load vector ids if available, else fall back to hashed ids
                ids_for_cluster = ids_by_cluster.get(cluster_id)
                if ids_for_cluster and len(ids_for_cluster) == vectors.shape[0]:
                    for i, vector in enumerate(vectors):
                        self.inverted_lists[cluster_id].append((int(ids_for_cluster[i]), vector))
                else:
                    for i, vector in enumerate(vectors):
                        vector_id = hash((cluster_id, i))
                        self.inverted_lists[cluster_id].append((vector_id, vector))
