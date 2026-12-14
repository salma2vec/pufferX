"""Inverted-file vector index with fitted centroids and explicit upserts."""
import copy
import json
import numpy as np
from sklearn.cluster import KMeans

from .utils import seeded_rng, l2_distance, cosine_distance
from .io_formats import ChunkHeader, serialize_vectors, deserialize_vectors, compute_checksum
from .validation import vector_batch, query_vector, ids_and_metadata, positive_int


class IVFIndex:
    """Probe nearest centroids, then rank vectors in their inverted lists.

    train() fits centroids only. add_vectors() inserts or replaces external IDs.
    Distances are Euclidean L2 by default; cosine_distance is also supported.
    """

    def __init__(self, dimension, nlist=1024, distance_fn=l2_distance, seed=None):
        self.dimension = positive_int(dimension, "dimension")
        self.nlist = positive_int(nlist, "nlist")
        self.distance_fn = distance_fn
        self.seed = seed
        self.rng = seeded_rng(seed)
        self.centroids = None
        self.inverted_lists = {}
        self.vector_metadata = {}
        self._locations = {}

    def _distances(self, query, points):
        if self.distance_fn is l2_distance:
            return np.linalg.norm(points - query, axis=1)
        if self.distance_fn is cosine_distance:
            qnorm = np.linalg.norm(query)
            norms = np.linalg.norm(points, axis=1) * qnorm
            similarity = np.divide(points @ query, norms, out=np.zeros(len(points)), where=norms > 0)
            return 1 - np.clip(similarity, -1, 1)
        return np.array([self.distance_fn(query, point) for point in points])

    def _kmeans_plusplus_init(self, vectors, n_clusters):
        chosen = [int(self.rng.integers(len(vectors)))]
        closest = self._distances(vectors[chosen[0]], vectors) ** 2
        while len(chosen) < n_clusters:
            total = float(closest.sum())
            if total > 0:
                idx = int(self.rng.choice(len(vectors), p=closest / total))
            else:
                remaining = np.setdiff1d(np.arange(len(vectors)), chosen)
                idx = int(self.rng.choice(remaining))
            chosen.append(idx)
            closest = np.minimum(closest, self._distances(vectors[idx], vectors) ** 2)
        return vectors[chosen].copy()

    def train(self, vectors, n_iter=20, init="kmeans++"):
        values = vector_batch(vectors, self.dimension)
        positive_int(n_iter, "n_iter")
        if not len(values):
            raise ValueError("Cannot train on an empty vector set")
        if self._locations:
            raise ValueError("Cannot retrain a populated index")
        nlist = min(self.nlist, len(values))
        self.rng = seeded_rng(self.seed)
        if init == "kmeans++":
            initial = self._kmeans_plusplus_init(values, nlist)
        elif init == "random":
            initial = values[self.rng.choice(len(values), nlist, replace=False)]
        else:
            raise ValueError("init must be 'kmeans++' or 'random'")
        fitted = KMeans(n_clusters=nlist, init=initial, n_init=1,
                        max_iter=n_iter, random_state=self.seed).fit(values)
        self.centroids = fitted.cluster_centers_.astype(np.float32)
        self.nlist = nlist
        self.inverted_lists = {i: [] for i in range(nlist)}
        self.vector_metadata = {}
        self._locations = {}

    def add_vectors(self, vector_ids, vectors, metadata=None):
        if self.centroids is None:
            raise ValueError("Index not trained. Call train() first.")
        values = vector_batch(vectors, self.dimension)
        ids, metas = ids_and_metadata(vector_ids, len(values), metadata)
        assignments = [self._find_nearest_cluster(v) for v in values]
        # Remove replaced IDs before insertion, including when their cluster changes.
        replacing = set(ids)
        for cid in {self._locations[i] for i in ids if i in self._locations}:
            self.inverted_lists[cid] = [(i, v) for i, v in self.inverted_lists[cid] if i not in replacing]
        for vid, vector, meta, cid in zip(ids, values, metas, assignments):
            self.inverted_lists[cid].append((vid, vector.copy()))
            self._locations[vid] = cid
            self.vector_metadata[vid] = meta

    def delete(self, ids):
        ids = set(ids)
        present = ids & self._locations.keys()
        for cid in {self._locations[i] for i in present}:
            self.inverted_lists[cid] = [(i, v) for i, v in self.inverted_lists[cid] if i not in present]
        for i in present:
            del self._locations[i]
            self.vector_metadata.pop(i, None)
        return len(present)

    def _find_nearest_cluster(self, vector):
        if self.centroids is None:
            raise ValueError("Index not trained")
        vector = query_vector(vector, self.dimension)
        return int(np.argmin(self._distances(vector, self.centroids)))

    def search(self, query, k=10, nprobe=16, metadata_filter=None):
        return self.search_with_stats(query, k, nprobe, metadata_filter)[0]

    def search_with_stats(self, query, k=10, nprobe=16, metadata_filter=None, exclude_ids=None):
        if self.centroids is None:
            raise ValueError("Index not trained. Call train() first.")
        query = query_vector(query, self.dimension)
        k = positive_int(k, "k")
        nprobe = min(positive_int(nprobe, "nprobe"), self.nlist)
        if metadata_filter is not None and not isinstance(metadata_filter, dict):
            raise ValueError("metadata_filter must be a dictionary")
        excluded = set() if exclude_ids is None else set(exclude_ids)
        cids = np.argsort(self._distances(query, self.centroids), kind="stable")[:nprobe]
        candidates, scanned = [], 0
        for cid in cids:
            rows = self.inverted_lists[int(cid)]
            scanned += len(rows)
            eligible = [(vid, vec) for vid, vec in rows
                        if vid not in excluded and self._matches_filter(self.vector_metadata.get(vid, {}), metadata_filter)]
            if eligible:
                distances = self._distances(query, np.stack([v for _, v in eligible]))
                for (vid, _), distance in zip(eligible, distances):
                    candidates.append((vid, float(distance), copy.deepcopy(self.vector_metadata.get(vid, {}))))
        candidates.sort(key=lambda item: (item[1], item[0]))
        return candidates[:k], scanned

    @staticmethod
    def _matches_filter(metadata, filter_dict):
        return all(key in metadata and metadata[key] == value for key, value in (filter_dict or {}).items())

    def save_to_storage(self, storage, chunk_prefix):
        if self.centroids is None:
            raise ValueError("Cannot save an untrained index")
        metrics = {l2_distance: "l2", cosine_distance: "cosine"}
        if self.distance_fn not in metrics:
            raise ValueError("Persistence supports L2 and cosine distances only")
        chunks = []
        def write(key, kind, metadata, payload):
            data = ChunkHeader(kind, metadata).to_bytes() + payload
            checksum = storage.put_chunk(key, data, kind)
            chunks.append({"key": key, "checksum": checksum, "type": kind, "size": len(data)})
        write(f"{chunk_prefix}/centroids", "centroids",
              {"nlist": self.nlist, "dimension": self.dimension, "metric": metrics[self.distance_fn], "version": 2},
              serialize_vectors(self.centroids))
        for cid, rows in self.inverted_lists.items():
            if not rows:
                continue
            ids, values = zip(*rows)
            write(f"{chunk_prefix}/list_{cid}", "ivf_list", {"cluster_id": cid, "count": len(rows)},
                  serialize_vectors(np.stack(values)))
            write(f"{chunk_prefix}/list_{cid}_ids", "ivf_ids", {"cluster_id": cid, "count": len(rows)},
                  json.dumps({"cluster_id": cid, "ids": list(ids)}).encode())
        write(f"{chunk_prefix}/metadata", "ivf_metadata", {},
              json.dumps(self.vector_metadata, allow_nan=False).encode())
        return {"chunks": chunks}

    def load_from_storage(self, storage, chunk_prefix, chunk_metadata):
        chunks = chunk_metadata["chunks"]
        raw_by_key = {}
        for info in chunks:
            raw = storage.get_chunk(info["key"])
            if len(raw) != info["size"] or compute_checksum(raw) != info["checksum"]:
                raise ValueError(f"Corrupt IVF chunk: {info['key']}")
            raw_by_key[info["key"]] = raw
        key = f"{chunk_prefix}/centroids"
        header, offset = ChunkHeader.from_bytes(raw_by_key[key])
        if header.chunk_type != "centroids":
            raise ValueError("Missing centroid header")
        centroids = deserialize_vectors(raw_by_key[key][offset:]).copy()
        if centroids.shape[1] != self.dimension or not np.all(np.isfinite(centroids)):
            raise ValueError("Invalid centroid dimension or values")
        metric = header.metadata.get("metric", "l2")
        if metric not in ("l2", "cosine"):
            raise ValueError("Unsupported saved distance metric")
        lists = {i: [] for i in range(len(centroids))}
        ids_by_cluster, metadata = {}, {}
        for info in chunks:
            raw = raw_by_key[info["key"]]
            h, off = ChunkHeader.from_bytes(raw)
            if h.chunk_type == "ivf_ids":
                payload = json.loads(raw[off:])
                ids_by_cluster[payload["cluster_id"]] = payload["ids"]
            elif h.chunk_type == "ivf_metadata":
                metadata = {int(i): m for i, m in json.loads(raw[off:]).items()}
        locations = {}
        for info in chunks:
            if info["type"] != "ivf_list":
                continue
            raw = raw_by_key[info["key"]]
            h, off = ChunkHeader.from_bytes(raw)
            cid = h.metadata["cluster_id"]
            if cid not in lists:
                raise ValueError("Invalid cluster ID")
            values = vector_batch(deserialize_vectors(raw[off:]), self.dimension)
            if cid not in ids_by_cluster:
                raise ValueError("Missing external-ID chunk; refusing to invent IDs")
            ids, _ = ids_and_metadata(ids_by_cluster[cid], len(values))
            for vid, vector in zip(ids, values):
                if vid in locations:
                    raise ValueError("Duplicate saved vector ID")
                lists[cid].append((vid, vector))
                locations[vid] = cid
        if set(metadata) - set(locations):
            raise ValueError("Metadata references an absent vector")
        self.centroids, self.nlist = centroids, len(centroids)
        self.distance_fn = l2_distance if metric == "l2" else cosine_distance
        self.inverted_lists, self._locations = lists, locations
        self.vector_metadata = {i: copy.deepcopy(metadata.get(i, {})) for i in locations}
