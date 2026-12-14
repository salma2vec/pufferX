"""Single-writer namespaces with journaled hot writes and immutable snapshots."""
import copy
import json
import uuid
import threading
from contextlib import nullcontext
import numpy as np

from . import journal
from .locking import storage_lock, generation, writing, reading
from .storage import Storage, LocalObjectStorageAdapter, LocalCache
from .ivf_index import IVFIndex
from .spfresh_hotindex import SPFreshHotIndex
from .bm25_index import BM25Index, SimpleTokenizer
from .utils import l2_distance, cosine_distance
from .io_formats import Manifest, compute_checksum
from .validation import vector_batch, query_vector, ids_and_metadata, positive_int


class Namespace:
    """An in-process vector + text namespace. Flushes are explicit and synchronous.

    Successful add calls persist a WAL object before publishing in memory.
    flush_hot_index() writes immutable chunks and publishes their manifest last.
    A new Server over the same adapter restores the snapshot and replays the WAL.
    One writer per namespace is required. There is no distributed locking.
    """

    def __init__(self, name, dimension, storage, nlist=1024, max_hot_vectors=10000,
                 seed=None, use_cosine=False, bm25_k1=1.2, bm25_b=0.75, bm25_stopwords=None,
                 _snapshot=None, _read_only=False, _locked=False):
        self._provided_manifest = _snapshot
        self._read_only = _read_only
        self._snapshot_manifest_key = None
        self.name = name
        self.storage = storage
        self.dimension = positive_int(dimension, "dimension")
        self.nlist = positive_int(nlist, "nlist")
        self.seed = seed
        self.use_cosine = bool(use_cosine)
        self.hot_index = SPFreshHotIndex(self.dimension, max_hot_vectors, seed=seed)
        self.bm25_index = BM25Index(bm25_k1, bm25_b, SimpleTokenizer(bm25_stopwords))
        self.ivf_index = None
        self._trained = False
        self._last_seq = 0
        self._snapshot_seq = 0
        self._journal = []
        self._wal_head = None
        self._snapshot_anchor = None
        self._idempotency = {}
        self._set_distance()
        self._operation_lock = threading.RLock()
        self._write_depth = 0
        with (nullcontext() if _locked else storage_lock(self.storage)):
            self._restore()
            self._storage_token = generation(self.storage)

    def _set_distance(self):
        self.hot_index.distance_fn = cosine_distance if self.use_cosine else l2_distance

    def _config(self):
        return {"dimension": self.dimension, "nlist": self.nlist, "seed": self.seed,
                "max_hot_vectors": self.hot_index.max_hot_vectors, "use_cosine": self.use_cosine,
                "bm25_k1": self.bm25_index.k1, "bm25_b": self.bm25_index.b,
                "bm25_stopwords": sorted(self.bm25_index.tokenizer.stopwords)}

    def _apply_config(self, config):
        if config["dimension"] != self.dimension:
            raise ValueError("Stored namespace dimension differs from requested dimension")
        self.nlist = positive_int(config["nlist"], "stored nlist")
        self.seed = config["seed"]
        self.use_cosine = bool(config["use_cosine"])
        self.hot_index = SPFreshHotIndex(self.dimension, config["max_hot_vectors"], seed=self.seed)
        self.bm25_index = BM25Index(config["bm25_k1"], config["bm25_b"],
                                    SimpleTokenizer(set(config["bm25_stopwords"])))
        self._set_distance()

    def _restore(self):
        manifest = self._provided_manifest if self._provided_manifest is not None else self.storage.get_manifest()
        if manifest is not None:
            if manifest.namespace != self.name:
                raise ValueError("Manifest namespace mismatch")
            states = manifest.find_chunks_by_type("namespace_state")
            if len(states) != 1:
                raise ValueError("Snapshot lacks namespace state; legacy snapshots require explicit migration")
            for info in manifest.chunks:
                raw = self.storage.get_chunk(info["key"])
                if len(raw) != info["size"] or compute_checksum(raw) != info["checksum"]:
                    raise ValueError(f"Corrupt snapshot chunk: {info['key']}")
            state = json.loads(self.storage.get_chunk(states[0]["key"]))
            if state.get("version") not in (1, 2):
                raise ValueError("Unsupported namespace state version")
            self._apply_config(state["config"])
            if type(state["last_seq"]) is not int or state["last_seq"] < 0:
                raise ValueError("invalid snapshot sequence")
            self._last_seq = self._snapshot_seq = state["last_seq"]
            self._snapshot_anchor = state.get("wal_anchor")
            self._idempotency = state.get("idempotency", {})
            self._snapshot_manifest_key = state.get("snapshot_key")
            self._trained = bool(state["trained"])
            if self._trained:
                self.ivf_index = IVFIndex(self.dimension, self.nlist, seed=self.seed)
                ivf_chunks = [c for c in manifest.chunks if c["type"] in
                              ("centroids", "ivf_list", "ivf_ids", "ivf_metadata")]
                self.ivf_index.load_from_storage(self.storage, state["ivf_prefix"], {"chunks": ivf_chunks})
            self.bm25_index.load_from_storage(self.storage, state["bm25_prefix"],
                                              {"chunks": manifest.find_chunks_by_type("bm25_postings")})
        if self._read_only:
            return
        head = journal.read_head(self.storage)
        if head is not None:
            if manifest is None:
                self._apply_config(head["config"])
            entries, _ = journal.replay(self.storage, head, self._snapshot_seq, self._snapshot_anchor)
            for entry in entries:
                self._apply_entry(entry)
                self._last_seq = entry["seq"]
                self._journal.append(entry)
            self._wal_head = head["pointer"]
            return
        if self._snapshot_anchor is not None:
            raise ValueError("snapshot references a missing journal head")
        try:
            raw = self.storage.get_chunk("wal.json")
        except KeyError:
            return
        wal = json.loads(raw)
        if not isinstance(wal, dict) or wal.get("version") != 1 or not isinstance(wal.get("entries"), list):
            raise ValueError("Invalid namespace WAL")
        if manifest is None:
            self._apply_config(wal["config"])
        previous = 0
        for entry in wal["entries"]:
            seq = entry.get("seq")
            if not isinstance(seq, int) or isinstance(seq, bool) or seq <= previous:
                raise ValueError("WAL sequence is invalid")
            previous = seq
            if seq <= self._snapshot_seq:
                continue
            if seq != self._last_seq + 1:
                raise ValueError("WAL has a sequence gap")
            self._apply_entry(entry)
            self._last_seq = seq
            self._journal.append(entry)

    @writing
    def _record(self, kind, payload):
        entry = {"seq": self._last_seq + 1, "kind": kind, **payload}
        # Validate and apply to staged indexes before publishing any bytes.
        staged = copy.copy(self)
        staged.hot_index = copy.deepcopy(self.hot_index)
        staged.ivf_index = copy.deepcopy(self.ivf_index)
        staged.bm25_index = copy.deepcopy(self.bm25_index)
        staged._idempotency = copy.deepcopy(self._idempotency)
        staged._apply_entry(entry)
        # Legacy unflushed entries migrate into an immutable chain before the
        # single pointer publication. A failed migration leaves v1 authoritative.
        entries = self._journal + [entry] if self._wal_head is None else [entry]
        head = journal.publish(self.storage, entries, self._wal_head, self._config())
        self._wal_head = head
        self._journal.append(entry)
        self._last_seq = entry["seq"]
        self.hot_index, self.ivf_index, self.bm25_index = staged.hot_index, staged.ivf_index, staged.bm25_index
        self._idempotency = staged._idempotency
        return self._last_seq

    def _apply_entry(self, entry):
        if entry["kind"] == "transaction":
            for operation in entry["operations"]:
                if operation.get("kind") not in {"vectors", "documents", "delete"}:
                    raise ValueError("invalid nested transaction operation")
                self._apply_entry(operation)
            if entry.get("idempotency_key") is not None:
                key = entry["idempotency_key"]
                if key in self._idempotency:
                    raise ValueError("duplicate committed idempotency key")
                self._idempotency[key] = {"digest": entry["digest"], "seq": entry["seq"]}
        elif entry["kind"] == "vectors":
            values = vector_batch(entry["vectors"], self.dimension)
            ids, metas = ids_and_metadata(entry["ids"], len(values), entry["metadata"])
            if len(set(self.hot_index.vector_index) | set(ids)) > self.hot_index.max_hot_vectors:
                raise ValueError("WAL exceeds configured hot-index capacity")
            for vid, value, meta in zip(ids, values, metas):
                if not self.hot_index.add_vector(vid, value, meta):
                    raise RuntimeError("Hot-index capacity invariant violated")
        elif entry["kind"] == "documents":
            self.bm25_index.add_documents(entry["ids"], entry["texts"], entry["metadata"])
        elif entry["kind"] == "delete":
            self.hot_index.delete(entry["vector_ids"])
            if self.ivf_index is not None:
                self.ivf_index.delete(entry["vector_ids"])
            self.bm25_index.delete(entry["document_ids"])
        else:
            raise ValueError("Unknown WAL operation")

    def _normalize(self, values):
        if self.use_cosine:
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            values = np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)
        return values

    def add_vectors(self, vector_ids, vectors, metadata=None):
        values = self._normalize(vector_batch(vectors, self.dimension))
        ids, metas = ids_and_metadata(vector_ids, len(values), metadata)
        if len(set(self.hot_index.vector_index) | set(ids)) > self.hot_index.max_hot_vectors:
            raise RuntimeError("Hot index full. Flush before adding this batch.")
        if ids:
            self._record("vectors", {"ids": ids, "vectors": values.tolist(), "metadata": metas})

    def add_documents(self, doc_ids, texts, metadata=None):
        texts = list(texts)
        ids, metas = ids_and_metadata(doc_ids, len(texts), metadata)
        if any(not isinstance(text, str) for text in texts):
            raise ValueError("texts must be strings")
        if ids:
            self._record("documents", {"ids": ids, "texts": texts, "metadata": metas})

    @writing
    def transaction(self, *, vectors=None, documents=None, delete_vectors=(), delete_documents=(), idempotency_key=None):
        """Atomically delete then upsert vector/text batches under one WAL sequence.

        Reusing an idempotency key with identical normalized intent returns the
        prior sequence. A changed intent is rejected, including after reopening.
        """
        if idempotency_key is not None and (not isinstance(idempotency_key, str) or not 1 <= len(idempotency_key) <= 256):
            raise ValueError("idempotency_key must be a nonempty string of at most 256 characters")
        operations = []
        delete_vectors, delete_documents = list(delete_vectors), list(delete_documents)
        vids, _ = ids_and_metadata(delete_vectors, len(delete_vectors))
        dids, _ = ids_and_metadata(delete_documents, len(delete_documents))
        if vids or dids:
            operations.append({"kind": "delete", "vector_ids": vids, "document_ids": dids})
        if vectors is not None:
            if not isinstance(vectors, dict) or not set(vectors) <= {"ids", "vectors", "metadata"}:
                raise ValueError("invalid vector transaction fields")
            values = self._normalize(vector_batch(vectors["vectors"], self.dimension))
            ids, metas = ids_and_metadata(vectors["ids"], len(values), vectors.get("metadata"))
            operations.append({"kind": "vectors", "ids": ids, "vectors": values.tolist(), "metadata": metas})
        if documents is not None:
            if not isinstance(documents, dict) or not set(documents) <= {"ids", "texts", "metadata"}:
                raise ValueError("invalid document transaction fields")
            texts = list(documents["texts"])
            ids, metas = ids_and_metadata(documents["ids"], len(texts), documents.get("metadata"))
            if any(not isinstance(text, str) for text in texts):
                raise ValueError("texts must be strings")
            operations.append({"kind": "documents", "ids": ids, "texts": texts, "metadata": metas})
        if not operations:
            raise ValueError("transaction requires at least one operation")
        digest = compute_checksum(journal.encode(operations))
        if idempotency_key in self._idempotency:
            existing = self._idempotency[idempotency_key]
            if existing["digest"] != digest:
                raise ValueError("idempotency key already belongs to a different intent")
            return {"seq": existing["seq"], "replayed": True}
        seq = self._record("transaction", {"operations": operations, "idempotency_key": idempotency_key, "digest": digest})
        return {"seq": seq, "replayed": False}

    def delete(self, vector_ids=(), document_ids=()):
        vector_ids, document_ids = list(vector_ids), list(document_ids)
        vector_ids, _ = ids_and_metadata(vector_ids, len(vector_ids))
        document_ids, _ = ids_and_metadata(document_ids, len(document_ids))
        if vector_ids or document_ids:
            self._record("delete", {"vector_ids": vector_ids, "document_ids": document_ids})

    @writing
    def train(self, vectors, n_iter=20):
        """Fit centroids only, then snapshot existing writes. Training rows are not inserted."""
        values = self._normalize(vector_batch(vectors, self.dimension))
        if self.ivf_index is not None and self.ivf_index._locations:
            raise ValueError("Cannot retrain a populated cold index")
        fitted = IVFIndex(self.dimension, self.nlist,
                          cosine_distance if self.use_cosine else l2_distance, self.seed)
        fitted.train(values, n_iter=n_iter)
        previous = self.ivf_index, self._trained, self.nlist
        self.ivf_index, self._trained, self.nlist = fitted, True, fitted.nlist
        try:
            self.flush_hot_index()
        except Exception:
            self.ivf_index, self._trained, self.nlist = previous
            raise

    def search_report(self, query, k=10, **options):
        from .retrieval import search_report
        with self._operation_lock:
            return search_report(self, query, k, **options)

    @reading
    def search(self, query, k=10, nprobe=16, metadata_filter=None, text_query=None):
        query = query_vector(query, self.dimension)
        k = positive_int(k, "k")
        nprobe = positive_int(nprobe, "nprobe")
        if metadata_filter is not None and not isinstance(metadata_filter, dict):
            raise ValueError("metadata_filter must be a dictionary")
        if self.use_cosine:
            norm = np.linalg.norm(query)
            query = query / norm if norm else query
        hot = self.hot_index.search(query, k=k * 2, metadata_filter=metadata_filter)
        cold = []
        if self._trained:
            # Clamp against the actual trained list count. Full probing remains available.
            cap = min(nprobe, self.ivf_index.nlist)
            probe = min(cap, 8)
            while True:
                cold, scanned = self.ivf_index.search_with_stats(
                    query, k=k * 2, nprobe=probe, metadata_filter=metadata_filter,
                    exclude_ids=self.hot_index.vector_index)
                if scanned >= max(2000, k * 50) or probe >= cap:
                    break
                probe = min(cap, probe * 2)
        # Exclude every overwritten cold ID, even when its hot metadata fails the filter.
        rows = sorted(hot + cold, key=lambda row: (row[1], row[0]))
        if not text_query:
            return rows[:k]
        text_rows = self.bm25_index.search(text_query, k=k * 4, metadata_filter=metadata_filter)
        scores, metas = {}, {}
        for ranking in (rows, text_rows):
            for rank, (vid, _, meta) in enumerate(ranking, 1):
                scores[vid] = scores.get(vid, 0.0) + 1.0 / (60 + rank)
                metas.setdefault(vid, meta)
        return [(vid, -score, copy.deepcopy(metas[vid]))
                for vid, score in sorted(scores.items(), key=lambda row: (-row[1], row[0]))[:k]]

    @writing
    def flush_hot_index(self):
        """Publish a durable cold snapshot. Failed writes leave the hot state and WAL intact."""
        batch = self.hot_index.get_flush_batch()
        if batch and not self._trained:
            raise ValueError("Train the IVF index before flushing hot vectors")
        candidate = copy.deepcopy(self.ivf_index)
        if batch:
            ids, vectors, metadata = zip(*batch)
            candidate.add_vectors(list(ids), np.stack(vectors), list(metadata))
        prefix = f"snapshots/{uuid.uuid4().hex}"
        chunks = []
        if candidate is not None:
            chunks.extend(candidate.save_to_storage(self.storage, f"{prefix}/ivf")["chunks"])
        chunks.extend(self.bm25_index.save_to_storage(self.storage, f"{prefix}/bm25")["chunks"])
        # Keep the applied journal segment with its snapshot for inspection.
        # It is immutable; replay uses the live WAL and the snapshot watermark.
        applied = json.dumps({"version": 1, "through_seq": self._last_seq,
                              "entries": self._journal}, allow_nan=False).encode()
        wal_key = f"{prefix}/applied_wal.json"
        wal_checksum = self.storage.put_chunk(wal_key, applied, "wal")
        chunks.append({"key": wal_key, "checksum": wal_checksum, "size": len(applied), "type": "wal"})
        state = {"version": 2, "config": self._config(), "last_seq": self._last_seq,
                 "wal_anchor": self._wal_head, "idempotency": self._idempotency,
                 "snapshot_key": f"{prefix}/manifest.json",
                 "trained": self._trained, "ivf_prefix": f"{prefix}/ivf", "bm25_prefix": f"{prefix}/bm25"}
        raw = json.dumps(state, allow_nan=False, sort_keys=True).encode()
        key = f"{prefix}/state.json"
        checksum = self.storage.put_chunk(key, raw, "namespace_state")
        chunks.append({"key": key, "checksum": checksum, "size": len(raw), "type": "namespace_state"})
        # The previous manifest remains usable until this final atomic publication.
        manifest = Manifest(self.name, chunks)
        manifest_key = f"{prefix}/manifest.json"
        self.storage.put_chunk(manifest_key, manifest.to_json().encode(), "snapshot_manifest")
        self.storage.put_manifest(manifest)
        self._snapshot_manifest_key = manifest_key
        self.ivf_index = candidate
        self.hot_index.clear()
        self._snapshot_seq = self._last_seq
        self._snapshot_anchor = self._wal_head
        self._journal = []
        # Old WAL entries are harmless: restore skips sequences included in the snapshot.
        # The next write replaces them. Old snapshot objects await explicit future GC.

    def partition_health(self):
        from .partitioning import partition_health
        with self._operation_lock:
            return partition_health(self)

    @writing
    def rebuild(self, **options):
        from .partitioning import rebuild
        return rebuild(self, **options)

    @writing
    def garbage_plan(self):
        from .maintenance import plan_gc
        return plan_gc(self)

    @writing
    def collect_garbage(self, plan):
        from .maintenance import apply_gc
        return apply_gc(self, plan)

    @writing
    def compact(self):
        """Merge current hot changes into a new immutable snapshot; no implicit GC."""
        self.flush_hot_index()
        return {"snapshot": self._snapshot_manifest_key, "through_seq": self._snapshot_seq,
                "garbage": self.garbage_plan()}

    def list_snapshots(self):
        from .snapshots import read_pins
        return copy.deepcopy(read_pins(self.storage))

    @writing
    def checkpoint(self, label):
        from .snapshots import check_label, read_pins
        check_label(label)
        pins = read_pins(self.storage)
        if label in pins:
            raise ValueError("checkpoint label already exists; choose a new label")
        self.flush_hot_index()
        raw = self.storage.get_chunk(self._snapshot_manifest_key)
        pins[label] = {"manifest_key": self._snapshot_manifest_key,
                       "sha256": compute_checksum(raw), "seq": self._snapshot_seq}
        self.storage.put_chunk("pins.json", journal.encode({"version": 1, "pins": pins}), "snapshot_pins")
        return copy.deepcopy(pins[label])

    @writing
    def drop_checkpoint(self, label):
        from .snapshots import check_label, read_pins
        check_label(label)
        pins = read_pins(self.storage)
        if label not in pins:
            raise KeyError(label)
        del pins[label]
        self.storage.put_chunk("pins.json", journal.encode({"version": 1, "pins": pins}), "snapshot_pins")

    def open_snapshot(self, label):
        from .snapshots import read_pins, check_label
        check_label(label)
        with storage_lock(self.storage):
            pin = read_pins(self.storage)[label]
            raw = self.storage.get_chunk(pin["manifest_key"])
            if compute_checksum(raw) != pin["sha256"]:
                raise ValueError("pinned snapshot manifest checksum mismatch")
            manifest = Manifest.from_json(raw.decode())
            storage = Storage(self.storage.object_adapter, LocalCache(), self.name)
            return Namespace(self.name, self.dimension, storage, _snapshot=manifest, _read_only=True, _locked=True)


class Server:
    """Owns one active writer per namespace within this process."""
    def __init__(self, storage_adapter=None, cache_size_bytes=1024 * 1024 * 1024):
        self.storage_adapter = storage_adapter or LocalObjectStorageAdapter()
        self.cache = LocalCache(cache_size_bytes)
        self.namespaces = {}

    def get_namespace(self, name, dimension, nlist=1024, max_hot_vectors=10000, seed=None,
                      use_cosine=False, bm25_k1=1.2, bm25_b=0.75, bm25_stopwords=None):
        if name not in self.namespaces:
            self.namespaces[name] = Namespace(
                name, dimension, Storage(self.storage_adapter, self.cache, name), nlist,
                max_hot_vectors, seed, use_cosine, bm25_k1, bm25_b, bm25_stopwords)
        elif self.namespaces[name].dimension != dimension:
            raise ValueError("Namespace already exists with a different dimension")
        return self.namespaces[name]

    def run_background_tasks(self):
        """Compatibility name for an explicit synchronous flush pass; no worker is started."""
        for namespace in self.namespaces.values():
            if namespace._journal and (namespace._trained or not namespace.hot_index.vector_index):
                namespace.flush_hot_index()
