# PufferX

A Python reference engine for vector search, BM25 text search and metadata filtering, with a journaled hot buffer and snapshots in an object-storage interface.

PufferX is an in-process, single-writer implementation. It demonstrates the hot/cold lifecycle, explicit IVF probing and reciprocal-rank fusion. Local storage is tested end to end. An optional S3 adapter is included, but live S3 behavior and production-scale performance have not been validated here.

## Install and verify

```bash
python -m pip install -e . pytest
python -m pytest -q
python examples/quickstart.py
python bench/run_bench.py --smoke --seed 42
```

Python 3.10 or newer is required.

## Durable vector + text example

```python
import numpy as np
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter

adapter = LocalObjectStorageAdapter("./demo-storage")
server = Server(adapter)
ns = server.get_namespace("demo", dimension=3, nlist=2, seed=42)

base = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], dtype="float32")
ns.train(base)  # Fits centroids only. It does not insert the training rows.
ns.add_vectors([100, 200, 300], base, [{"group": "a"}] * 3)
ns.add_documents([100, 200, 300], ["optical control", "vector search", "telescope calibration"])
print(ns.search(base[0], k=2, text_query="optical"))

ns.flush_hot_index()  # Explicit synchronous merge and snapshot publication.

fresh_server = Server(LocalObjectStorageAdapter("./demo-storage"))
restored = fresh_server.get_namespace("demo", dimension=3)
assert {i for i, _, _ in restored.search(base[0], k=10)} == {100, 200, 300}
```

Use a new directory for this example. Retraining a populated cold index is rejected. To reopen existing data, call `get_namespace()` without calling `train()` again. Stored configuration is restored; a conflicting dimension raises an error.

## Search and update contracts

- `IVFIndex.train()` and `Namespace.train()` fit centroids without adding training samples. Insert every desired external ID explicitly with `add_vectors()`.
- Vector IDs and document IDs are integers. An existing ID is an upsert. Repeated IDs within one batch are rejected before mutation.
- A hot update shadows the old cold version regardless of distance or metadata filtering. A flush replaces the cold version rather than creating duplicate IDs.
- Default distances are Euclidean L2. `use_cosine=True` exposes cosine distance `1 - similarity`; zero vectors have distance one.
- `nprobe` is capped by the actual trained list count. Adaptive probing starts at up to eight lists and can expand to the caller's cap. Setting `nprobe >= nlist` permits exact full-list ranking. Partial probing remains approximate.
- Filters are equality comparisons joined by AND. Vector and document metadata belong to their respective records.
- BM25 uses a simple Unicode alphanumeric tokenizer. Document updates remove previous terms. Hybrid queries merge vector and text rankings with reciprocal-rank fusion using constant 60. Fused scores are returned negated so smaller values sort first.
- Input batches are validated before publication. Returned metadata is copied. Capacity errors leave the batch unapplied.

## Durability and reopening

Successful namespace writes replace a JSON write-ahead journal before becoming visible in memory. The local adapter writes a temporary file, fsyncs and atomically replaces the object. Flushing writes immutable vector, ID, metadata, BM25, applied-journal and configuration chunks, then publishes the manifest last.

A new server restores the snapshot, checks chunk sizes and SHA-256 checksums, and replays journal entries newer than the snapshot sequence. Replaying an already-published segment is avoided through the sequence watermark. Failed snapshot publication leaves the prior manifest and hot writes recoverable. Missing ID chunks and corrupt data fail visibly instead of silently inventing IDs or discarding the journal.

Vectors added before training remain searchable in the hot buffer and recoverable from the journal. Flushing those vectors raises an error until training has fitted centroids. Training creates an initial snapshot and includes any previously accepted writes.

## CLI

The CLI generates deterministic synthetic data for a small demo. All commands use the same explicit storage directory:

```bash
pufferx --storage ./cli-data train --ns demo --dim 8 --nlist 4 --n 100
pufferx --storage ./cli-data add-vectors --ns demo --dim 8 --n 20 --start-id 1000
pufferx --storage ./cli-data add-docs --ns demo --dim 8 --n 20 --start-id 1000
pufferx --storage ./cli-data search --ns demo --dim 8 --k 5 --text "quick fox"
```

## Scope and limitations

All active vectors, graph-free IVF lists and BM25 postings are loaded into RAM. The bounded chunk cache is also in memory. It is not an NVMe cache, disk-resident query engine or compressed index. Flushes and `run_background_tasks()` are synchronous; no automatic worker is started.

Only one process should write a namespace at a time. There is no distributed lock, cross-process cache-coherence protocol, transaction isolation across independent writers or delete API. The JSON journal is rewritten per batch, so batching matters. Snapshots retain old objects; garbage collection is not implemented. Immutable chunks plus a final manifest require an object adapter with atomic whole-object replacement. Partial-write fault tests exercise local behavior, not network partitions or S3 durability guarantees.

The 0.2 training contract is a deliberate change from 0.1, which implicitly inserted training rows with generated IDs. Call `add_vectors()` explicitly when updating older callers. Earlier snapshots lacking namespace configuration and ID information are rejected; no automatic migration is provided.

Benchmarks report exact-oracle recall, measured timings and lifecycle checks on synthetic data. Restore time includes loading a fresh instance; warm query timing measures the in-memory index. Results do not imply storage streaming or production throughput.

