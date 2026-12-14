# Durable retrieval operations

## API

```python
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter

ns = Server(LocalObjectStorageAdapter('data')).get_namespace('demo', 2, nlist=2, seed=42)
ns.transaction(vectors={'ids': [7, 9], 'vectors': [[0., 0.], [3., 3.]]},
               documents={'ids': [7], 'texts': ['blue telescope']},
               idempotency_key='request-1')
ns.rebuild(nlist=2)
ns.checkpoint('before-delete')
ns.delete(vector_ids=[7], document_ids=[7])
report = ns.search_report([0., 0.], k=2, exact=True)
old = ns.open_snapshot('before-delete')
plan = ns.compact()['garbage']
# Inspect plan['candidates'] before explicitly collecting it.
ns.collect_garbage(plan)
```

`train` fits centroids only and rejects a populated cold index. `rebuild` fits a
new index from visible data (or an explicit training sample), then publishes its
snapshot. The logical contents and external IDs remain the same. Diagnostics
include prospective occupancy, empty lists and squared centroid residuals. They
are full-corpus calculations, not inexpensive online monitors.

Transactions delete first, then upsert. Their optional idempotency key is bound
to normalized intent. The same key + intent returns the earlier sequence; a
changed intent is rejected. Keys survive snapshots and have no automatic expiry.
A failed acknowledgement can mean the pointer was already published. Reopen and
retry with the same key. A stale namespace must reopen before any further write;
old in-memory readers are not automatically refreshed by another writer.

## JSON CLI

Create a transaction file with `vectors`, `documents`, `delete_vectors`,
`delete_documents` and optional `idempotency_key`. Vector payloads contain `ids`,
`vectors`, optional `metadata`; document payloads use `ids`, `texts`, optional
`metadata`. Query files use `query`, `k`, `nprobe`, `exact`, `max_distances`,
`metadata_filter`, `text_query`, `candidate_limit` and `rrf_constant` as needed.

```bash
pufferx-ops --storage data --ns demo --dim 2 transaction transaction.json
pufferx-ops --storage data --ns demo --dim 2 rebuild --nlist 2
pufferx-ops --storage data --ns demo --dim 2 checkpoint baseline
pufferx-ops --storage data --ns demo --dim 2 report query.json --snapshot baseline
pufferx-ops --storage data --ns demo --dim 2 gc-plan --output collection.json
pufferx-ops --storage data --ns demo --dim 2 gc-apply collection.json
```

JSON inputs reject duplicate keys/nonfinite values and are capped at 32 MiB.
Exit 2 signals an input, storage or stale-writer error. Successful bounded queries
exit 0 and expose `exact`, `approximate` or `budget_exhausted` in their report.
Distance budgets include hot/cold vectors and centroids. Metadata scans, file
reads, hash calculations and BM25 work do not count against that limit.
`vector_exact` certifies visible vector ranking; RRF combines the explicitly
truncated candidate pools and makes no global hybrid-ranking guarantee.

## Storage contract

A journal write creates an immutable checksum-linked object and publishes
`journal/head.json` last. A flush writes IVF/BM25/state chunks, an immutable
manifest and then `manifest.json`. Recovery starts from its watermark and checks
the journal chain. Existing version-1 journals migrate on the next write. Objects
from an unpublished attempt are ignored until an explicit garbage collection.

Local operations use advisory POSIX locks and fresh generation checks. The local
adapter writes + fsyncs files, atomically replaces them and fsyncs their parent
directory. Correct filesystem/OS behavior is assumed. The retained tests inject
IO exceptions and process exits; they do not simulate hardware power failure or
network-filesystem locking. Other adapters have no distributed lease or CAS.

Named checkpoints retain complete immutable manifests. Their views materialize
in RAM and remain usable after unpinning. GC validates all reachable chunks and
requires its plan to match a fresh calculation under the write lock. Partial GC
interruption is safe because only unreachable objects are removed; produce a
new plan before retrying. No implicit GC runs during compaction.

Checksums detect corruption, not malicious rewriting. New operations stage full
copies, so write memory is O(index size). Queries and persisted chunks remain a
reference implementation for small reproducible experiments.
