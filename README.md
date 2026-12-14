# PufferX

Hybrid vector + BM25 retrieval with observable commit, recovery and query-work
boundaries. PufferX combines an exact hot buffer, an IVF cold index, equality
metadata filters and reciprocal-rank fusion.

Mixed vector/text transactions stage their changes before writing immutable,
SHA-256-linked journal records. A small atomic pointer publishes the transaction.
Persistent idempotency keys resolve retries, including lost acknowledgements.
Local POSIX operation locks + generation checks reject stale writers.

Flushes merge hot changes into immutable snapshots. Named checkpoints expose
read-only historical views. Compaction and explicit mark-and-sweep plans retain
current data, pinned snapshots and unflushed journal records. Centroid rebuilds
publish a new snapshot without changing external IDs or logical data.

## Run

Python 3.10+, NumPy and scikit-learn; local writer fencing requires POSIX.

```bash
python -m pip install -e . pytest
python -m pytest -q
python examples/quickstart.py
python -m pufferx.operations experiment --output benchmarks/new-run
```

The JSON operational CLI accepts real transaction/query files, checkpoint labels,
rebuild requests and reviewable garbage-collection plans. The original seeded
`pufferx` demo CLI remains available. See [operations](docs/OPERATIONS.md).

## Evidence and scope

The [retained experiment](benchmarks/durable_lifecycle_v1/README.md) exercises
40 storage-write failure boundaries, two abrupt child-process exits and 144
lifecycle queries. Recovery preserves complete transactions; every full-probe
result and exact report agrees with an independent logical oracle. Single-list
probing averages 0.619 recall@5 with a minimum of 0.0.

Queries reside in RAM; flushes and rebuilds are synchronous. Transactions stage
full index copies. Reported distance counts exclude metadata and text-scoring
work, which is reported separately. Hybrid reports expose each rank contribution
and the candidate-pool limit. Full-probe exactness applies to vector ranking.

Retained evidence covers local storage. External adapters still require a
separately enforced single writer; no distributed or hardware power-loss
validation is claimed.

[Research](docs/RESEARCH.md) / [Lifecycle example](examples/quickstart.py) /
[Package metadata](pyproject.toml).
