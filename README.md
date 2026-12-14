# PufferX

Vector search + BM25 text search, with a journaled write buffer and recoverable snapshots.

PufferX combines an in-memory IVF index, equality metadata filters, and reciprocal-rank fusion. New writes enter a hot buffer and shadow older records by external ID. A synchronous flush merges them into immutable snapshot chunks, then publishes the manifest last.

Successful namespace writes update a JSON journal before becoming visible. A fresh server checks snapshot sizes and SHA-256 hashes, restores configuration and external IDs, and replays journal entries newer than the snapshot watermark. The local storage adapter uses atomic file replacement.

## Run

Python 3.10+:

```bash
python -m pip install -e . pytest
python examples/quickstart.py
python bench/run_bench.py --smoke --seed 42
python -m pytest -q
```

The quick start exercises vector + text search, flush, reopen, and replay of an unflushed update. The `pufferx` CLI also supports training, insertion, and search against an explicit storage directory.

Training fits centroids only; call `add_vectors()` to insert records. Existing IDs are upserts. Reopen stored namespaces without retraining. `nprobe` controls IVF search work; probing every list permits exact vector ranking.

## Verified behavior

[CI passed 36 tests on Python 3.10 and 3.12](https://github.com/salma2vec/pufferX/actions/runs/49376433002), including update shadowing, malformed inputs, failed snapshot publication, and journal recovery. The benchmark restored and verified **1,000 external IDs**. Demo runs and wheel builds also passed.

Scope: one writer per namespace, synchronous flushes, and RAM-resident queries. The optional S3 adapter is implemented; retained end-to-end evidence covers local storage. Snapshots have no automatic garbage collection, and there is no delete API.

[Lifecycle example](examples/quickstart.py) / [Reproducible benchmark](bench/run_bench.py) / [Package metadata](pyproject.toml).
