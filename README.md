# PufferX

Object-storage-first hybrid search (vectors + BM25 + filters). Immediate write visibility with a hot index; durable cold index on S3-compatible storage.

## Highlights

- IVF vector search with adaptive nprobe (caps at 32), cosine or L2
- BM25 full-text search (English, simple tokenizer), hybrid fusion via RRF
- SPFresh-style hot index with WAL; async merge into IVF
- Object-storage-first with local NVMe cache and atomic manifest updates
- Deterministic seeds, concise API, tests and benchmarks included

## Quickstart (5 min)

Install and run tests/bench:

```bash
pip install -e .
pytest -q
python bench/run_bench.py --smoke
```

Minimal usage:

```python
import numpy as np
from pufferx.core import Server

server = Server()
ns = server.get_namespace(name="demo", dimension=128, nlist=512, seed=42)

# Train IVF on a base set
base = np.random.RandomState(42).normal(0, 1, size=(5000, 128)).astype(np.float32)
ns.train(base, n_iter=10)

# Add hot vectors (immediately searchable)
ids = list(range(100))
vecs = base[:100]
ns.add_vectors(ids, vecs, metadata=[{"split": "hot"} for _ in ids])

# Add some text documents for BM25
docs = [f"document {i} quick brown fox {i%3}" for i in range(200)]
ns.add_documents(list(range(200)), docs)

# Hybrid search (vector + text)
q = base[0]
hits = ns.search(q, k=10, nprobe=8, text_query="quick fox")
print(hits[:3])
```

## CLI (demo)

```bash
pufferx train --ns demo --dim 128 --nlist 512
pufferx add-vectors --ns demo --n 100
pufferx add-docs --ns demo --n 200
pufferx search --ns demo --k 10 --nprobe 8 --text "quick fox"
```

## Benchmarks

- `bench/run_bench.py --smoke` (fast) or default (larger)
- Reports: IVF build/search, hot index latency, storage cold/warm, hybrid cold/warm, nprobe sensitivity (8/16/32)

## Architecture

- Object storage (S3-compatible) as source of truth
- Local cache (LRU/FIFO) for hot chunks
- IVF index: kmeans++ clustering, inverted lists per cluster (IDs persisted)
- Hot index: in-memory buffer with WAL; async merge into IVF
- Manifest: atomic updates; tracks IVF/BM25/WAL chunks with sizes

See  and .

