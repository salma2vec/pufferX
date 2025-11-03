# PufferX

object-storage-first hybrid vector + full-text search engine. inspired by turbopuffer, built for scale and speed.

## what it does

combines vector similarity search (ivf index), full-text search (bm25 planned), and metadata filtering. all data lives in object storage (s3-compatible) with local cache for hot shards. writes are immediately visible via hot index, then flushed async to persistent cold index.

## architecture

- **object storage**: s3-compatible primary store (source of truth)
- **local cache**: lru/fifo cache for hot chunks (nvme/ssd)
- **ivf index**: kmeans++ clustering, inverted lists per cluster
- **hot index**: spfresh-style in-memory buffer for immediate writes
- **manifest**: atomic updates via manifest file

see [ARCHITECTURE.md](docs/ARCHITECTURE.md) for details.

## quick start

```bash
pip install -e .
pytest python-ref/turbopuffer/tests/
python bench/run_bench.py --dataset synthetic --seed 42
```

## docs

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) - system design
- [DESIGN.md](docs/DESIGN.md) - design decisions and trade-offs
- [TUNING.md](docs/TUNING.md) - performance tuning

## license

MIT
