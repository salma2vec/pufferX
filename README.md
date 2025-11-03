# PufferX

object-storage-first hybrid vector + full-text search engine. inspired by turbopuffer, built for scale and speed.

## what it does

combines vector similarity search (ivf index), full-text search (bm25 planned), and metadata filtering. all data lives in object storage (s3-compatible) with local cache for hot shards. writes are immediately visible via hot index, then flushed async to persistent cold index.

## quick start

\`\`\`bash
pip install -e .
pytest python-ref/turbopuffer/tests/
python bench/run_bench.py --dataset synthetic --seed 42
<<<<<<< HEAD
```
=======
\`\`\`
>>>>>>> 3901305 (docs: add architecture + design docs, update references to PufferX)

## license

MIT
