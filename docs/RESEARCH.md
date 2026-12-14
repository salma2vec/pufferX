# Durable retrieval research contract

[Quake, OSDI 2025](https://www.usenix.org/conference/osdi25/presentation/mohoney)
motivates evaluating updates and partition drift, alongside steady-state recall.
[P-HNSW, 2025](https://www.mdpi.com/2076-3417/15/19/10554) studies logging for
persistent-memory graph recovery. PufferX instead uses filesystem/object records
and immutable IVF/BM25 snapshots. It does not reproduce either system or claim
their performance. The extension makes publication boundaries, recovery and
query work observable in a small Python reference implementation.

Durability experiments inject failures before/after individual storage writes
and reopen from the last committed pointer. They test software recovery under
the local adapter's atomic replacement contract, not power-failure behavior,
distributed object-store consistency or persistent-memory hardware.

[SQLite's atomic-commit discussion](https://www.sqlite.org/atomiccommit.html)
provides the engineering distinction between staged state, a publication point,
locking and assumptions about filesystem flushes. PufferX uses its own immutable
record protocol, not SQLite's rollback-journal implementation. The source and
[retained failure matrix](../benchmarks/durable_lifecycle_v1/README.md) identify
exactly which boundaries were tested and which durability assumptions remain.
