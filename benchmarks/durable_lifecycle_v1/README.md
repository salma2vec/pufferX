# Durable lifecycle experiment

Seed 20261215; Python/NumPy versions and source hashes are in protocol.json.
`python -m pufferx.operations experiment --output benchmarks/new-run` reproduces
the protocol in a new or empty directory.

The retained run injects exceptions immediately before and after every storage
write in a mixed transaction, snapshot flush and centroid rebuild: 40 boundaries.
A separate child process exits abruptly before/after the WAL commit pointer.
All 42 recovery checks preserve complete logical states, including the lost
acknowledgement case where a write committed before its process stopped.

The query panel contains 36 update/delete phases with checkpoints, compaction,
garbage collection, rebuilds and reopenings. Two metadata predicates and two
probe counts produce 144 rows. Full-probe results and every exact report agree
with an independent logical dictionary + Euclidean-distance oracle. Partial
single-list probing averages 0.619 recall@5, with a minimum of 0.0. No broader
recall, speed, power-failure or distributed-consistency claim follows.

All failure positions, recovered sequence numbers, exact/oracle IDs and query
work are retained. This small local-filesystem experiment does not exercise S3,
multiple hosts, hardware loss, or an adversary who can rewrite checksums.
