"""Synthetic recall/timing benchmark. Exceptions fail the command."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python-ref"))
from pufferx.ivf_index import IVFIndex
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter


def timed(call):
    start = time.perf_counter()
    result = call()
    return result, (time.perf_counter() - start) * 1000


def run_benchmark_suite(dataset="synthetic", seed=42, smoke=False):
    if dataset != "synthetic":
        raise ValueError("Only the synthetic dataset is implemented")
    n, dimension, nq, nlist = (1000, 32, 30, 32) if smoke else (10000, 64, 100, 128)
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(n, dimension)).astype("float32")
    queries = rng.normal(size=(nq, dimension)).astype("float32")
    ids = list(range(10000, 10000 + n))
    expected = []
    for query in queries:
        distances = np.linalg.norm(values - query, axis=1)
        expected.append({ids[i] for i in np.argsort(distances)[:10]})
    index = IVFIndex(dimension, nlist=nlist, seed=seed)
    _, training_ms = timed(lambda: index.train(values))
    _, add_ms = timed(lambda: index.add_vectors(ids, values))
    probes = {}
    for nprobe in sorted(set((1, 8, min(16, nlist), nlist))):
        recalls, latencies = [], []
        for query, truth in zip(queries, expected):
            rows, elapsed = timed(lambda: index.search(query, k=10, nprobe=nprobe))
            recalls.append(len(truth & {i for i, _, _ in rows}) / 10)
            latencies.append(elapsed)
        probes[str(nprobe)] = {"recall_at_10": float(np.mean(recalls)),
                               "mean_query_ms": float(np.mean(latencies)),
                               "p95_query_ms": float(np.percentile(latencies, 95))}
    if probes[str(nlist)]["recall_at_10"] != 1.0:
        raise AssertionError("Full-probe IVF must match the exact baseline")
    with tempfile.TemporaryDirectory() as path:
        namespace = Server(LocalObjectStorageAdapter(path)).get_namespace("bench", dimension, nlist=nlist, seed=seed)
        namespace.train(values)
        _, journaled_add_ms = timed(lambda: namespace.add_vectors(ids, values))
        namespace.add_documents(ids, [f"telescope observation {i}" for i in ids])
        _, flush_ms = timed(namespace.flush_hot_index)
        fresh, restore_ms = timed(lambda: Server(LocalObjectStorageAdapter(path)).get_namespace("bench", dimension))
        rows, warm_ms = timed(lambda: fresh.search(queries[0], k=10, nprobe=nlist, text_query="telescope"))
        assert len(rows) == 10
        assert set(fresh.ivf_index._locations) == set(ids)
    return {"dataset": dataset, "seed": seed, "n_vectors": n, "dimension": dimension,
            "independent_queries": nq, "nlist": nlist, "k": 10, "training_ms": training_ms,
            "explicit_insert_ms": add_ms, "nprobe": probes,
            "lifecycle": {"journaled_batch_add_ms": journaled_add_ms, "flush_ms": flush_ms,
                          "fresh_restore_ms": restore_ms, "warm_hybrid_query_ms": warm_ms,
                          "external_ids_verified": n},
            "scope": "Synthetic CPU reference; vectors are resident in RAM after restore."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="synthetic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    results = run_benchmark_suite(args.dataset, args.seed, args.smoke)
    print(json.dumps(results, indent=2))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

