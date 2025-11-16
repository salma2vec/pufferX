"""Deterministic benchmark harness for PufferX."""

import argparse
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, Any, List
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "python-ref"))

from pufferx.ivf_index import IVFIndex
from pufferx.storage import LocalObjectStorageAdapter, Storage
from pufferx.spfresh_hotindex import SPFreshHotIndex
from pufferx.utils import seeded_rng
from pufferx.core import Server


def generate_synthetic_dataset(n_vectors: int, dimension: int, seed: int = 42) -> np.ndarray:
    """Generate deterministic synthetic dataset."""
    rng = seeded_rng(seed)
    return rng.normal(0, 1, size=(n_vectors, dimension)).astype(np.float32)


def benchmark_ivf_index(
    vectors: np.ndarray, nlist: int = 1024, nprobe: int = 16, seed: int = 42
) -> Dict[str, Any]:
    """Benchmark IVF index build and search."""
    dimension = vectors.shape[1]
    n_vectors = vectors.shape[0]

    # Build index
    start = time.time()
    index = IVFIndex(dimension=dimension, nlist=nlist, seed=seed)
    index.train(vectors, n_iter=20)
    build_time = time.time() - start

    # Generate test queries
    rng = seeded_rng(seed + 1)
    n_queries = 100
    queries = rng.normal(0, 1, size=(n_queries, dimension)).astype(np.float32)

    # Search benchmarks
    search_times = []
    for query in queries:
        start = time.time()
        results = index.search(query, k=10, nprobe=nprobe)
        search_times.append(time.time() - start)

    avg_search_time = sum(search_times) / len(search_times)
    p99_search_time = sorted(search_times)[int(len(search_times) * 0.99)]

    return {
        "build_time_seconds": build_time,
        "avg_search_time_ms": avg_search_time * 1000,
        "p99_search_time_ms": p99_search_time * 1000,
        "n_vectors": n_vectors,
        "dimension": dimension,
        "nlist": nlist,
        "nprobe": nprobe,
    }

def benchmark_nprobe_sensitivity(vectors: np.ndarray, seed: int = 42) -> Dict[str, Any]:
    """Run searches with nprobe in {8,16,32} and report avg and p99 ms."""
    dimension = vectors.shape[1]
    index = IVFIndex(dimension=dimension, nlist=512, seed=seed)
    index.train(vectors, n_iter=10)
    rng = seeded_rng(seed + 2)
    queries = rng.normal(0, 1, size=(100, dimension)).astype(np.float32)
    out: Dict[str, Any] = {}
    for nprobe in (8, 16, 32):
        times = []
        for q in queries:
            t0 = time.time()
            _ = index.search(q, k=10, nprobe=nprobe)
            times.append(time.time() - t0)
        out[str(nprobe)] = {
            "avg_ms": (sum(times) / len(times)) * 1000,
            "p99_ms": sorted(times)[int(len(times) * 0.99)] * 1000,
        }
    return out


def benchmark_hot_index(
    vectors: np.ndarray, max_hot: int = 10000, seed: int = 42
) -> Dict[str, Any]:
    """Benchmark hot index write and search."""
    dimension = vectors.shape[1]
    n_writes = min(1000, vectors.shape[0])

    hot_index = SPFreshHotIndex(dimension=dimension, max_hot_vectors=max_hot, seed=seed)

    # Write benchmark
    write_times = []
    for i in range(n_writes):
        start = time.time()
        hot_index.add_vector(i, vectors[i], metadata={"id": i})
        write_times.append(time.time() - start)

    # Search benchmark
    rng = seeded_rng(seed + 1)
    n_queries = 100
    queries = rng.normal(0, 1, size=(n_queries, dimension)).astype(np.float32)

    search_times = []
    for query in queries:
        start = time.time()
        results = hot_index.search(query, k=10)
        search_times.append(time.time() - start)

    return {
        "avg_write_time_us": (sum(write_times) / len(write_times)) * 1e6,
        "avg_search_time_ms": (sum(search_times) / len(search_times)) * 1000,
        "n_writes": n_writes,
        "dimension": dimension,
        "max_hot_vectors": max_hot,
    }


def benchmark_storage(
    vectors: np.ndarray, seed: int = 42
) -> Dict[str, Any]:
    """Benchmark storage layer cold vs hot reads."""
    adapter = LocalObjectStorageAdapter()
    storage = Storage(adapter, namespace="bench")

    # Store chunks
    chunk_data = vectors[:100].tobytes()
    storage.put_chunk("test_chunk", chunk_data, "test")

    # Cold read
    start = time.time()
    storage.cache.clear()  # Force cold read
    retrieved = storage.get_chunk("test_chunk")
    cold_read_time = time.time() - start

    # Hot read (from cache)
    start = time.time()
    retrieved2 = storage.get_chunk("test_chunk")
    hot_read_time = time.time() - start

    return {
        "cold_read_time_ms": cold_read_time * 1000,
        "hot_read_time_ms": hot_read_time * 1000,
        "chunk_size_bytes": len(chunk_data),
        "cache_hit_ratio": hot_read_time / cold_read_time if cold_read_time > 0 else 0.0,
    }


def run_benchmark_suite(dataset: str, seed: int, smoke: bool = False) -> Dict[str, Any]:
    """Run full benchmark suite."""
    if smoke:
        n_vectors = 1000
        dimension = 64
    else:
        n_vectors = 10000
        dimension = 128

    print(f"Generating {dataset} dataset: {n_vectors} vectors, dim={dimension}, seed={seed}")
    vectors = generate_synthetic_dataset(n_vectors, dimension, seed=seed)

    results = {
        "dataset": dataset,
        "seed": seed,
        "n_vectors": n_vectors,
        "dimension": dimension,
        "timestamp": time.time(),
    }

    print("Benchmarking IVF index...")
    results["ivf"] = benchmark_ivf_index(vectors, nlist=64 if smoke else 1024, seed=seed)

    print("Benchmarking hot index...")
    results["hot_index"] = benchmark_hot_index(vectors, max_hot=1000 if smoke else 10000, seed=seed)

    print("Benchmarking storage...")
    results["storage"] = benchmark_storage(vectors, seed=seed)

    print("Benchmarking hybrid (vector+text) cold vs warm...")
    try:
        server = Server()
        ns = server.get_namespace(name="bench", dimension=dimension, nlist=64 if smoke else 256, max_hot_vectors=5000, seed=seed)
        ns.train(vectors[: (n_vectors // 2)], n_iter=10)
        # add some hot vectors
        hot_ids = list(range(100))
        ns.add_vectors(hot_ids, vectors[:100], metadata=[{"split": "hot"} for _ in hot_ids])
        # add some documents
        texts = [f"document number {i} with term quick {i%5}" for i in range(500)]
        ns.add_documents(list(range(500)), texts, metadata=[{"grp": i % 2} for i in range(500)])
        qvec = vectors[0]
        # cold (clear cache by rebuilding storage cache)
        ns.storage.cache.clear()
        t0 = time.time()
        _ = ns.search(qvec, k=10, nprobe=8, text_query="quick document")
        cold_ms = (time.time() - t0) * 1000
        # warm
        t1 = time.time()
        _ = ns.search(qvec, k=10, nprobe=8, text_query="quick document")
        warm_ms = (time.time() - t1) * 1000
        results["hybrid"] = {"cold_query_ms": cold_ms, "warm_query_ms": warm_ms}
    except Exception as e:
        results["hybrid"] = {"error": str(e)}

    print("Benchmarking nprobe sensitivity (8/16/32)...")
    try:
        results["nprobe"] = benchmark_nprobe_sensitivity(vectors, seed=seed)
    except Exception as e:
        results["nprobe"] = {"error": str(e)}

    return results


def main():
    parser = argparse.ArgumentParser(description="Run PufferX benchmarks")
    parser.add_argument("--dataset", default="synthetic", help="Dataset name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--smoke", action="store_true", help="Run smoke test (small dataset)")
    parser.add_argument("--output", type=str, help="Output JSON file")

    args = parser.parse_args()

    results = run_benchmark_suite(args.dataset, args.seed, smoke=args.smoke)

    # Print summary
    print("\n=== Benchmark Results ===")
    print(json.dumps(results, indent=2))

    # Save to file if requested
    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

