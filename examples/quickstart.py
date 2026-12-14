"""Reproducible hot/cold search and fresh-process-style reopening."""
import tempfile
import numpy as np
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter


def main():
    values = np.random.default_rng(42).normal(size=(100, 8)).astype("float32")
    ids = list(range(1000, 1100))
    with tempfile.TemporaryDirectory() as path:
        namespace = Server(LocalObjectStorageAdapter(path)).get_namespace("demo", 8, nlist=8, seed=42)
        namespace.train(values)
        namespace.add_vectors(ids, values, [{"group": i % 2} for i in ids])
        namespace.add_documents(ids, [f"document {i} telescope calibration" for i in ids])
        before = namespace.search(values[0], k=5, nprobe=8, text_query="calibration")
        namespace.flush_hot_index()
        restored = Server(LocalObjectStorageAdapter(path)).get_namespace("demo", 8)
        assert restored.search(values[0], k=5, nprobe=8, text_query="calibration") == before
        restored.add_vectors([1000], np.zeros((1, 8)), [{"updated": True}])
        recovered = Server(LocalObjectStorageAdapter(path)).get_namespace("demo", 8)
        assert recovered.search(np.zeros(8), k=1)[0] == (1000, 0.0, {"updated": True})
        print("100 external IDs, hybrid search, flush, reopen and unflushed update replay verified.")
        print(before)


if __name__ == "__main__":
    main()

