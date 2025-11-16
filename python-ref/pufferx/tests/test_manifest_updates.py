import numpy as np

from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter


def test_manifest_updates_on_flush(tmp_path):
    server = Server(storage_adapter=LocalObjectStorageAdapter(base_path=str(tmp_path)))
    ns = server.get_namespace(name="ns", dimension=2, nlist=2, max_hot_vectors=10, seed=7)
    base = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    ns.train(base, n_iter=3)
    ns.add_vectors([1], np.array([[0.9, 0.1]], dtype=np.float32))
    ns.flush_hot_index()

    manifest = ns.storage.get_manifest()
    assert manifest is not None
    types = {c["type"] for c in manifest.chunks}
    assert "wal" in types
    assert "centroids" in types
    assert any(t.startswith("ivf_") for t in types)


