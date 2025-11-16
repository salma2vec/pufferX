import numpy as np

from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter


def test_flush_merges_hot_into_ivf(tmp_path):
    server = Server(storage_adapter=LocalObjectStorageAdapter(base_path=str(tmp_path)))
    ns = server.get_namespace(name="ns", dimension=4, nlist=2, max_hot_vectors=100, seed=42)
    base = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
    ns.train(base, n_iter=5)

    ids = [100, 200]
    ns.add_vectors(ids, np.array([[0.9, 0.1, 0, 0], [0.1, 0.9, 0, 0]], dtype=np.float32))
    ns.flush_hot_index()

    # after flush, cold search should see the vectors
    res = ns.search(query=np.array([0.95, 0.05, 0, 0], dtype=np.float32), k=1)
    assert len(res) == 1
    assert res[0][0] in ids


