import numpy as np

from pufferx.ivf_index import IVFIndex
from pufferx.storage import Storage, LocalObjectStorageAdapter, LocalCache


def test_ivf_id_persistence_roundtrip(tmp_path):
    dim = 4
    nlist = 2
    vectors = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0.1, 0.9, 0, 0]], dtype=np.float32)
    ids = [10, 20, 30]

    storage = Storage(LocalObjectStorageAdapter(base_path=str(tmp_path)), LocalCache(), namespace="ns")
    idx = IVFIndex(dimension=dim, nlist=nlist, seed=123)
    idx.train(vectors, n_iter=5)
    idx.add_vectors(ids, vectors, metadata=[{}, {}, {}])
    meta = idx.save_to_storage(storage, "ns/ivf")

    idx2 = IVFIndex(dimension=dim, nlist=nlist, seed=123)
    idx2.load_from_storage(storage, "ns/ivf", meta)

    # ensure IDs exist in loaded inverted lists
    loaded_ids = []
    for lst in idx2.inverted_lists.values():
        for vid, _ in lst:
            loaded_ids.append(vid)
    assert set(loaded_ids) == set(ids)


