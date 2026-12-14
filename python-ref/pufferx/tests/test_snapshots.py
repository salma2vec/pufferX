import pytest
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter


def ns(adapter):
    return Server(adapter).get_namespace('snap', 2, nlist=2, seed=2)


def test_pinned_snapshot_is_stable_and_read_only(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path); live = ns(adapter)
    live.train([[0., 0.], [5., 5.]])
    live.transaction(vectors={'ids': [1], 'vectors': [[0., 0.]]}, documents={'ids': [1], 'texts': ['before']})
    pin = live.checkpoint('before')
    live.transaction(delete_vectors=[1], delete_documents=[1], vectors={'ids': [2], 'vectors': [[5., 5.]]}, documents={'ids': [2], 'texts': ['after']})
    live.flush_hot_index()
    old = live.open_snapshot('before')
    assert [r[0] for r in old.search([0., 0.], nprobe=2)] == [1]
    assert old.bm25_index.search('before')[0][0] == 1
    assert old._last_seq == pin['seq'] == 1
    assert [r[0] for r in ns(adapter).search([5., 5.])] == [2]
    for action in [lambda: old.add_documents([3], ['no']), old.flush_hot_index,
                   lambda: old.checkpoint('copy'), lambda: old.delete([1])]:
        with pytest.raises(RuntimeError, match='read-only'):
            action()
    with pytest.raises(ValueError, match='already exists'):
        live.checkpoint('before')
    live.drop_checkpoint('before')
    assert live.list_snapshots() == {}
    # An already materialized view remains usable after unpinning.
    assert old.search([0., 0.])[0][0] == 1


def test_pin_manifest_corruption_and_bad_labels(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path); live = ns(adapter)
    live.add_documents([1], ['one']); pin = live.checkpoint('one')
    with pytest.raises(ValueError, match='label'):
        live.checkpoint('../escape')
    adapter.put('snap/' + pin['manifest_key'], b'{}')
    # A separate reader has no immutable-object cache from the original process.
    with pytest.raises(ValueError, match='checksum'):
        ns(adapter).open_snapshot('one')
