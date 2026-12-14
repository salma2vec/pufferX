import copy
import pytest
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter
from pufferx.locking import StaleWriterError


def ns(adapter):
    return Server(adapter).get_namespace('gc', 2, nlist=2, seed=9)


def test_mark_sweep_preserves_pins_current_and_unflushed_journal(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path); index = ns(adapter)
    index.train([[0., 0.], [2., 2.]])
    index.add_vectors([1], [[0., 0.]]); index.checkpoint('old')
    index.add_vectors([2], [[2., 2.]]); index.compact()
    index.add_documents([3], ['unflushed'])
    plan = index.garbage_plan()
    assert plan['candidates'] and plan['reclaimable_bytes'] > 0
    result = index.collect_garbage(plan)
    assert result['deleted_objects'] == len(plan['candidates'])
    assert index.garbage_plan()['candidates'] == []
    reopened = ns(adapter)
    assert set(row[0] for row in reopened.search([0., 0.], nprobe=2)) == {1, 2}
    assert reopened.bm25_index.search('unflushed')[0][0] == 3
    assert [row[0] for row in reopened.open_snapshot('old').search([0., 0.])] == [1]
    reopened.drop_checkpoint('old')
    next_plan = reopened.garbage_plan()
    assert next_plan['candidates']
    reopened.collect_garbage(next_plan)
    assert ns(adapter).search([0., 0.])[0][0] == 1


def test_changed_or_tampered_plan_rejected(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path); index = ns(adapter)
    index.add_documents([1], ['one']); index.flush_hot_index()
    plan = index.garbage_plan()
    tampered = copy.deepcopy(plan); tampered['candidates'].append({'key': '../other/manifest.json', 'sha256': '0'*64, 'size': 1})
    with pytest.raises(ValueError, match='plan changed'):
        index.collect_garbage(tampered)
    index.add_documents([2], ['two'])
    with pytest.raises(ValueError, match='plan changed'):
        index.collect_garbage(plan)


def test_corrupt_live_snapshot_blocks_gc(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path); index = ns(adapter)
    index.add_documents([1], ['one']); index.flush_hot_index()
    key = index.storage.get_manifest().chunks[0]['key']
    adapter.put('gc/' + key, b'corrupt')
    with pytest.raises(ValueError, match='corrupt'):
        index.garbage_plan()
