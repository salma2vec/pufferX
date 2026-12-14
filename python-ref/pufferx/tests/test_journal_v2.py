import json
import pytest
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter
from pufferx import journal


def open_ns(adapter):
    return Server(adapter).get_namespace('v2', 2, nlist=2, seed=7)


def test_immutable_chain_replay_and_snapshot_anchor(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path)
    ns = open_ns(adapter)
    ns.add_vectors([10], [[1., 2.]])
    first = ns._wal_head.copy()
    ns.add_documents([10], ['blue moon'])
    assert first['key'] != ns._wal_head['key']
    restored = open_ns(adapter)
    assert restored.search([1., 2.])[0][0] == 10
    assert restored.bm25_index.search('moon')[0][0] == 10
    restored.train([[1., 2.], [3., 4.]])
    restored.add_vectors([99], [[3., 4.]])
    again = open_ns(adapter)
    assert [row[0] for row in again.search([3., 4.], k=2, nprobe=2)] == [99, 10]
    assert again._last_seq == 3


def test_orphan_record_does_not_commit(tmp_path, monkeypatch):
    adapter = LocalObjectStorageAdapter(tmp_path); ns = open_ns(adapter)
    ns.add_vectors([10], [[1., 2.]])
    original = adapter.put
    def fail(key, raw):
        if key.endswith('/head.json'):
            raise OSError('injected before pointer')
        return original(key, raw)
    monkeypatch.setattr(adapter, 'put', fail)
    with pytest.raises(OSError):
        ns.add_vectors([99], [[3., 4.]])
    assert ns._last_seq == 1
    assert [r[0] for r in open_ns(adapter).search([3., 4.])] == [10]
    assert len(adapter.list_keys('v2/journal/')) == 3


def test_corrupt_committed_record_fails_closed(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path); ns = open_ns(adapter)
    ns.add_documents([10], ['blue'])
    adapter.put('v2/' + ns._wal_head['key'], b'{}')
    with pytest.raises(ValueError, match='checksum'):
        open_ns(adapter)


def test_legacy_unflushed_migration(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path); ns = open_ns(adapter)
    entries = [{'seq': 1, 'kind': 'documents', 'ids': [7], 'texts': ['old'], 'metadata': [{}]}]
    adapter.put('v2/wal.json', json.dumps({'version': 1, 'config': ns._config(), 'entries': entries}).encode())
    restored = open_ns(adapter); restored.add_documents([8], ['new'])
    again = open_ns(adapter)
    assert set(again.bm25_index.doc_len) == {7, 8}
    assert again._last_seq == 2
