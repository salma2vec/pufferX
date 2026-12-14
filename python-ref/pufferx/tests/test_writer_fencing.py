import json
from concurrent.futures import ThreadPoolExecutor
import pytest
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter
from pufferx.locking import StaleWriterError


def ns(adapter):
    return Server(adapter).get_namespace('fence', 2, nlist=2, seed=11)


def test_stale_writer_and_flush_rejected_without_lost_update(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path)
    first, stale = ns(adapter), ns(adapter)
    first.add_documents([1], ['first'])
    for operation in [lambda: stale.add_documents([2], ['second']), stale.flush_hot_index,
                      lambda: stale.transaction(documents={'ids': [2], 'texts': ['second']})]:
        with pytest.raises(StaleWriterError):
            operation()
    fresh = ns(adapter); fresh.add_documents([2], ['second'])
    assert set(ns(adapter).bm25_index.doc_len) == {1, 2}


def test_concurrent_instances_have_one_winner(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path)
    writers = [ns(adapter), ns(adapter)]
    def write(pair):
        i, writer = pair
        try:
            writer.add_documents([i], [str(i)])
            return 'committed'
        except StaleWriterError:
            return 'stale'
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(write, enumerate(writers))) == ['committed', 'stale']
    assert ns(adapter).bm25_index.N == 1


def test_lost_ack_requires_reopen_and_idempotent_resolution(tmp_path, monkeypatch):
    adapter = LocalObjectStorageAdapter(tmp_path); writer = ns(adapter)
    original = adapter.put
    def lost_ack(key, raw):
        result = original(key, raw)
        if key.endswith('/head.json'):
            raise OSError('injected after publication')
        return result
    monkeypatch.setattr(adapter, 'put', lost_ack)
    payload = {'documents': {'ids': [7], 'texts': ['committed']}, 'idempotency_key': 'lost-ack'}
    with pytest.raises(OSError):
        writer.transaction(**payload)
    with pytest.raises(StaleWriterError):
        writer.transaction(**payload)
    monkeypatch.setattr(adapter, 'put', original)
    reopened = ns(adapter)
    assert reopened.transaction(**payload) == {'seq': 1, 'replayed': True}
    assert reopened.bm25_index.N == 1


def test_missing_committed_record_and_head_fail_closed(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path); writer = ns(adapter)
    writer.add_documents([1], ['one']); writer.flush_hot_index()
    adapter._path('fence/journal/head.json').unlink()
    with pytest.raises(ValueError, match='missing journal head'):
        ns(adapter)
