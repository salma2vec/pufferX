import pytest
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter


def ns(adapter, capacity=10):
    return Server(adapter).get_namespace('tx', 2, nlist=2, max_hot_vectors=capacity, seed=1)


def test_mixed_transaction_idempotency_survives_flush(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path); index = ns(adapter)
    payload = {'vectors': {'ids': [3], 'vectors': [[1., 2.]]}, 'documents': {'ids': [3], 'texts': ['alpha beta']}, 'idempotency_key': 'request-1'}
    assert index.transaction(**payload) == {'seq': 1, 'replayed': False}
    assert index.transaction(**payload) == {'seq': 1, 'replayed': True}
    reopened = ns(adapter)
    assert reopened.transaction(**payload) == {'seq': 1, 'replayed': True}
    reopened.train([[0., 0.], [3., 3.]])
    again = ns(adapter)
    assert again.transaction(**payload)['replayed']
    with pytest.raises(ValueError, match='different intent'):
        again.transaction(documents={'ids': [3], 'texts': ['changed']}, idempotency_key='request-1')
    assert again.bm25_index.search('alpha')[0][0] == 3


def test_invalid_second_operation_leaves_first_uncommitted(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path); index = ns(adapter, capacity=1)
    index.add_vectors([1], [[0., 0.]])
    before = index._wal_head.copy()
    with pytest.raises(ValueError, match='capacity'):
        index.transaction(documents={'ids': [7], 'texts': ['must not appear']}, vectors={'ids': [2], 'vectors': [[1., 1.]]})
    assert index._wal_head == before
    assert not index.bm25_index.search('appear')
    assert not ns(adapter, 1).bm25_index.search('appear')


def test_delete_then_insert_can_reuse_full_hot_capacity(tmp_path):
    index = ns(LocalObjectStorageAdapter(tmp_path), 1)
    index.add_vectors([1], [[0., 0.]])
    index.transaction(delete_vectors=[1], vectors={'ids': [2], 'vectors': [[2., 2.]]})
    assert [r[0] for r in index.search([0., 0.])] == [2]


def test_pointer_failure_does_not_publish_any_memory(tmp_path, monkeypatch):
    adapter = LocalObjectStorageAdapter(tmp_path); index = ns(adapter)
    original = adapter.put
    def fail(key, raw):
        if key.endswith('/head.json'):
            raise OSError('fail pointer')
        return original(key, raw)
    monkeypatch.setattr(adapter, 'put', fail)
    with pytest.raises(OSError):
        index.transaction(vectors={'ids': [3], 'vectors': [[1., 2.]]}, documents={'ids': [3], 'texts': ['alpha']})
    assert not index.hot_index.vector_index and not index.bm25_index.N
    assert not ns(adapter).hot_index.vector_index
