import numpy as np
import pytest
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter


def ns(adapter):
    return Server(adapter).get_namespace('drift', 2, nlist=2, seed=42)


def test_shifted_partition_rebuild_preserves_logical_vectors(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path); index = ns(adapter)
    values = np.random.default_rng(12).normal(size=(30, 2)).astype('float32')
    index.train(values); index.add_vectors(list(range(30)), values); index.checkpoint('old')
    shifted = values + 100
    index.add_vectors(list(range(30)), shifted)
    before = index.search_report([100., 100.], 7, exact=True)
    result = index.rebuild(nlist=3)
    assert result['after']['mean_squared_centroid_distance'] < result['before']['mean_squared_centroid_distance']
    assert result['after']['hot_vectors'] == 0
    assert result['after']['lists'] == 3
    assert sum(result['after']['prospective_occupancy']) == 30
    after = ns(adapter).search_report([100., 100.], 7, exact=True)
    assert [r['id'] for r in after['results']] == [r['id'] for r in before['results']]
    assert index.open_snapshot('old').search([0., 0.])[0][1] < 5


def test_failed_rebuild_leaves_previous_view(tmp_path, monkeypatch):
    adapter = LocalObjectStorageAdapter(tmp_path); index = ns(adapter)
    index.add_vectors([1, 2], [[0., 0.], [2., 2.]]); index.train([[0., 0.], [2., 2.]])
    before = index.search_report([0., 0.], exact=True)
    original = adapter.put
    def fail(key, raw):
        if key == 'drift/manifest.json':
            raise OSError('injected snapshot publication failure')
        return original(key, raw)
    monkeypatch.setattr(adapter, 'put', fail)
    with pytest.raises(OSError):
        index.rebuild(nlist=1)
    assert index.nlist == 2
    assert index.search_report([0., 0.], exact=True)['results'] == before['results']
    assert ns(adapter).nlist == 2
