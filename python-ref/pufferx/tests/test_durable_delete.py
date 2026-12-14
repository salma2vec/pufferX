import pytest
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter


def ns(adapter):
    return Server(adapter).get_namespace('delete', 2, nlist=2, seed=3)


def test_hot_cold_document_delete_and_reuse(tmp_path):
    adapter = LocalObjectStorageAdapter(tmp_path); index = ns(adapter)
    index.train([[0., 0.], [5., 5.]])
    index.add_vectors([7, 91], [[0., 0.], [5., 5.]])
    index.add_documents([7, 91], ['red oak', 'blue pine'])
    index.flush_hot_index()
    index.add_vectors([7, 22], [[3., 3.], [2., 2.]])
    index.delete([7, 22], [7])
    for view in [index, ns(adapter)]:
        assert [r[0] for r in view.search([0., 0.], nprobe=2)] == [91]
        assert not view.bm25_index.search('oak')
        assert view.bm25_index.N == 1
    index.add_vectors([7], [[1., 1.]])
    index.add_documents([7], ['white birch'])
    index.flush_hot_index()
    reopened = ns(adapter)
    assert reopened.search([1., 1.], nprobe=2)[0][0] == 7
    assert reopened.bm25_index.search('birch')[0][0] == 7
    assert not reopened.bm25_index.search('oak')


def test_unknown_and_repeated_ids_do_not_corrupt(tmp_path):
    index = ns(LocalObjectStorageAdapter(tmp_path))
    index.add_vectors([1], [[0., 0.]])
    index.delete([999])
    assert index.search([0., 0.])[0][0] == 1
    with pytest.raises(ValueError):
        index.delete([1, 1])
    with pytest.raises(ValueError):
        index.delete([True])
    index.delete([1]); index.delete([1])
    assert index.search([0., 0.]) == []
