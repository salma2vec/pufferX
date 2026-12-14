"""Durability, exact-oracle and update regression tests."""
import json
import os
import subprocess
import sys
import numpy as np
import pytest

from pufferx.core import Server
from pufferx.ivf_index import IVFIndex
from pufferx.bm25_index import BM25Index, SimpleTokenizer
from pufferx.storage import LocalObjectStorageAdapter, LocalCache, Storage


def reopen(path, name="demo", dimension=3, **kwargs):
    return Server(LocalObjectStorageAdapter(str(path))).get_namespace(name, dimension, **kwargs)


def points():
    return np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [-1., 0., 0.]], dtype=np.float32)


def test_training_fits_without_inserting_and_caps_small_samples():
    index = IVFIndex(3, nlist=100, seed=4)
    index.train(points())
    assert index.nlist == 4
    assert index.search(points()[0]) == []
    assert sum(map(len, index.inverted_lists.values())) == 0


def test_ivf_full_probe_matches_independent_oracle_with_external_ids(tmp_path):
    rng = np.random.default_rng(412)
    values, queries = rng.normal(size=(150, 9)).astype("float32"), rng.normal(size=(13, 9)).astype("float32")
    ids = list(range(-100, 350, 3))
    index = IVFIndex(9, nlist=12, seed=412)
    index.train(values)
    index.add_vectors(ids, values, [{"parity": i % 2} for i in ids])
    storage = Storage(LocalObjectStorageAdapter(str(tmp_path)), namespace="oracle")
    chunks = index.save_to_storage(storage, "ivf")
    loaded = IVFIndex(9, nlist=1)
    loaded.load_from_storage(Storage(LocalObjectStorageAdapter(str(tmp_path)), namespace="oracle"), "ivf", chunks)
    for query in queries:
        expected = sorted(zip(ids, np.linalg.norm(values - query, axis=1)), key=lambda row: (row[1], row[0]))[:10]
        for candidate in (index, loaded):
            actual = candidate.search(query, k=10, nprobe=1000)
            assert [i for i, _, _ in actual] == [i for i, _ in expected]
            np.testing.assert_allclose([d for _, d, _ in actual], [d for _, d in expected], rtol=1e-6)
            assert all(m["parity"] == i % 2 for i, _, m in actual)


def test_hot_flush_reopen_update_filter_and_reflush(tmp_path):
    ns = reopen(tmp_path, nlist=2, seed=9)
    ns.train(points())
    ns.add_vectors([100, 200], points()[:2], [{"group": "old"}, {"group": "other"}])
    ns.add_documents([100, 200], ["first telescope", "second telescope"],
                     [{"group": "old"}, {"group": "other"}])
    before = ns.search(points()[0], k=2, text_query="telescope")
    ns.flush_hot_index()
    assert not ns.hot_index.vector_index
    restored = reopen(tmp_path)
    assert restored.search(points()[0], k=2, text_query="telescope") == before
    assert set(restored.ivf_index._locations) == {100, 200}
    # The new vector is farther away; the closer stale cold version must never win.
    restored.add_vectors([100], points()[3:], [{"group": "new"}])
    restored.add_documents([100], ["updated galaxy"], [{"group": "new"}])
    assert restored.search(points()[0], k=10, metadata_filter={"group": "old"}) == []
    hit = next(row for row in restored.search(points()[0], k=10) if row[0] == 100)
    assert hit[1] == pytest.approx(2.)
    assert hit[2] == {"group": "new"}
    # Reopen without flushing replays both updates.
    recovered = reopen(tmp_path)
    assert recovered.search(points()[0], k=10) == restored.search(points()[0], k=10)
    assert recovered.bm25_index.search("first") == []
    assert recovered.bm25_index.search("galaxy")[0][0] == 100
    recovered.flush_hot_index()
    recovered.flush_hot_index()
    final = reopen(tmp_path)
    assert set(final.ivf_index._locations) == {100, 200}
    assert sum(map(len, final.ivf_index.inverted_lists.values())) == 2
    assert final.search(points()[0], k=10) == recovered.search(points()[0], k=10)


def test_untrained_wal_recovery_and_flush_preserves_pending_vectors(tmp_path):
    ns = reopen(tmp_path, nlist=2, max_hot_vectors=5)
    ns.add_vectors([45], points()[:1], [{"state": "pending"}])
    ns.add_documents([45], ["journal survives restart"])
    with pytest.raises(ValueError, match="Train"):
        ns.flush_hot_index()
    assert ns.search(points()[0])[0][0] == 45
    recovered = reopen(tmp_path)
    assert recovered.search(points()[0])[0][0] == 45
    assert recovered.bm25_index.search("restart")[0][0] == 45
    recovered.train(points())
    final = reopen(tmp_path)
    assert final._trained
    assert final.search(points()[0])[0][0] == 45
    assert set(final.ivf_index._locations) == {45}


class FailingAdapter(LocalObjectStorageAdapter):
    fail_suffix = None

    def put(self, key, data):
        if self.fail_suffix and key.endswith(self.fail_suffix):
            raise OSError("injected storage failure")
        return super().put(key, data)


def test_failed_manifest_publish_keeps_previous_snapshot_and_replayable_wal(tmp_path):
    adapter = FailingAdapter(str(tmp_path))
    ns = Server(adapter).get_namespace("demo", 3, nlist=2, seed=2)
    ns.train(points())
    ns.add_vectors([71], points()[:1], [{"version": 1}])
    ns.flush_hot_index()
    old_manifest = adapter.get("demo/manifest.json")
    ns.add_vectors([71, 72], points()[2:], [{"version": 2}, {"version": 1}])
    adapter.fail_suffix = "manifest.json"
    with pytest.raises(OSError, match="injected"):
        ns.flush_hot_index()
    assert adapter.get("demo/manifest.json") == old_manifest
    assert set(ns.hot_index.vector_index) == {71, 72}
    recovered = reopen(tmp_path)
    assert recovered.search(points()[2], k=2)[0] == (71, 0., {"version": 2})
    adapter.fail_suffix = None
    ns.flush_hot_index()
    assert reopen(tmp_path).search(points()[2], k=2) == recovered.search(points()[2], k=2)


def test_failed_wal_write_does_not_publish_or_partially_apply_batch(tmp_path):
    adapter = FailingAdapter(str(tmp_path))
    ns = Server(adapter).get_namespace("demo", 3, max_hot_vectors=2)
    adapter.fail_suffix = "journal/head.json"
    with pytest.raises(OSError):
        ns.add_vectors([1], points()[:1])
    assert ns.search(points()[0]) == []
    adapter.fail_suffix = None
    ns.add_vectors([1], points()[:1])
    with pytest.raises(RuntimeError):
        ns.add_vectors([2, 3], points()[1:3])
    assert set(ns.hot_index.vector_index) == {1}
    assert set(reopen(tmp_path).hot_index.vector_index) == {1}
    with pytest.raises(ValueError):
        ns.add_vectors([2, 3], [[0, 0, 0], [float("nan"), 0, 0]])
    assert set(ns.hot_index.vector_index) == {1}


def test_corrupt_snapshot_and_wal_are_rejected(tmp_path):
    ns = reopen(tmp_path, nlist=2)
    ns.train(points())
    ns.add_vectors([10], points()[:1])
    ns.flush_hot_index()
    manifest = ns.storage.get_manifest()
    key = next(c["key"] for c in manifest.chunks if c["type"] == "ivf_list")
    adapter = LocalObjectStorageAdapter(str(tmp_path))
    adapter.put(f"demo/{key}", b"corrupt")
    with pytest.raises(ValueError, match="Corrupt"):
        reopen(tmp_path)
    other = tmp_path / "wal-only"
    pending = reopen(other)
    pending.add_vectors([3], points()[:1])
    LocalObjectStorageAdapter(str(other)).put("demo/journal/head.json", b"{broken")
    with pytest.raises(ValueError):
        reopen(other)


def test_cosine_metric_zero_vectors_and_configuration_survive_reopen(tmp_path):
    ns = reopen(tmp_path, nlist=2, use_cosine=True, bm25_k1=1.8, bm25_b=.4, bm25_stopwords=set())
    values = np.array([[2., 0., 0.], [0., 3., 0.], [0., 0., 0.]], dtype="float32")
    ns.train(values)
    ns.add_vectors([41, 42, 43], values)
    ns.add_documents([41], ["the telescope"])
    ns.flush_hot_index()
    restored = reopen(tmp_path)
    assert restored.use_cosine
    assert restored.bm25_index.k1 == 1.8
    assert restored.bm25_index.b == .4
    assert restored.bm25_index.tokenizer.stopwords == set()
    assert restored.bm25_index.search("the")[0][0] == 41
    results = restored.search(np.array([1., 0., 0.]), k=3, nprobe=100)
    assert results[0][:2] == (41, 0.)
    assert {i: d for i, d, _ in results} == {41: 0., 42: 1., 43: 1.}
    assert all(d == 1. for _, d, _ in restored.search(np.zeros(3), k=3))


def test_bm25_upserts_remove_old_terms_and_replace_metadata():
    index = BM25Index(tokenizer=SimpleTokenizer(set()))
    index.add_documents([17], ["old old term"], [{"version": 1}])
    index.add_documents([17], ["new"], [{"version": 2}])
    assert index.search("old") == []
    assert index.N == 1
    assert index.df == {"new": 1}
    assert index.search("new")[0][2] == {"version": 2}
    index.add_documents([17], [""])
    assert index.search("new") == []
    assert index.N == 1 and index.avgdl == 0


def test_fresh_storage_listing_atomic_replacement_and_namespace_validation(tmp_path):
    first = LocalObjectStorageAdapter(str(tmp_path))
    first.put("a/one", b"original")
    second = LocalObjectStorageAdapter(str(tmp_path))
    assert second.list_keys("a/") == ["a/one"]
    second.put("a/one", b"replacement")
    assert first.get("a/one") == b"replacement"
    for bad in ("../escape", "/absolute", "a/../../escape"):
        with pytest.raises(ValueError):
            first.put(bad, b"x")
    with pytest.raises(ValueError):
        Storage(first, namespace="..")
    ns = reopen(tmp_path / "dimension")
    ns.add_vectors([1], points()[:1])
    with pytest.raises(ValueError, match="dimension"):
        reopen(tmp_path / "dimension", dimension=4)


def test_cache_replacement_never_returns_stale_value_and_fifo_is_fifo():
    cache = LocalCache(5)
    cache.put("a", b"123")
    cache.put("a", b"1")
    assert cache.get_stats()["size_bytes"] == 1
    assert not cache.put("a", b"123456")
    assert cache.get("a") is None
    fifo = LocalCache(2, eviction_policy="fifo")
    fifo.put("a", b"a")
    fifo.put("b", b"b")
    fifo.get("a")
    fifo.put("c", b"c")
    assert fifo.get("a") is None
    assert fifo.get("b") == b"b"


def test_cli_commands_share_persistent_namespace(tmp_path):
    prefix = [sys.executable, "-m", "pufferx.cli", "--storage", str(tmp_path)]
    commands = [
        ["train", "--ns", "demo", "--dim", "3", "--nlist", "2", "--n", "12"],
        ["add-vectors", "--ns", "demo", "--dim", "3", "--n", "4", "--start-id", "100"],
        ["add-docs", "--ns", "demo", "--dim", "3", "--n", "4", "--start-id", "100"],
        ["search", "--ns", "demo", "--dim", "3", "--k", "2", "--text", "fox"],
    ]
    outputs = [subprocess.run(prefix + command, check=True, capture_output=True, text=True).stdout
               for command in commands]
    assert "(100," in outputs[-1]
    restored = reopen(tmp_path)
    assert set(restored.ivf_index._locations) == {100, 101, 102, 103}
    assert restored.bm25_index.N == 4
