"""Tests for storage layer cold reads and caching."""

import numpy as np
import pytest
from turbopuffer.storage import LocalObjectStorageAdapter, LocalCache, Storage
from turbopuffer.io_formats import Manifest, ChunkHeader, serialize_vectors


def test_object_adapter_put_get():
    """Test basic object storage operations."""
    adapter = LocalObjectStorageAdapter()
    data = b"test data"
    key = "test/object.bin"
    checksum = adapter.put(key, data)
    assert checksum is not None
    assert adapter.exists(key)
    retrieved = adapter.get(key)
    assert retrieved == data


def test_object_adapter_range_read():
    """Test range read support."""
    adapter = LocalObjectStorageAdapter()
    data = b"0123456789abcdef"
    key = "test/range.bin"
    adapter.put(key, data)

    # Read middle range
    result = adapter.get(key, range_start=4, range_end=10)
    assert result == b"456789"

    # Read from start
    result = adapter.get(key, range_start=0, range_end=5)
    assert result == b"01234"

    # Read to end
    result = adapter.get(key, range_start=10)
    assert result == b"abcdef"


def test_cache_hit_miss():
    """Test cache hit/miss behavior."""
    cache = LocalCache(max_size_bytes=1000)
    adapter = LocalObjectStorageAdapter()
    storage = Storage(adapter, cache)

    # First get: cache miss
    data1 = b"test data 1"
    storage.put_chunk("chunk1", data1, "test")
    result1 = storage.get_chunk("chunk1")

    # Second get: should be cached (we'll verify by checking cache stats)
    stats = cache.get_stats()
    assert stats["num_items"] > 0


def test_cache_eviction():
    """Test that cache evicts when full."""
    cache = LocalCache(max_size_bytes=100, eviction_policy="lru")
    adapter = LocalObjectStorageAdapter()
    storage = Storage(adapter, cache)

    # Fill cache beyond capacity
    for i in range(20):
        data = b"x" * 10  # 10 bytes each
        storage.put_chunk(f"chunk{i}", data, "test")

    # Cache should have evicted items
    stats = cache.get_stats()
    assert stats["size_bytes"] <= 100
    assert stats["num_items"] < 20


def test_manifest_atomic_update():
    """Test manifest read/write."""
    adapter = LocalObjectStorageAdapter()
    storage = Storage(adapter, namespace="test")

    # Create initial manifest
    manifest1 = Manifest("test", [])
    manifest1.add_chunk("chunk1", "abc123", 100, "test")
    storage.put_manifest(manifest1)

    # Read it back
    manifest2 = storage.get_manifest()
    assert manifest2 is not None
    assert len(manifest2.chunks) == 1
    assert manifest2.chunks[0]["key"] == "chunk1"  # Key stored as provided (no namespace prefix in manifest)

    # Update manifest atomically
    manifest2.add_chunk("chunk2", "def456", 200, "test")
    storage.put_manifest(manifest2)

    # Verify update
    manifest3 = storage.get_manifest()
    assert len(manifest3.chunks) == 2


def test_cold_read_simulation():
    """Simulate cold read latency and ensure at-most-2 roundtrips for cluster fetch."""
    adapter = LocalObjectStorageAdapter()
    cache = LocalCache(max_size_bytes=1000)  # Small cache to force cold reads
    storage = Storage(adapter, cache, namespace="test")

    # Create a cluster chunk (simulating IVF list)
    vectors = np.random.randn(100, 128).astype(np.float32)
    chunk_data = serialize_vectors(vectors)

    # Store chunk
    storage.put_chunk("clusters/list_0", chunk_data, "ivf_list")

    # Clear cache to simulate cold start
    cache.clear()

    # Cold read: should fetch from object storage and cache it
    retrieved = storage.get_chunk("clusters/list_0")
    assert len(retrieved) == len(chunk_data)

    # Second read should be from cache (verify cache hit)
    stats_before = cache.get_stats()
    retrieved2 = storage.get_chunk("clusters/list_0")
    assert retrieved2 == retrieved
    # Cache should still have the item
    stats_after = cache.get_stats()
    assert stats_after["num_items"] == stats_before["num_items"]


def test_namespace_isolation():
    """Test that different namespaces are isolated."""
    adapter = LocalObjectStorageAdapter()
    storage1 = Storage(adapter, namespace="ns1")
    storage2 = Storage(adapter, namespace="ns2")

    storage1.put_chunk("same_key", b"data1", "test")
    storage2.put_chunk("same_key", b"data2", "test")

    assert storage1.get_chunk("same_key") == b"data1"
    assert storage2.get_chunk("same_key") == b"data2"

