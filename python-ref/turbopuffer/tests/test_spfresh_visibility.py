"""Tests for SPFresh hot index immediate write visibility."""

import numpy as np
import pytest
from turbopuffer.spfresh_hotindex import SPFreshHotIndex
from turbopuffer.storage import LocalObjectStorageAdapter, Storage
from turbopuffer.utils import l2_distance


@pytest.fixture
def hot_index():
    """Create a hot index for testing."""
    return SPFreshHotIndex(dimension=128, max_hot_vectors=100, seed=42)


def test_hot_index_add_search(hot_index):
    """Test that vectors added to hot index are immediately searchable."""
    # Add some vectors
    vectors = np.random.randn(10, 128).astype(np.float32)
    for i, vector in enumerate(vectors):
        hot_index.add_vector(i, vector, metadata={"id": i})

    # Search immediately
    query = vectors[0]
    results = hot_index.search(query, k=5)

    # Should find at least the query vector itself
    assert len(results) > 0
    vector_ids = [vid for vid, _, _ in results]
    assert 0 in vector_ids  # Query vector should be in results


def test_hot_index_immediate_visibility(hot_index):
    """Test that writes are visible immediately before flush."""
    # Add vector
    vector = np.random.randn(128).astype(np.float32)
    hot_index.add_vector(42, vector, metadata={"status": "active"})

    # Search immediately (before any flush)
    query = vector + np.random.randn(128).astype(np.float32) * 0.1  # Slightly different
    results = hot_index.search(query, k=10)

    # Should find the vector we just added
    found = any(vid == 42 for vid, _, _ in results)
    assert found, "Newly added vector should be immediately searchable"


def test_hot_index_update_existing(hot_index):
    """Test updating an existing vector."""
    vector1 = np.random.randn(128).astype(np.float32)
    hot_index.add_vector(1, vector1, metadata={"version": 1})

    # Update with new vector
    vector2 = np.random.randn(128).astype(np.float32)
    hot_index.add_vector(1, vector2, metadata={"version": 2})

    # Search should return updated vector
    query = vector2
    results = hot_index.search(query, k=5)
    found = next((vid, dist, meta) for vid, dist, meta in results if vid == 1)
    assert found is not None
    assert found[2]["version"] == 2


def test_hot_index_max_capacity(hot_index):
    """Test that hot index returns False when full."""
    hot_index.max_hot_vectors = 5

    # Fill to capacity
    for i in range(5):
        vector = np.random.randn(128).astype(np.float32)
        assert hot_index.add_vector(i, vector)

    # Next add should fail
    vector = np.random.randn(128).astype(np.float32)
    assert not hot_index.add_vector(99, vector)


def test_wal_flush(hot_index):
    """Test flushing WAL to object storage."""
    adapter = LocalObjectStorageAdapter()
    storage = Storage(adapter, namespace="test")

    # Add some vectors
    for i in range(10):
        vector = np.random.randn(128).astype(np.float32)
        hot_index.add_vector(i, vector, metadata={"batch": 1})

    # Flush WAL
    count = hot_index.flush_wal_to_storage(storage, "test_wal.json")
    assert count == 10

    # Verify WAL exists in storage
    wal_data = storage.get_chunk("test_wal.json")
    import json
    wal_entries = json.loads(wal_data.decode("utf-8"))
    assert len(wal_entries) == 10
    assert wal_entries[0]["vector_id"] == 0


def test_wal_append(hot_index):
    """Test that WAL appends to existing entries."""
    adapter = LocalObjectStorageAdapter()
    storage = Storage(adapter, namespace="test")

    # First batch
    for i in range(5):
        vector = np.random.randn(128).astype(np.float32)
        hot_index.add_vector(i, vector)
    hot_index.flush_wal_to_storage(storage, "append_wal.json")

    # Second batch
    for i in range(5, 10):
        vector = np.random.randn(128).astype(np.float32)
        hot_index.add_vector(i, vector)
    count = hot_index.flush_wal_to_storage(storage, "append_wal.json")

    # Verify both batches are in WAL
    wal_data = storage.get_chunk("append_wal.json")
    import json
    wal_entries = json.loads(wal_data.decode("utf-8"))
    assert len(wal_entries) == 10


def test_hot_index_metadata_filtering(hot_index):
    """Test metadata filtering in hot index search."""
    # Add vectors with different metadata
    for i in range(10):
        vector = np.random.randn(128).astype(np.float32)
        hot_index.add_vector(i, vector, metadata={"category": "A" if i < 5 else "B"})

    # Search with filter
    query = np.random.randn(128).astype(np.float32)
    results = hot_index.search(query, k=10, metadata_filter={"category": "A"})

    # All results should be category A
    for _, _, meta in results:
        assert meta.get("category") == "A"


def test_hot_index_clear_after_flush(hot_index):
    """Test clearing hot index after flush."""
    # Add vectors
    for i in range(10):
        vector = np.random.randn(128).astype(np.float32)
        hot_index.add_vector(i, vector)

    assert len(hot_index.hot_vectors) == 10

    # Get flush batch and clear
    batch = hot_index.get_flush_batch()
    assert len(batch) == 10
    hot_index.clear()

    assert len(hot_index.hot_vectors) == 0
    assert len(hot_index.vector_index) == 0

