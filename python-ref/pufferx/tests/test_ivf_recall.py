"""Tests for IVF index recall vs brute-force."""

import numpy as np
import pytest
from pufferx.ivf_index import IVFIndex
from pufferx.utils import l2_distance


def brute_force_search(query: np.ndarray, vectors: np.ndarray, k: int = 10) -> list:
    """Brute-force search for comparison."""
    distances = [l2_distance(query, vec) for vec in vectors]
    indices = np.argsort(distances)[:k]
    return [(int(idx), distances[idx]) for idx in indices]


@pytest.fixture
def synthetic_dataset():
    """Generate deterministic synthetic dataset."""
    seed = 42
    rng = np.random.default_rng(seed)
    n_vectors = 1000
    dimension = 128
    vectors = rng.normal(0, 1, size=(n_vectors, dimension)).astype(np.float32)
    return vectors


def test_ivf_training(synthetic_dataset):
    """Test that IVF index can be trained."""
    vectors = synthetic_dataset
    index = IVFIndex(dimension=vectors.shape[1], nlist=16, seed=42)
    index.train(vectors, n_iter=10)
    assert index.centroids is not None
    assert index.centroids.shape == (16, vectors.shape[1])


def test_ivf_add_vectors(synthetic_dataset):
    """Test adding vectors to trained index."""
    vectors = synthetic_dataset
    index = IVFIndex(dimension=vectors.shape[1], nlist=16, seed=42)
    index.train(vectors[:800], n_iter=10)
    index.add_vectors(list(range(800)), vectors[:800])

    # Add remaining vectors
    vector_ids = list(range(800, 1000))
    index.add_vectors(vector_ids, vectors[800:])

    # Check that vectors were assigned
    total_assigned = sum(len(lst) for lst in index.inverted_lists.values())
    assert total_assigned == 1000


def test_ivf_recall_against_brute_force(synthetic_dataset):
    """Test that IVF search has reasonable recall vs brute-force."""
    vectors = synthetic_dataset
    index = IVFIndex(dimension=vectors.shape[1], nlist=16, seed=42)
    index.train(vectors, n_iter=10)
    index.add_vectors(list(range(len(vectors))), vectors)

    # Test with multiple queries
    seed = 42
    rng = np.random.default_rng(seed)
    queries = rng.normal(0, 1, size=(5, vectors.shape[1])).astype(np.float32)

    recall_at_10 = []
    for query in queries:
        # Brute force
        brute_results = brute_force_search(query, vectors, k=10)
        brute_ids = {vid for vid, _ in brute_results}

        # IVF search
        ivf_results = index.search(query, k=10, nprobe=8)
        ivf_ids = {vid for vid, _, _ in ivf_results}

        # Compute recall
        recall = len(brute_ids & ivf_ids) / len(brute_ids)
        recall_at_10.append(recall)

    # Average recall should be > 0.7 with nprobe=8
    avg_recall = sum(recall_at_10) / len(recall_at_10)
    assert avg_recall > 0.7, f"Average recall {avg_recall} too low"


def test_ivf_deterministic(synthetic_dataset):
    """Test that same seed produces same results."""
    vectors = synthetic_dataset
    seed = 42

    index1 = IVFIndex(dimension=vectors.shape[1], nlist=16, seed=seed)
    index1.train(vectors, n_iter=10)

    index2 = IVFIndex(dimension=vectors.shape[1], nlist=16, seed=seed)
    index2.train(vectors, n_iter=10)

    # Centroids should be identical
    np.testing.assert_array_almost_equal(index1.centroids, index2.centroids)


def test_ivf_metadata_filtering(synthetic_dataset):
    """Test metadata filtering in search."""
    vectors = synthetic_dataset
    index = IVFIndex(dimension=vectors.shape[1], nlist=16, seed=42)
    index.train(vectors, n_iter=10)

    # Add vectors with metadata
    metadata = [{"category": "A" if i < 500 else "B"} for i in range(1000)]
    index.add_vectors(list(range(1000)), vectors, metadata=metadata)

    # Search with filter
    query = vectors[100]  # Should match category A
    results = index.search(query, k=10, metadata_filter={"category": "A"})

    # All results should have category A
    assert len(results) > 0
    for _, _, meta in results:
        assert meta.get("category") == "A"

