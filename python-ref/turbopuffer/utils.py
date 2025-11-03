"""rng, distance funcs, metrics"""

import numpy as np
from typing import Optional


def seeded_rng(seed: Optional[int] = None) -> np.random.Generator:
    """create seeded rng for determinism"""
    return np.random.default_rng(seed)


def l2_distance(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """euclidean distance"""
    if vec1.shape != vec2.shape:
        raise ValueError(f"Vector shapes must match: {vec1.shape} != {vec2.shape}")
    if vec1.ndim != 1:
        raise ValueError(f"Vectors must be 1D, got shape {vec1.shape}")

    return float(np.linalg.norm(vec1 - vec2))


def cosine_distance(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """cosine distance = 1 - similarity"""
    if vec1.shape != vec2.shape:
        raise ValueError(f"Vector shapes must match: {vec1.shape} != {vec2.shape}")
    if vec1.ndim != 1:
        raise ValueError(f"Vectors must be 1D, got shape {vec1.shape}")

    dot = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 1.0

    similarity = dot / (norm1 * norm2)
    similarity = max(-1.0, min(1.0, similarity))  # clamp for fp errors

    return float(1.0 - similarity)


def inner_product(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """dot product (higher = more similar)"""
    if vec1.shape != vec2.shape:
        raise ValueError(f"Vector shapes must match: {vec1.shape} != {vec2.shape}")
    if vec1.ndim != 1:
        raise ValueError(f"Vectors must be 1D, got shape {vec1.shape}")

    return float(np.dot(vec1, vec2))


class Metrics:
    """simple metrics collector"""

    def __init__(self):
        self.counters: dict[str, int] = {}
        self.timers: dict[str, list[float]] = {}

    def increment(self, name: str, value: int = 1) -> None:
        if not isinstance(name, str):
            raise TypeError(f"Counter name must be string, got {type(name)}")
        if not isinstance(value, (int, float)):
            raise TypeError(f"Counter value must be numeric, got {type(value)}")

        self.counters[name] = self.counters.get(name, 0) + int(value)

    def time(self, name: str, seconds: float) -> None:
        if not isinstance(name, str):
            raise TypeError(f"Timer name must be string, got {type(name)}")
        if not isinstance(seconds, (int, float)):
            raise TypeError(f"Time must be numeric, got {type(seconds)}")
        if seconds < 0:
            raise ValueError(f"Time must be >= 0, got {seconds}")

        if name not in self.timers:
            self.timers[name] = []
        self.timers[name].append(float(seconds))

    def get_stats(self) -> dict:
        stats: dict = {"counters": self.counters.copy()}

        for name, times in self.timers.items():
            if not times:
                stats[name] = {
                    "count": 0,
                    "sum": 0.0,
                    "mean": 0.0,
                    "min": 0.0,
                    "max": 0.0,
                }
            else:
                stats[name] = {
                    "count": len(times),
                    "sum": sum(times),
                    "mean": sum(times) / len(times),
                    "min": min(times),
                    "max": max(times),
                }

        return stats

    def reset(self) -> None:
        self.counters.clear()
        self.timers.clear()
