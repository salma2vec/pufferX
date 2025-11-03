"""object storage adapter + local cache"""

import hashlib
import time
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
import json
import tempfile
import shutil

from .io_formats import Manifest, compute_checksum


class ObjectStorageAdapter(ABC):
    """s3-compatible storage interface"""

    @abstractmethod
    def put(self, key: str, data: bytes) -> str:
        """upload data, returns checksum"""

    @abstractmethod
    def get(self, key: str, range_start: Optional[int] = None, range_end: Optional[int] = None) -> bytes:
        """download data, supports range requests"""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """check if object exists"""

    @abstractmethod
    def list_keys(self, prefix: str) -> List[str]:
        """list keys with prefix"""


class LocalObjectStorageAdapter(ObjectStorageAdapter):
    """local filesystem adapter for dev/test"""

    def __init__(self, base_path: Optional[str] = None):
        if base_path is None:
            self.base_path = Path(tempfile.mkdtemp(prefix="turbopuffer_storage_"))
        else:
            self.base_path = Path(base_path)
            self.base_path.mkdir(parents=True, exist_ok=True)
        self._objects: Dict[str, bytes] = {}

    def put(self, key: str, data: bytes) -> str:
        if not key:
            raise ValueError("Key cannot be empty")
        if not isinstance(data, bytes):
            raise TypeError("Data must be bytes")

        checksum = compute_checksum(data)
        file_path = self.base_path / key

        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise OSError(f"Failed to create directory for {key}: {e}") from e

        try:
            file_path.write_bytes(data)
        except OSError as e:
            raise OSError(f"Failed to write {key}: {e}") from e

        self._objects[key] = data
        return checksum

    def get(self, key: str, range_start: Optional[int] = None, range_end: Optional[int] = None) -> bytes:
        if not key:
            raise ValueError("Key cannot be empty")

        if key not in self._objects:
            file_path = self.base_path / key
            if not file_path.exists():
                raise KeyError(f"Object not found: {key}")
            try:
                data = file_path.read_bytes()
            except OSError as e:
                raise OSError(f"Failed to read {key}: {e}") from e
            self._objects[key] = data
        else:
            data = self._objects[key]

        if range_start is not None or range_end is not None:
            start = max(0, range_start) if range_start is not None else 0
            end = min(len(data), range_end) if range_end is not None else len(data)

            if start >= end or start >= len(data):
                return b""

            return data[start:end]
        return data

    def exists(self, key: str) -> bool:
        if key in self._objects:
            return True
        file_path = self.base_path / key
        return file_path.exists()

    def list_keys(self, prefix: str) -> List[str]:
        if prefix:
            return [k for k in self._objects.keys() if k.startswith(prefix)]
        return list(self._objects.keys())


class LocalCache:
    """lru/fifo cache with size limit"""

    def __init__(self, max_size_bytes: int = 1024 * 1024 * 1024, eviction_policy: str = "lru"):
        if max_size_bytes <= 0:
            raise ValueError(f"max_size_bytes must be > 0, got {max_size_bytes}")
        if eviction_policy not in ("lru", "fifo"):
            raise ValueError(f"eviction_policy must be 'lru' or 'fifo', got {eviction_policy}")

        self.max_size_bytes = max_size_bytes
        self.eviction_policy = eviction_policy
        self._cache: Dict[str, bytes] = {}
        self._access_times: Dict[str, float] = {}
        self._current_size = 0

    def get(self, key: str) -> Optional[bytes]:
        if key in self._cache:
            self._access_times[key] = time.time()
            return self._cache[key]
        return None

    def put(self, key: str, data: bytes) -> bool:
        if not key:
            raise ValueError("Key cannot be empty")
        if not isinstance(data, bytes):
            raise TypeError("Data must be bytes")

        data_size = len(data)
        if data_size > self.max_size_bytes:
            return False

        # evict until we have room
        max_evictions = len(self._cache)
        evictions = 0
        while self._current_size + data_size > self.max_size_bytes and self._cache and evictions < max_evictions:
            self._evict_one()
            evictions += 1

        if self._current_size + data_size > self.max_size_bytes:
            return False

        if key in self._cache:
            self._current_size -= len(self._cache[key])

        self._cache[key] = data
        self._access_times[key] = time.time()
        self._current_size += data_size
        return True

    def _evict_one(self) -> None:
        if not self._cache:
            return

        # find least recently used
        evict_key = min(self._access_times.items(), key=lambda x: x[1])[0]

        evicted_data = self._cache.pop(evict_key)
        self._access_times.pop(evict_key, None)
        self._current_size -= len(evicted_data)

        if self._current_size < 0:
            self._current_size = 0

    def invalidate(self, key: str):
        if key in self._cache:
            self._current_size -= len(self._cache[key])
            del self._cache[key]
            self._access_times.pop(key, None)

    def clear(self):
        self._cache.clear()
        self._access_times.clear()
        self._current_size = 0

    def get_stats(self) -> Dict[str, Any]:
        return {
            "size_bytes": self._current_size,
            "max_size_bytes": self.max_size_bytes,
            "num_items": len(self._cache),
            "utilization": self._current_size / self.max_size_bytes if self.max_size_bytes > 0 else 0.0,
        }


class Storage:
    """unified storage: object store + cache"""

    def __init__(
        self,
        object_adapter: ObjectStorageAdapter,
        cache: Optional[LocalCache] = None,
        namespace: str = "default",
    ):
        if not namespace or not isinstance(namespace, str):
            raise ValueError(f"Invalid namespace: {namespace}")
        if "/" in namespace or "\\" in namespace:
            raise ValueError(f"Namespace cannot contain path separators: {namespace}")

        self.object_adapter = object_adapter
        self.cache = cache or LocalCache()
        self.namespace = namespace
        self._manifest_cache: Optional[Manifest] = None

    def _make_key(self, key: str) -> str:
        return f"{self.namespace}/{key}"

    def _manifest_key(self) -> str:
        return self._make_key("manifest.json")

    def put_chunk(self, chunk_key: str, data: bytes, chunk_type: str) -> str:
        if not chunk_key:
            raise ValueError("chunk_key cannot be empty")
        if not isinstance(data, bytes):
            raise TypeError("data must be bytes")

        key = self._make_key(chunk_key)
        checksum = self.object_adapter.put(key, data)
        self.cache.put(key, data)
        return checksum

    def get_chunk(
        self, chunk_key: str, range_start: Optional[int] = None, range_end: Optional[int] = None
    ) -> bytes:
        if not chunk_key:
            raise ValueError("chunk_key cannot be empty")

        key = self._make_key(chunk_key)

        cached = self.cache.get(key)
        if cached is not None:
            if range_start is not None or range_end is not None:
                start = max(0, range_start) if range_start is not None else 0
                end = min(len(cached), range_end) if range_end is not None else len(cached)
                if start >= end:
                    return b""
                return cached[start:end]
            return cached

        try:
            data = self.object_adapter.get(key, range_start=range_start, range_end=range_end)
        except KeyError:
            raise KeyError(f"Chunk not found: {chunk_key}")
        except OSError as e:
            raise OSError(f"Failed to read chunk {chunk_key}: {e}") from e

        # cache full chunk for future use
        if range_start is None and range_end is None:
            self.cache.put(key, data)

        return data

    def get_manifest(self) -> Optional[Manifest]:
        manifest_key = self._manifest_key()

        if self._manifest_cache is not None:
            return self._manifest_cache

        cached_manifest_data = self.cache.get(manifest_key)
        if cached_manifest_data:
            try:
                manifest = Manifest.from_json(cached_manifest_data.decode("utf-8"))
                self._manifest_cache = manifest
                return manifest
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                self.cache.invalidate(manifest_key)

        if not self.object_adapter.exists(manifest_key):
            return None

        try:
            manifest_data = self.object_adapter.get(manifest_key)
            manifest = Manifest.from_json(manifest_data.decode("utf-8"))
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            raise ValueError(f"Corrupted manifest at {manifest_key}: {e}") from e

        self._manifest_cache = manifest
        self.cache.put(manifest_key, manifest_data)
        return manifest

    def put_manifest(self, manifest: Manifest) -> str:
        if not isinstance(manifest, Manifest):
            raise TypeError("manifest must be Manifest instance")
        if manifest.namespace != self.namespace:
            raise ValueError(
                f"Manifest namespace {manifest.namespace} != storage namespace {self.namespace}"
            )

        manifest_key = self._manifest_key()
        manifest_data = manifest.to_json().encode("utf-8")

        checksum = self.object_adapter.put(manifest_key, manifest_data)

        self.cache.put(manifest_key, manifest_data)
        self._manifest_cache = manifest

        return checksum

    def prefetch_range(self, chunk_key: str, num_adjacent_chunks: int = 3):
        """placeholder for adaptive prefetching"""
        pass
