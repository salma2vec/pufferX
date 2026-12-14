"""object storage adapter + local cache"""

import hashlib
import time
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
import json
import tempfile
import shutil
import os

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
    """Filesystem objects with atomic replacement and fresh disk reads."""

    def __init__(self, base_path: Optional[str] = None):
        self.base_path = Path(base_path) if base_path is not None else Path(tempfile.mkdtemp(prefix="pufferx_storage_"))
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.base_path = self.base_path.resolve()

    def _path(self, key):
        if not isinstance(key, str) or not key or "\\" in key:
            raise ValueError("Object keys must be nonempty relative paths")
        path = Path(key)
        if path.is_absolute() or any(part in (".", "..") for part in key.split("/")):
            raise ValueError("Object key escapes its namespace")
        result = (self.base_path / path).resolve()
        if self.base_path not in result.parents:
            raise ValueError("Object key escapes its storage root")
        return result

    def put(self, key: str, data: bytes) -> str:
        if not isinstance(data, bytes):
            raise TypeError("Data must be bytes")
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".pufferx-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            # Persist the directory entry on platforms that support directory fsync.
            if hasattr(os, "O_DIRECTORY"):
                directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return compute_checksum(data)

    def get(self, key: str, range_start=None, range_end=None) -> bytes:
        path = self._path(key)
        try:
            data = path.read_bytes()
        except FileNotFoundError as error:
            raise KeyError(f"Object not found: {key}") from error
        start = max(0, range_start) if range_start is not None else 0
        end = max(0, range_end) if range_end is not None else len(data)
        return data[start:end]

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def list_keys(self, prefix: str) -> List[str]:
        return sorted(str(path.relative_to(self.base_path)).replace(os.sep, "/")
                      for path in self.base_path.rglob("*") if path.is_file()
                      and not path.name.startswith(".pufferx-")
                      and str(path.relative_to(self.base_path)).replace(os.sep, "/").startswith(prefix))

    def delete(self, key):
        path = self._path(key)
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        if hasattr(os, "O_DIRECTORY"):
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        return True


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
            if self.eviction_policy == "lru":
                self._access_times[key] = time.monotonic_ns()
            return self._cache[key]
        return None

    def put(self, key: str, data: bytes) -> bool:
        if not key:
            raise ValueError("Key cannot be empty")
        if not isinstance(data, bytes):
            raise TypeError("Data must be bytes")

        data_size = len(data)
        # Invalidate the previous value even if its replacement cannot be cached.
        self.invalidate(key)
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
        self._access_times[key] = time.monotonic_ns()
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
        if "/" in namespace or "\\" in namespace or namespace in (".", ".."):
            raise ValueError(f"Namespace cannot contain path separators: {namespace}")

        self.object_adapter = object_adapter
        self.cache = cache or LocalCache()
        self.namespace = namespace
        self._manifest_cache: Optional[Manifest] = None

    def _make_key(self, key: str) -> str:
        if not isinstance(key, str) or not key or key.startswith("/") or "\\" in key or any(part in (".", "..", "") for part in key.split("/")):
            raise ValueError("Chunk keys must be relative paths without empty, dot or parent components")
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
        """Read the requested chunk and its next siblings in lexical key order."""
        if not isinstance(num_adjacent_chunks, int) or num_adjacent_chunks < 0:
            raise ValueError("num_adjacent_chunks must be nonnegative")
        full_key = self._make_key(chunk_key)
        prefix = full_key.rsplit("/", 1)[0] + "/"
        keys = self.object_adapter.list_keys(prefix)
        if full_key not in keys:
            raise KeyError(chunk_key)
        start = keys.index(full_key)
        selected = keys[start:start + num_adjacent_chunks + 1]
        for key in selected:
            self.get_chunk(key[len(self.namespace) + 1:])
        return selected
