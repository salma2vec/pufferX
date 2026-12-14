"""chunk headers, manifests, vector serialization"""

import json
import hashlib
from typing import Dict, List, Any, Optional, Tuple
import numpy as np

CHUNK_HEADER_MAGIC = b"TPUF01"
CHUNK_HEADER_VERSION = 1
HEADER_LENGTH_BYTES = 4
SHAPE_SIZE_BYTES = 2 * 8  # 2 int64s


class ChunkHeader:
    """versioned chunk header with metadata"""

    VERSION = CHUNK_HEADER_VERSION
    MAGIC = CHUNK_HEADER_MAGIC

    def __init__(self, chunk_type: str, metadata: Dict[str, Any]):
        if not isinstance(chunk_type, str):
            raise TypeError(f"chunk_type must be string, got {type(chunk_type)}")
        if not chunk_type:
            raise ValueError("chunk_type cannot be empty")
        if not isinstance(metadata, dict):
            raise TypeError(f"metadata must be dict, got {type(metadata)}")

        self.chunk_type = chunk_type
        self.metadata = metadata.copy()

    def to_bytes(self) -> bytes:
        header_dict = {
            "version": self.VERSION,
            "chunk_type": self.chunk_type,
            "metadata": self.metadata,
        }

        try:
            header_json = json.dumps(header_dict, sort_keys=True).encode("utf-8")
        except (TypeError, ValueError) as e:
            raise ValueError(f"Metadata not JSON-serializable: {e}") from e

        header_len = len(header_json)
        if header_len > 2**32 - 1:
            raise ValueError(f"Header too large: {header_len} bytes (max 4GB)")

        header_len_bytes = header_len.to_bytes(HEADER_LENGTH_BYTES, byteorder="big")
        return self.MAGIC + header_len_bytes + header_json

    @classmethod
    def from_bytes(cls, data: bytes) -> Tuple["ChunkHeader", int]:
        if not isinstance(data, bytes):
            raise TypeError(f"data must be bytes, got {type(data)}")

        min_header_size = len(cls.MAGIC) + HEADER_LENGTH_BYTES
        if len(data) < min_header_size:
            raise ValueError(
                f"Data too short for header: {len(data)} < {min_header_size} bytes"
            )

        if data[: len(cls.MAGIC)] != cls.MAGIC:
            raise ValueError(
                f"Invalid magic bytes: expected {cls.MAGIC.hex()}, "
                f"got {data[:len(cls.MAGIC)].hex()}"
            )

        header_len = int.from_bytes(
            data[len(cls.MAGIC) : len(cls.MAGIC) + HEADER_LENGTH_BYTES],
            byteorder="big",
        )

        total_header_size = len(cls.MAGIC) + HEADER_LENGTH_BYTES + header_len
        if len(data) < total_header_size:
            raise ValueError(
                f"Incomplete header: need {total_header_size} bytes, got {len(data)}"
            )

        header_json = data[
            len(cls.MAGIC) + HEADER_LENGTH_BYTES : total_header_size
        ]
        try:
            header_dict = json.loads(header_json.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(f"Invalid header JSON: {e}") from e

        if "chunk_type" not in header_dict:
            raise ValueError("Missing 'chunk_type' in header")
        if "metadata" not in header_dict:
            raise ValueError("Missing 'metadata' in header")

        if header_dict.get("version") != cls.VERSION:
            raise ValueError("Unsupported chunk header version")
        header = cls(header_dict["chunk_type"], header_dict["metadata"])
        return header, total_header_size


class Manifest:
    """namespace manifest tracking chunks"""

    CURRENT_VERSION = 1

    def __init__(self, namespace: str, chunks: List[Dict[str, Any]], version: int = CURRENT_VERSION):
        if not namespace or not isinstance(namespace, str):
            raise ValueError(f"Invalid namespace: {namespace}")
        if not isinstance(chunks, list):
            raise TypeError(f"chunks must be list, got {type(chunks)}")
        if version < 1:
            raise ValueError(f"version must be >= 1, got {version}")

        self.namespace = namespace
        self.chunks = chunks
        self.version = version

    def compute_checksum(self) -> str:
        manifest_str = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(manifest_str).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "namespace": self.namespace,
            "version": self.version,
            "chunks": self.chunks.copy(),
        }

    def to_json(self) -> str:
        try:
            return json.dumps(self.to_dict(), indent=2, sort_keys=True)
        except (TypeError, ValueError) as e:
            raise ValueError(f"Manifest not JSON-serializable: {e}") from e

    @classmethod
    def from_json(cls, json_str: str) -> "Manifest":
        if not isinstance(json_str, str):
            raise TypeError(f"json_str must be string, got {type(json_str)}")

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON: {e}") from e

        if not isinstance(data, dict):
            raise ValueError(f"Expected dict, got {type(data)}")
        if "namespace" not in data:
            raise ValueError("Missing 'namespace' field")
        if "chunks" not in data:
            raise ValueError("Missing 'chunks' field")

        return cls(
            namespace=data["namespace"],
            chunks=data["chunks"],
            version=data.get("version", cls.CURRENT_VERSION),
        )

    def add_chunk(self, key: str, checksum: str, size: int, chunk_type: str) -> None:
        if not key or not isinstance(key, str):
            raise ValueError(f"Invalid chunk key: {key}")
        if not checksum or not isinstance(checksum, str):
            raise ValueError(f"Invalid checksum: {checksum}")
        if not isinstance(size, int) or size <= 0:
            raise ValueError(f"Size must be positive integer, got {size}")
        if not chunk_type or not isinstance(chunk_type, str):
            raise ValueError(f"Invalid chunk_type: {chunk_type}")

        self.chunks.append({
            "key": key,
            "checksum": checksum,
            "size": size,
            "type": chunk_type,
        })

    def find_chunks_by_type(self, chunk_type: str) -> List[Dict[str, Any]]:
        if not isinstance(chunk_type, str):
            raise TypeError(f"chunk_type must be string, got {type(chunk_type)}")

        return [c for c in self.chunks if c.get("type") == chunk_type]

    def get_total_size(self) -> int:
        return sum(c.get("size", 0) for c in self.chunks)

    # helpers for v2-style tracking (optional)
    def add_ivf_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        for c in chunks:
            if c.get("type") in ("centroids", "ivf_list", "ivf_ids"):
                self.add_chunk(c["key"], c.get("checksum", "unknown"), int(c.get("size", 1)), c["type"])

    def add_bm25_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        for c in chunks:
            if c.get("type") == "bm25_postings":
                self.add_chunk(c["key"], c.get("checksum", "unknown"), int(c.get("size", 1)), c["type"])

    def add_wal_segment(self, key: str, size: int, checksum: str = "") -> None:
        self.add_chunk(key, checksum or "unknown", int(size if size > 0 else 1), "wal")


def compute_checksum(data: bytes) -> str:
    """sha256 checksum"""
    if not isinstance(data, bytes):
        raise TypeError(f"data must be bytes, got {type(data)}")

    return hashlib.sha256(data).hexdigest()


def serialize_vectors(vectors: np.ndarray, dtype: np.dtype = np.float32) -> bytes:
    """serialize vectors: shape + data"""
    if vectors.ndim != 2:
        raise ValueError(f"vectors must be 2D array, got {vectors.ndim}D")
    if vectors.size == 0:
        raise ValueError("Cannot serialize empty array")

    vectors_converted = vectors.astype(dtype, copy=False)
    shape_bytes = np.array(vectors_converted.shape, dtype=np.int64).tobytes()
    data_bytes = vectors_converted.tobytes()

    return shape_bytes + data_bytes


def deserialize_vectors(data: bytes, dtype: np.dtype = np.float32) -> np.ndarray:
    """deserialize vectors from bytes"""
    if not isinstance(data, bytes):
        raise TypeError(f"data must be bytes, got {type(data)}")
    if len(data) < SHAPE_SIZE_BYTES:
        raise ValueError(
            f"Data too short for shape: {len(data)} < {SHAPE_SIZE_BYTES} bytes"
        )

    shape = tuple(np.frombuffer(data[:SHAPE_SIZE_BYTES], dtype=np.int64))
    if len(shape) != 2:
        raise ValueError(f"Expected 2D shape, got {len(shape)} dimensions")
    if any(s <= 0 for s in shape):
        raise ValueError(f"Invalid shape (must be positive): {shape}")

    itemsize = dtype().itemsize
    vectors_size = int(np.prod(shape)) * itemsize
    expected_size = SHAPE_SIZE_BYTES + vectors_size

    if len(data) != expected_size:
        raise ValueError(
            f"Incomplete vector data: need {expected_size} bytes, got {len(data)}"
        )

    vectors = np.frombuffer(
        data[SHAPE_SIZE_BYTES : SHAPE_SIZE_BYTES + vectors_size], dtype=dtype
    ).reshape(shape)

    return vectors
