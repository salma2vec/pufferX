"""S3-compatible storage adapter using boto3 (optional dependency)."""

from typing import Optional, List

try:
    import boto3  # type: ignore
    from botocore.exceptions import ClientError  # type: ignore
except Exception:  # pragma: no cover
    boto3 = None
    ClientError = Exception

from .storage import ObjectStorageAdapter


class S3ObjectStorageAdapter(ObjectStorageAdapter):
    """S3-compatible adapter. Requires boto3 and configured credentials.

    Keys are stored under a single bucket; keys map directly to S3 object keys.
    """

    def __init__(self, bucket: str, region_name: Optional[str] = None, endpoint_url: Optional[str] = None):
        if boto3 is None:
            raise ImportError("boto3 is required for S3ObjectStorageAdapter")
        if not bucket:
            raise ValueError("bucket cannot be empty")
        self.bucket = bucket
        self.s3 = boto3.client("s3", region_name=region_name, endpoint_url=endpoint_url)
        # ensure bucket exists (idempotent)
        try:
            self.s3.head_bucket(Bucket=bucket)
        except ClientError:
            # attempt to create bucket if not present (region aware)
            params = {"Bucket": bucket}
            if region_name:
                params["CreateBucketConfiguration"] = {"LocationConstraint": region_name}
            self.s3.create_bucket(**params)

    def put(self, key: str, data: bytes) -> str:
        if not key:
            raise ValueError("Key cannot be empty")
        if not isinstance(data, bytes):
            raise TypeError("Data must be bytes")
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)
        # S3 doesn't return checksum by default; compute locally
        import hashlib
        return hashlib.sha256(data).hexdigest()

    def get(self, key: str, range_start: Optional[int] = None, range_end: Optional[int] = None) -> bytes:
        if not key:
            raise ValueError("Key cannot be empty")
        try:
            kwargs = {"Bucket": self.bucket, "Key": key}
            if range_start is not None or range_end is not None:
                start = range_start if range_start is not None else 0
                end = range_end - 1 if range_end is not None else ""
                kwargs["Range"] = f"bytes={start}-{end}"
            resp = self.s3.get_object(**kwargs)
            return resp["Body"].read()
        except ClientError as e:
            code = getattr(e, "response", {}).get("Error", {}).get("Code")
            if code in ("NoSuchKey", "404"):
                raise KeyError(f"Object not found: {key}")
            raise

    def exists(self, key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False

    def list_keys(self, prefix: str) -> List[str]:
        keys: List[str] = []
        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix or ""):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        return keys


