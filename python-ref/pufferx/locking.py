"""Local advisory operation locks + generation fencing, not distributed locking."""
from contextlib import contextmanager
from functools import wraps
import hashlib
from .storage import LocalObjectStorageAdapter


class StaleWriterError(RuntimeError):
    pass


def generation(storage):
    digest = hashlib.sha256()
    for key in ['manifest.json', 'journal/head.json', 'wal.json', 'pins.json']:
        try:
            raw = storage.object_adapter.get(storage._make_key(key))
        except KeyError:
            raw = b''
        digest.update(key.encode() + b'\0' + hashlib.sha256(raw).digest())
    return digest.hexdigest()


@contextmanager
def storage_lock(storage):
    adapter = storage.object_adapter
    if not isinstance(adapter, LocalObjectStorageAdapter):
        # External adapters require a separately enforced single-writer lease.
        yield
        return
    try:
        import fcntl
    except ImportError as error:
        raise RuntimeError('local writer fencing requires POSIX fcntl') from error
    path = adapter._path(storage._make_key('.writer.lock'))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def writing(function):
    @wraps(function)
    def guarded(self, *args, **kwargs):
        with self._operation_lock:
            if self._write_depth:
                return function(self, *args, **kwargs)
            if getattr(self, '_read_only', False):
                raise RuntimeError('snapshot views are read-only')
            with storage_lock(self.storage):
                if generation(self.storage) != self._storage_token:
                    raise StaleWriterError('namespace changed on storage; reopen before writing')
                self._write_depth += 1
                try:
                    result = function(self, *args, **kwargs)
                finally:
                    self._write_depth -= 1
                # If a storage operation raised after publishing, leave the old
                # token in place. A retry must reopen and resolve the outcome.
                self._storage_token = generation(self.storage)
                return result
    return guarded


def reading(function):
    @wraps(function)
    def guarded(self, *args, **kwargs):
        with self._operation_lock:
            return function(self, *args, **kwargs)
    return guarded
