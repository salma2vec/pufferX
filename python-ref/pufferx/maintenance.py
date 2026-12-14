"""Reachability-based local garbage collection with generation-bound dry runs."""
import re
from .io_formats import Manifest, compute_checksum
from .locking import generation
from .snapshots import read_pins
from . import journal


def plan_gc(namespace):
    storage = namespace.storage
    adapter = storage.object_adapter
    keep = set()
    def retain_manifest(raw, key=None):
        manifest = Manifest.from_json(raw.decode())
        if manifest.namespace != namespace.name or manifest.version != 1:
            raise ValueError('invalid GC root manifest')
        if key:
            keep.add(key)
        keys = [chunk['key'] for chunk in manifest.chunks]
        if len(keys) != len(set(keys)):
            raise ValueError('duplicate snapshot chunk keys')
        for chunk in manifest.chunks:
            if not chunk['key'].startswith('snapshots/'):
                raise ValueError('unexpected chunk outside immutable snapshots')
            content = adapter.get(storage._make_key(chunk['key']))
            if len(content) != chunk['size'] or compute_checksum(content) != chunk['checksum']:
                raise ValueError('cannot collect around a corrupt snapshot root')
            keep.add(chunk['key'])
        states = manifest.find_chunks_by_type('namespace_state')
        if len(states) != 1:
            raise ValueError('missing snapshot state')
        state = journal.decode(adapter.get(storage._make_key(states[0]['key'])))
        if state.get('snapshot_key'):
            immutable = adapter.get(storage._make_key(state['snapshot_key']))
            if immutable != raw:
                raise ValueError('current and immutable snapshot manifest differ')
            keep.add(state['snapshot_key'])
        return state
    try:
        current = adapter.get(storage._make_key('manifest.json'))
    except KeyError:
        current = None
    state = retain_manifest(current, 'manifest.json') if current else {'last_seq': 0, 'wal_anchor': None}
    for pin in read_pins(storage).values():
        raw = adapter.get(storage._make_key(pin['manifest_key']))
        if compute_checksum(raw) != pin['sha256']:
            raise ValueError('cannot collect around a corrupt pin')
        retain_manifest(raw, pin['manifest_key'])
    head = journal.read_head(storage)
    if head is not None:
        _, keys = journal.replay(storage, head, state['last_seq'], state.get('wal_anchor'))
        keep.update(keys)
    candidates = []
    prefix = namespace.name + '/'
    for full in adapter.list_keys(prefix):
        key = full[len(prefix):]
        managed = re.fullmatch(r'snapshots/[0-9a-f]{32}/.+', key) or re.fullmatch(r'journal/[0-9]{20}-[0-9a-f]{64}\.json', key)
        if managed and key not in keep:
            raw = adapter.get(full)
            candidates.append({'key': key, 'sha256': compute_checksum(raw), 'size': len(raw)})
    return {'version': 1, 'namespace': namespace.name, 'generation': generation(storage),
            'candidates': sorted(candidates, key=lambda row: row['key']), 'retained': sorted(keep),
            'reclaimable_bytes': sum(row['size'] for row in candidates)}


def apply_gc(namespace, plan):
    current = plan_gc(namespace)
    if plan != current:
        raise ValueError('GC plan changed; generate and inspect a new plan')
    adapter = namespace.storage.object_adapter
    if not hasattr(adapter, 'delete'):
        raise ValueError('adapter has no delete support')
    for item in plan['candidates']:
        full = namespace.storage._make_key(item['key'])
        adapter.delete(full)
        namespace.storage.cache.invalidate(full)
    return {'deleted_objects': len(plan['candidates']), 'deleted_bytes': plan['reclaimable_bytes']}
