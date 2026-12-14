"""Immutable checksummed records with one atomic commit pointer.

Objects written before the pointer are orphans until committed. The adapter's
atomic put contract is required for the pointer; local storage additionally
fsyncs file data and its parent directory. This is not a distributed consensus log.
"""
import json
import re
from .io_formats import compute_checksum

HEAD_KEY = 'journal/head.json'


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def decode(raw):
    if len(raw) > 64 * 1024 * 1024:
        raise ValueError('journal object exceeds 64 MiB')
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate journal JSON key')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('nonfinite journal number')
    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def pointer(value):
    if not isinstance(value, dict) or set(value) != {'seq', 'key', 'sha256'}:
        raise ValueError('invalid journal pointer fields')
    if type(value['seq']) is not int or value['seq'] < 1:
        raise ValueError('invalid journal sequence')
    if not isinstance(value['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', value['sha256']):
        raise ValueError('invalid journal checksum')
    if value['key'] != f"journal/{value['seq']:020d}-{value['sha256']}.json":
        raise ValueError('invalid journal record key')
    return dict(value)


def read_head(storage):
    try:
        raw = storage.object_adapter.get(storage._make_key(HEAD_KEY))
    except KeyError:
        return None
    head = decode(raw)
    if not isinstance(head, dict) or set(head) != {'version', 'config', 'pointer'} or head['version'] != 2:
        raise ValueError('invalid journal head')
    pointer(head['pointer'])
    return head


def publish(storage, entries, previous, config):
    previous = None if previous is None else pointer(previous)
    for entry in entries:
        if type(entry.get('seq')) is not int or entry['seq'] < 1:
            raise ValueError('invalid entry sequence')
        if previous is not None and entry['seq'] != previous['seq'] + 1:
            raise ValueError('journal publication sequence gap')
        raw = encode({'version': 2, 'seq': entry['seq'], 'previous': previous, 'entry': entry})
        digest = compute_checksum(raw)
        key = f"journal/{entry['seq']:020d}-{digest}.json"
        storage.put_chunk(key, raw, 'wal_record')
        previous = {'seq': entry['seq'], 'key': key, 'sha256': digest}
    if previous is None:
        raise ValueError('cannot publish an empty journal')
    storage.put_chunk(HEAD_KEY, encode({'version': 2, 'config': config, 'pointer': previous}), 'wal_head')
    return previous


def replay(storage, head, snapshot_seq=0, anchor=None):
    current = pointer(head['pointer'])
    if current['seq'] < snapshot_seq:
        raise ValueError('journal head precedes snapshot')
    entries, keys = [], []
    while current['seq'] > snapshot_seq:
        raw = storage.object_adapter.get(storage._make_key(current['key']))
        if compute_checksum(raw) != current['sha256']:
            raise ValueError('journal checksum mismatch')
        record = decode(raw)
        if not isinstance(record, dict) or set(record) != {'version', 'seq', 'previous', 'entry'}:
            raise ValueError('invalid journal record fields')
        if record['version'] != 2 or record['seq'] != current['seq'] or record['entry'].get('seq') != current['seq']:
            raise ValueError('journal sequence mismatch')
        entries.append(record['entry']); keys.append(current['key'])
        previous = record['previous']
        if previous is None:
            if current['seq'] != snapshot_seq + 1 or anchor is not None:
                raise ValueError('journal chain terminated before snapshot anchor')
            current = None
            break
        previous = pointer(previous)
        if previous['seq'] != current['seq'] - 1:
            raise ValueError('journal sequence gap')
        current = previous
    if anchor is not None and current != anchor:
        raise ValueError('journal snapshot anchor mismatch')
    return list(reversed(entries)), keys
