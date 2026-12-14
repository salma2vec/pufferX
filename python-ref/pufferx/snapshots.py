"""Named roots for immutable snapshots; labels never overwrite an existing root."""
import re
from . import journal


def check_label(label):
    if not isinstance(label, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', label):
        raise ValueError('checkpoint label must be 1-80 safe letters, digits, dots, dashes or underscores')


def read_pins(storage):
    try:
        raw = storage.object_adapter.get(storage._make_key('pins.json'))
    except KeyError:
        return {}
    data = journal.decode(raw)
    if not isinstance(data, dict) or set(data) != {'version', 'pins'} or data['version'] != 1 or not isinstance(data['pins'], dict):
        raise ValueError('invalid snapshot pin registry')
    for label, pin in data['pins'].items():
        check_label(label)
        if not isinstance(pin, dict) or set(pin) != {'manifest_key', 'sha256', 'seq'}:
            raise ValueError('invalid snapshot pin')
        if not re.fullmatch(r'snapshots/[0-9a-f]{32}/manifest.json', pin['manifest_key']):
            raise ValueError('invalid pinned manifest key')
        if not re.fullmatch('[0-9a-f]{64}', pin['sha256']) or type(pin['seq']) is not int or pin['seq'] < 0:
            raise ValueError('invalid pinned manifest checksum or sequence')
    return data['pins']
