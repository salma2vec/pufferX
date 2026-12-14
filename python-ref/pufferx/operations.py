"""Operational JSON CLI. Legacy seeded demo commands remain in pufferx.cli."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from .core import Server
from .storage import LocalObjectStorageAdapter


def read_json(path):
    path = Path(path)
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError('input exceeds 32 MiB')
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON key')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('nonfinite JSON number')
    return json.loads(path.read_text(), object_pairs_hook=pairs, parse_constant=invalid)


def write_json(data, output=None):
    raw = json.dumps(data, indent=2, allow_nan=False) + '\n'
    if output is None:
        print(raw, end=''); return
    path = Path(output); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.')
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(json.dumps({'output': str(path)}))


def main(argv=None):
    parser = argparse.ArgumentParser(prog='pufferx-ops')
    parser.add_argument('--storage', default='.pufferx')
    parser.add_argument('--ns', default='demo')
    parser.add_argument('--dim', type=int)
    parser.add_argument('--seed', type=int, default=20261215)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ['transaction', 'report', 'checkpoint', 'snapshots', 'drop-checkpoint', 'compact', 'gc-plan', 'gc-apply', 'rebuild', 'health']:
        cmd = sub.add_parser(name); cmd.add_argument('--output')
        if name in {'transaction', 'report', 'gc-apply'}:
            cmd.add_argument('input')
        if name in {'checkpoint', 'drop-checkpoint'}:
            cmd.add_argument('label')
        if name == 'report':
            cmd.add_argument('--snapshot')
        if name == 'rebuild':
            cmd.add_argument('--nlist', type=int); cmd.add_argument('--iterations', type=int, default=20)
    experiment = sub.add_parser('experiment'); experiment.add_argument('--output', required=True); experiment.add_argument('--steps', type=int, default=36)
    args = parser.parse_args(argv)
    try:
        if args.command == 'experiment':
            from .experiments import run_suite
            print(json.dumps(run_suite(args.output, seed=args.seed, steps=args.steps)))
            return 0
        if args.dim is None or args.dim < 1:
            raise ValueError('--dim must specify a positive namespace dimension')
        namespace = Server(LocalObjectStorageAdapter(args.storage)).get_namespace(args.ns, args.dim, seed=args.seed)
        if args.command == 'transaction':
            result = namespace.transaction(**read_json(args.input))
        elif args.command == 'report':
            view = namespace.open_snapshot(args.snapshot) if args.snapshot else namespace
            result = view.search_report(**read_json(args.input))
        elif args.command == 'checkpoint':
            result = namespace.checkpoint(args.label)
        elif args.command == 'snapshots':
            result = namespace.list_snapshots()
        elif args.command == 'drop-checkpoint':
            namespace.drop_checkpoint(args.label); result = {'dropped': args.label}
        elif args.command == 'compact':
            result = namespace.compact()
        elif args.command == 'gc-plan':
            result = namespace.garbage_plan()
        elif args.command == 'gc-apply':
            result = namespace.collect_garbage(read_json(args.input))
        elif args.command == 'rebuild':
            result = namespace.rebuild(nlist=args.nlist, n_iter=args.iterations)
        else:
            result = namespace.partition_health()
        write_json(result, args.output)
        return 0
    except (ValueError, TypeError, KeyError, OSError, RuntimeError) as error:
        print(json.dumps({'error': str(error)}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
