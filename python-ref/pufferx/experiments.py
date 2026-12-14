"""Retained local IO-failure boundaries and seeded lifecycle/oracle experiments."""
from pathlib import Path
import hashlib
import json
import math
import platform
import subprocess
import sys
import tempfile
import numpy as np
from .core import Server
from .storage import LocalObjectStorageAdapter
from .partitioning import visible_vectors


class InjectedStorage(LocalObjectStorageAdapter):
    def __init__(self, path):
        super().__init__(path)
        self.calls = []
        self.boundary = None
        self.when = None
    def put(self, key, raw):
        self.calls.append(key)
        if len(self.calls) == self.boundary and self.when == 'before':
            raise OSError('injected before atomic put')
        result = super().put(key, raw)
        if len(self.calls) == self.boundary and self.when == 'after':
            raise OSError('injected after atomic put')
        return result


def _open(adapter, name='fault', dimension=2):
    return Server(adapter).get_namespace(name, dimension, nlist=2, seed=22)


def _prepare(adapter, operation):
    index = _open(adapter)
    index.train([[0., 0.], [3., 3.]])
    index.transaction(vectors={'ids': [1], 'vectors': [[0., 0.]]}, documents={'ids': [1], 'texts': ['old']}, idempotency_key='base')
    index.flush_hot_index()
    intent = {'vectors': {'ids': [1, 2], 'vectors': [[10., 10.], [12., 12.]]},
              'documents': {'ids': [1, 2], 'texts': ['new', 'new second']}, 'idempotency_key': 'update'}
    if operation != 'transaction':
        index.transaction(**intent)
    action = (lambda: index.transaction(**intent)) if operation == 'transaction' else index.flush_hot_index if operation == 'flush' else lambda: index.rebuild(nlist=1)
    adapter.calls = []
    return index, action


def fault_matrix():
    rows = []
    for operation in ['transaction', 'flush', 'rebuild']:
        with tempfile.TemporaryDirectory() as directory:
            adapter = InjectedStorage(directory); _, action = _prepare(adapter, operation); action()
            total = len(adapter.calls)
            kinds = ['commit_pointer' if key in {'fault/manifest.json', 'fault/journal/head.json'} else 'immutable_object' for key in adapter.calls]
        for boundary in range(1, total + 1):
            for when in ['before', 'after']:
                with tempfile.TemporaryDirectory() as directory:
                    adapter = InjectedStorage(directory); _, action = _prepare(adapter, operation)
                    adapter.boundary, adapter.when = boundary, when
                    try:
                        action()
                    except OSError:
                        pass
                    else:
                        raise AssertionError('fault boundary was not exercised')
                    reopened = _open(LocalObjectStorageAdapter(directory))
                    published = boundary == total and when == 'after'
                    expected_seq = 2 if operation != 'transaction' or published else 1
                    expected_ids = {1, 2} if expected_seq == 2 else {1}
                    actual = set(visible_vectors(reopened))
                    if actual != expected_ids or reopened._last_seq != expected_seq or set(reopened.bm25_index.doc_len) != expected_ids:
                        raise AssertionError('recovery exposed a partial transaction')
                    if operation in {'flush', 'rebuild'} and reopened._snapshot_seq != (2 if published else 1):
                        raise AssertionError('snapshot commit boundary mismatch')
                    if operation == 'rebuild' and reopened.nlist != (1 if published else 2):
                        raise AssertionError('rebuild publication boundary mismatch')
                    rows.append({'operation': operation, 'write_boundary': boundary, 'when': when,
                                 'object_kind': kinds[boundary - 1], 'commit_published': published,
                                 'recovered_seq': reopened._last_seq, 'snapshot_seq': reopened._snapshot_seq,
                                 'vectors': sorted(actual), 'passed': True})
    return rows


def lifecycle(seed=20261215, steps=36):
    rng = np.random.default_rng(seed)
    rows = []; logical = {}; documents = {}
    with tempfile.TemporaryDirectory() as directory:
        adapter = LocalObjectStorageAdapter(directory)
        index = _open(adapter, 'lifecycle', 4)
        index.train(rng.normal(size=(32, 4)))
        pinned = None
        for step in range(steps):
            ids = sorted(set(int(i) for i in rng.integers(0, 45, 5)))
            if step % 5 == 4:
                index.delete(ids, ids)
                for i in ids:
                    logical.pop(i, None); documents.pop(i, None)
            else:
                points = rng.normal(step / 12, 1, size=(len(ids), 4)).astype('float32')
                texts = [f'token{i % 4} object{i}' for i in ids]
                metadata = [{'group': i % 3} for i in ids]
                index.transaction(vectors={'ids': ids, 'vectors': points, 'metadata': metadata},
                                  documents={'ids': ids, 'texts': texts, 'metadata': metadata}, idempotency_key=f'step-{step}')
                for i, point, text in zip(ids, points, texts):
                    logical[i] = point; documents[i] = text
            if step == 5:
                index.checkpoint('retained'); pinned = {i: v.copy() for i, v in logical.items()}
            if step % 6 == 5:
                index.compact(); index.collect_garbage(index.garbage_plan())
            if step % 9 == 8 and logical:
                index.rebuild(nlist=3)
            if step % 4 == 3:
                index = _open(adapter, 'lifecycle', 4)
            for group in [None, 1]:
                query = rng.normal(size=4).astype('float32')
                eligible = [i for i in logical if group is None or i % 3 == group]
                truth = sorted(eligible, key=lambda i: (math.sqrt(math.fsum((float(x)-float(y))**2 for x,y in zip(logical[i], query))), i))[:5]
                for probes in [1, 999]:
                    report = index.search_report(query, 5, nprobe=probes, metadata_filter=None if group is None else {'group': group})
                    ids_found = [r['id'] for r in report['results']]
                    hit = len(set(ids_found) & set(truth)) / len(truth) if truth else 1.
                    if (probes == 999 or report['vector_exact']) and ids_found != truth:
                        raise AssertionError('full-probe/or exact report disagrees with logical oracle')
                    rows.append({'step': step, 'filter_group': group, 'nprobe': probes, 'recall_at_5': hit,
                                 'status': report['status'], 'distance_evaluations': report['stats']['distance_evaluations'],
                                 'result_ids': ids_found, 'oracle_ids': truth})
            if set(index.bm25_index.doc_len) != set(documents):
                raise AssertionError('document lifecycle diverged')
        if pinned is not None:
            snapshot = index.open_snapshot('retained')
            if set(visible_vectors(snapshot)) != set(pinned):
                raise AssertionError('pinned snapshot changed after compaction/GC')
    return rows


def process_exit_checks():
    """Terminate a real child before/after the commit pointer, then reopen."""
    code = """
import os, sys
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter
adapter = LocalObjectStorageAdapter(sys.argv[1])
index = Server(adapter).get_namespace('fault', 2)
original = adapter.put
def put(key, raw):
    if key.endswith('/head.json') and sys.argv[2] == 'before':
        os._exit(91)
    result = original(key, raw)
    if key.endswith('/head.json') and sys.argv[2] == 'after':
        os._exit(91)
    return result
adapter.put = put
index.transaction(vectors={'ids':[1,2], 'vectors':[[10.,10.],[12.,12.]]}, documents={'ids':[1,2], 'texts':['new','new second']}, idempotency_key='update')
"""
    rows = []
    for when in ['before', 'after']:
        with tempfile.TemporaryDirectory() as directory:
            _prepare(InjectedStorage(directory), 'transaction')
            process = subprocess.run([sys.executable, '-c', code, directory, when], capture_output=True, text=True, timeout=30)
            if process.returncode != 91:
                raise AssertionError(f'child did not reach exit boundary: {process.stderr}')
            reopened = _open(LocalObjectStorageAdapter(directory))
            expected = {1, 2} if when == 'after' else {1}
            if set(visible_vectors(reopened)) != expected or set(reopened.bm25_index.doc_len) != expected:
                raise AssertionError('process exit exposed a partial transaction')
            rows.append({'when': when, 'exit_code': 91, 'recovered_seq': reopened._last_seq, 'vectors': sorted(expected), 'passed': True})
    return rows


def run_suite(output, *, seed=20261215, steps=36):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('output directory must be new or empty')
    output.mkdir(parents=True, exist_ok=True)
    faults, queries, exits = fault_matrix(), lifecycle(seed, steps), process_exit_checks()
    partial = [r['recall_at_5'] for r in queries if r['nprobe'] == 1]
    summary = {'fault_boundaries': len(faults), 'fault_failures': 0, 'query_rows': len(queries),
               'exact_oracle_mismatches': 0, 'abrupt_process_exits': len(exits), 'process_exit_failures': 0, 'partial_probe_mean_recall': float(np.mean(partial)),
               'partial_probe_minimum_recall': min(partial),
               'scope': 'seeded small CPU workload + injected IO exceptions + abrupt child exits; not hardware power loss or distributed consistency'}
    protocol = {'seed': seed, 'steps': steps, 'python': platform.python_version(), 'numpy': np.__version__,
                'oracle': 'independent logical map and math.fsum Euclidean distances',
                'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}}
    for name, value in [('process_exits.json', exits), ('faults.json', faults), ('queries.json', queries), ('summary.json', summary), ('protocol.json', protocol)]:
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    return summary
