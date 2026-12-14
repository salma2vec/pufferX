import json
import subprocess
import sys


def run(path, *args):
    return subprocess.run([sys.executable, '-m', 'pufferx.operations', '--storage', str(path), '--ns', 'cli', '--dim', '2', *map(str, args)], capture_output=True, text=True)


def test_real_transaction_snapshot_report_gc_cli(tmp_path):
    storage = tmp_path / 'store'; source = tmp_path / 'tx.json'
    source.write_text(json.dumps({'vectors': {'ids': [7, 9], 'vectors': [[0., 0.], [3., 3.]]}, 'documents': {'ids': [7], 'texts': ['alpha']}, 'idempotency_key': 'first'}))
    result = run(storage, 'transaction', source)
    assert result.returncode == 0 and json.loads(result.stdout)['seq'] == 1
    assert json.loads(run(storage, 'transaction', source).stdout)['replayed']
    assert run(storage, 'rebuild', '--nlist', '2').returncode == 0
    assert run(storage, 'checkpoint', 'saved').returncode == 0
    query = tmp_path / 'query.json'; query.write_text('{"query":[0,0],"k":2,"exact":true}')
    report = run(storage, 'report', query, '--snapshot', 'saved')
    assert report.returncode == 0 and json.loads(report.stdout)['vector_exact']
    assert run(storage, 'compact').returncode == 0
    plan = tmp_path / 'gc.json'; assert run(storage, 'gc-plan', '--output', plan).returncode == 0
    assert run(storage, 'gc-apply', plan).returncode == 0
    assert 'saved' in json.loads(run(storage, 'snapshots').stdout)


def test_invalid_transaction_json_rejected(tmp_path):
    source = tmp_path / 'invalid.json'; source.write_text('{"documents":{},"documents":{}}')
    result = run(tmp_path / 'store', 'transaction', source)
    assert result.returncode == 2 and 'duplicate' in result.stderr
