from pufferx.experiments import fault_matrix, lifecycle, process_exit_checks


def test_every_commit_boundary_recovers_whole_state():
    rows = fault_matrix()
    assert {r['operation'] for r in rows} == {'transaction', 'flush', 'rebuild'}
    assert all(r['passed'] for r in rows)
    for operation in ['transaction', 'flush', 'rebuild']:
        assert sum(r['operation'] == operation and r['commit_published'] for r in rows) == 1


def test_dynamic_logical_model_oracle():
    rows = lifecycle(seed=83, steps=12)
    assert len(rows) == 48
    assert all(r['recall_at_5'] == 1 for r in rows if r['nprobe'] == 999)


def test_abrupt_process_exit_recovery():
    rows = process_exit_checks()
    assert [r["recovered_seq"] for r in rows] == [1, 2]
    assert all(r["passed"] for r in rows)
