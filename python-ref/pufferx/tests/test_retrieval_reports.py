import math
import numpy as np
import pytest
from pufferx.core import Server
from pufferx.storage import LocalObjectStorageAdapter


def test_full_probe_independent_oracle_with_hot_overrides(tmp_path):
    rng = np.random.default_rng(22); points = rng.normal(size=(80, 4)).astype('float32')
    index = Server(LocalObjectStorageAdapter(tmp_path)).get_namespace('report', 4, nlist=5, seed=4)
    index.train(points); index.add_vectors(list(range(80)), points); index.flush_hot_index()
    index.add_vectors([0, 100], [[9.]*4, [0.]*4], [{'tag': 'x'}, {'tag': 'x'}]); index.delete([3])
    logical = {i: p for i, p in enumerate(points) if i != 3}; logical.update({0: np.array([9.]*4, dtype='float32'), 100: np.zeros(4, dtype='float32')})
    for query in rng.normal(size=(8, 4)).astype('float32'):
        truth = sorted(logical, key=lambda i: (math.sqrt(math.fsum((float(x)-float(y))**2 for x,y in zip(logical[i],query))), i))[:7]
        report = index.search_report(query, 7, exact=True)
        assert report['vector_exact']
        assert [row['id'] for row in report['results']] == truth
        assert report['stats']['vector_evaluations'] == len(logical)
        assert report['stats']['centroid_evaluations'] == 5
        for budget in [0, 2, 7, 16]:
            partial = index.search_report(query, 7, max_distances=budget)
            assert partial['stats']['distance_evaluations'] <= budget
            assert not partial['vector_exact']


def test_rank_fusion_contributions_and_filter_visibility(tmp_path):
    index = Server(LocalObjectStorageAdapter(tmp_path)).get_namespace('rrf', 1)
    index.transaction(vectors={'ids': [10, 20], 'vectors': [[0.], [2.]], 'metadata': [{'tag': 'a'}, {'tag': 'b'}]},
                      documents={'ids': [10, 30], 'texts': ['red red', 'red blue'], 'metadata': [{'tag': 'a'}, {'tag': 'a'}]})
    report = index.search_report([0.], 3, text_query='red', metadata_filter={'tag': 'a'})
    assert {row['id'] for row in report['results']} == {10, 30}
    assert report['ranking']['scope'] == 'RRF over truncated modality candidate pools'
    for row in report['results']:
        assert row['score'] == -(row['vector_contribution'] + row['text_contribution'])
    assert report['results'][0]['id'] == 10
    with pytest.raises(ValueError):
        index.search_report([0.], 3, candidate_limit=2)
