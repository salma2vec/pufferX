import numpy as np

from pufferx.bm25_index import BM25Index


def test_bm25_basic_search():
    bm = BM25Index()
    ids = [1, 2, 3]
    texts = ["the quick brown fox", "quick blue hare", "slow turtle"]
    bm.add_documents(ids, texts, metadata=[{"c": "a"}, {"c": "a"}, {"c": "b"}])
    res = bm.search("quick fox", k=2)
    assert len(res) == 2
    top_ids = [r[0] for r in res]
    assert 1 in top_ids


