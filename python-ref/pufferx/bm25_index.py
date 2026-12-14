"""BM25 full-text index with simple tokenizer and object-storage-backed shards"""

import json
import math
from typing import Dict, List, Tuple, Optional, Iterable, Any, Set
from collections import defaultdict, Counter

from .io_formats import ChunkHeader
from .validation import ids_and_metadata
import copy


class SimpleTokenizer:
    """very simple unicode-aware tokenizer with lowercasing and stopword removal"""

    def __init__(self, stopwords: Optional[Set[str]] = None):
        self.stopwords = set(stopwords) if stopwords is not None else {
            "a",
            "an",
            "the",
            "and",
            "or",
            "of",
            "in",
            "on",
            "for",
            "to",
            "with",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "it",
            "that",
            "this",
            "as",
            "at",
            "by",
            "from",
        }

    def tokenize(self, text: str) -> List[str]:
        if not isinstance(text, str):
            return []
        tokens: List[str] = []
        token = []
        for ch in text.lower():
            if ch.isalnum():
                token.append(ch)
            else:
                if token:
                    t = "".join(token)
                    if t and t not in self.stopwords:
                        tokens.append(t)
                    token = []
        if token:
            t = "".join(token)
            if t and t not in self.stopwords:
                tokens.append(t)
        return tokens


class BM25Index:
    """In-memory BM25 index with save/load to storage.

    Storage layout:
    - postings chunk: header(type='bm25_postings', metadata={}) + JSON payload
      JSON payload contains:
        {
          "doc_len": {doc_id: length},
          "df": {term: df},
          "N": int,
          "avgdl": float,
          "postings": {term: [[doc_id, tf], ...]}
        }
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75, tokenizer: Optional[SimpleTokenizer] = None):
        if k1 <= 0:
            raise ValueError(f"k1 must be > 0, got {k1}")
        if not (0 <= b <= 1):
            raise ValueError(f"b must be in [0,1], got {b}")
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer or SimpleTokenizer()

        # in-memory structures
        self.postings: Dict[str, Dict[int, int]] = defaultdict(dict)  # term -> {doc_id: tf}
        self.doc_len: Dict[int, int] = {}
        self.df: Dict[str, int] = {}
        self.N: int = 0
        self.avgdl: float = 0.0
        self._metadata: Dict[int, Dict[str, Any]] = {}

    def add_documents(self, doc_ids: List[int], texts: List[str], metadata: Optional[List[Dict[str, Any]]] = None) -> None:
        texts = list(texts)
        doc_ids, metadata = ids_and_metadata(doc_ids, len(texts), metadata)
        if any(not isinstance(text, str) for text in texts):
            raise ValueError("texts must be strings")
        if len(doc_ids) != len(texts):
            raise ValueError("doc_ids and texts length mismatch")
        if metadata is not None and len(metadata) != len(doc_ids):
            raise ValueError("metadata length mismatch")

        for i, doc_id in enumerate(doc_ids):
            # Upsert replaces all old terms, including when the new document is empty.
            for term in list(self.postings):
                self.postings[term].pop(doc_id, None)
                if not self.postings[term]:
                    del self.postings[term]
            tokens = self.tokenizer.tokenize(texts[i])
            self._metadata[doc_id] = metadata[i]
            if not tokens:
                self.doc_len[doc_id] = 0
                if metadata:
                    self._metadata[doc_id] = metadata[i]
                continue

            term_counts = Counter(tokens)
            self.doc_len[doc_id] = sum(term_counts.values())

            for term, tf in term_counts.items():
                self.postings[term][doc_id] = tf

            if metadata:
                self._metadata[doc_id] = metadata[i]

        # update df and stats
        self.N = len(self.doc_len)
        self.df = {term: len(docs) for term, docs in self.postings.items()}
        self.avgdl = (sum(self.doc_len.values()) / self.N) if self.N > 0 else 0.0

    def delete(self, ids):
        present = set(ids) & self.doc_len.keys()
        for i in present:
            del self.doc_len[i]
            self._metadata.pop(i, None)
        for term in list(self.postings):
            for i in present:
                self.postings[term].pop(i, None)
            if not self.postings[term]:
                del self.postings[term]
        self.N = len(self.doc_len)
        self.df = {term: len(rows) for term, rows in self.postings.items()}
        self.avgdl = sum(self.doc_len.values()) / self.N if self.N else 0.
        return len(present)

    def search(
        self,
        query_text: str,
        k: int = 10,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[int, float, Dict[str, Any]]]:
        if k <= 0:
            raise ValueError(f"k must be > 0, got {k}")
        if self.N == 0:
            return []

        q_terms = self.tokenizer.tokenize(query_text)
        if not q_terms:
            return []

        scores: Dict[int, float] = defaultdict(float)
        for term in q_terms:
            df_t = self.df.get(term, 0)
            if df_t == 0:
                continue
            idf = math.log(1 + (self.N - df_t + 0.5) / (df_t + 0.5))

            postings = self.postings.get(term, {})
            for doc_id, tf in postings.items():
                if metadata_filter and not self._matches_filter(self._metadata.get(doc_id, {}), metadata_filter):
                    continue
                dl = self.doc_len.get(doc_id, 0)
                denom = tf + self.k1 * (1 - self.b + self.b * (dl / self.avgdl if self.avgdl > 0 else 0.0))
                score = idf * (tf * (self.k1 + 1)) / (denom if denom > 0 else 1.0)
                scores[doc_id] += score

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        results: List[Tuple[int, float, Dict[str, Any]]] = []
        for doc_id, score in ranked[:k]:
            results.append((doc_id, float(score), copy.deepcopy(self._metadata.get(doc_id, {}))))
        return results

    def _matches_filter(self, metadata: Dict[str, Any], filter_dict: Dict[str, Any]) -> bool:
        if not filter_dict:
            return True
        for key, value in filter_dict.items():
            if key not in metadata or metadata[key] != value:
                return False
        return True

    def save_to_storage(self, storage, chunk_prefix: str) -> Dict[str, Any]:
        """Serialize BM25 index to a single postings chunk under prefix."""
        payload = {
            "k1": self.k1,
            "b": self.b,
            "stopwords": sorted(self.tokenizer.stopwords),
            "doc_len": self.doc_len,
            "df": self.df,
            "N": self.N,
            "avgdl": self.avgdl,
            "postings": {t: list(d.items()) for t, d in self.postings.items()},
            "metadata": self._metadata,
        }
        data_bytes = json.dumps(payload, allow_nan=False).encode("utf-8")
        header = ChunkHeader("bm25_postings", {"version": 1})
        chunk = header.to_bytes() + data_bytes
        key = f"{chunk_prefix}/bm25_postings.json"
        checksum = storage.put_chunk(key, chunk, "bm25_postings")
        return {"chunks": [{"key": key, "checksum": checksum, "type": "bm25_postings", "size": len(chunk)}]}

    def load_from_storage(self, storage, chunk_prefix: str, chunk_metadata: Dict[str, Any]):
        """Load BM25 index from a postings chunk."""
        postings_chunk = None
        for c in chunk_metadata.get("chunks", []):
            if c.get("type") == "bm25_postings":
                postings_chunk = c["key"]
                break
        if postings_chunk is None:
            raise KeyError("No bm25_postings chunk found")

        raw = storage.get_chunk(postings_chunk)
        header, offset = ChunkHeader.from_bytes(raw)
        if header.chunk_type != "bm25_postings":
            raise ValueError(f"Unexpected chunk type: {header.chunk_type}")

        payload = json.loads(raw[offset:].decode("utf-8"))
        self.k1 = float(payload.get("k1", self.k1))
        self.b = float(payload.get("b", self.b))
        self.tokenizer = SimpleTokenizer(set(payload.get("stopwords", self.tokenizer.stopwords)))
        self.doc_len = {int(k): int(v) for k, v in payload.get("doc_len", {}).items()}
        self.df = {str(k): int(v) for k, v in payload.get("df", {}).items()}
        self.N = int(payload.get("N", 0))
        self.avgdl = float(payload.get("avgdl", 0.0))
        self._metadata = {int(k): v for k, v in payload.get("metadata", {}).items()}

        self.postings = defaultdict(dict)
        for term, plist in payload.get("postings", {}).items():
            for doc_id, tf in plist:
                self.postings[term][int(doc_id)] = int(tf)


