# BM25 over the pooled corpus (bm25s, Lucene variant). Each paragraph is indexed as
# "title + text"; the title is the only metadata used.
import json

import bm25s
import numpy as np
import Stemmer

from src.config import load_config, resolve

from .corpus import paragraph_text

INDEX_DIR = "bm25_index"


def doc_string(p):
    return p["title"] + " " + paragraph_text(p["sentences"])


class BM25Index:
    def __init__(self, retriever, n_docs, params):
        self.retriever = retriever
        self.n_docs = n_docs
        self.params = params
        self.stemmer = Stemmer.Stemmer("english")

    def _tok(self, texts):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self.stemmer, return_ids=False, show_progress=False)

    @classmethod
    def build(cls, corpus, k1=1.5, b=0.75):
        stemmer = Stemmer.Stemmer("english")
        tokens = bm25s.tokenize([doc_string(p) for p in corpus], stopwords="en", stemmer=stemmer)
        retriever = bm25s.BM25(k1=k1, b=b, method="lucene")
        retriever.index(tokens)
        return cls(retriever, len(corpus), {"k1": k1, "b": b, "method": "lucene",
                                            "tokenizer": "bm25s, english stopwords, Snowball stemmer"})

    def save(self, cfg=None):
        cfg = cfg or load_config()
        d = resolve(cfg["paths"]["data_dir"]) / INDEX_DIR
        self.retriever.save(str(d))
        (d / "meta.json").write_text(json.dumps({"n_docs": self.n_docs, **self.params}), encoding="utf-8")

    @classmethod
    def load(cls, cfg=None):
        cfg = cfg or load_config()
        d = resolve(cfg["paths"]["data_dir"]) / INDEX_DIR
        if not (d / "meta.json").exists():
            raise FileNotFoundError(f"{d} not found, run: python -m retrieval.run build")
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        n_docs = meta.pop("n_docs")
        return cls(bm25s.BM25.load(str(d)), n_docs, meta)

    def search(self, queries, k):
        """Returns (doc_ids, scores), both arrays of shape [len(queries), k], best first."""
        k = min(k, self.n_docs)
        docs, scores = self.retriever.retrieve(self._tok(queries), k=k, show_progress=len(queries) > 1000)
        return np.asarray(docs), np.asarray(scores)
