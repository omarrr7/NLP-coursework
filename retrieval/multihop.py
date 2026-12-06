# Two-hop retrieval for bridge questions.
#
# Bridge questions mention the first entity but leave out the second.
# The paragraph about the first entity usually mentions the second one.
# Wikipedia would normally link these entities, but HotpotQA doesn't include links.
#
# link_search (improved retriever):
#   1. Rank paragraphs using BM25 on the original question.
#   2. Look through the top `beam` paragraphs for mentions of other
#      paragraph titles, checking longer matches first.
#   3. After each hop-1 paragraph, add its top `per_doc` linked paragraphs
#      based on their BM25 scores against the question.
#   4. Keep the remaining paragraphs in their original BM25 order.
#   No API calls or extra training needed.
#
# expansion_search (earlier attempt, kept for comparison):
#   Uses the question and the full hop-1 paragraph as the hop-2 query.
#   This tended to retrieve paragraphs similar to the first one rather
#   than finding the second entity, and performed worse than BM25 on train_dev.
import re
from collections import defaultdict

import numpy as np

from .corpus import paragraph_text

_TOK = re.compile(r"\w+")


def _key(text):
    return " ".join(_TOK.findall(text))


def _strip_paren(title):
    # "Ed Wood (film)" -> "Ed Wood"
    return re.sub(r"\s*\([^)]*\)\s*$", "", title)


class TitleLinker:
    """Finds paragraphs whose title (without a trailing "(...)") appears in a paragraph's text.
    Matching is case-sensitive on word tokens, longest span first, left to right."""

    def __init__(self, corpus, min_tokens=2, max_tokens=10):
        self.corpus = corpus
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.titles = defaultdict(list)
        for p in corpus:
            k = _key(_strip_paren(p["title"]))
            if k:
                self.titles[k].append(p["pid"])
        self._cache = {}

    def links(self, pid):
        if pid in self._cache:
            return self._cache[pid]
        p = self.corpus[pid]
        toks = _TOK.findall(paragraph_text(p["sentences"]))
        own = _key(_strip_paren(p["title"]))
        out, seen = [], {pid}
        i = 0
        while i < len(toks):
            for n in range(min(self.max_tokens, len(toks) - i), 0, -1):
                k = " ".join(toks[i:i + n])
                if k in self.titles:
                    if k != own and n >= self.min_tokens and not k.isdigit():
                        for d in self.titles[k]:
                            if d not in seen:
                                seen.add(d)
                                out.append(d)
                    i += n
                    break
            else:
                i += 1
        self._cache[pid] = out
        return out


def link_search(index, corpus, linker, questions, k=20, beam=3, per_doc=1):
    d1, s1 = index.search(questions, max(k, beam))
    beam = min(beam, d1.shape[1])
    results = []
    for qi, q in enumerate(questions):
        qscores = index.retriever.get_scores(index._tok([q])[0])
        ranked, seen = [], set()

        def add(doc, score):
            if doc not in seen and len(ranked) < k:
                seen.add(doc)
                ranked.append((doc, float(score)))

        for b in range(beam):
            p = int(d1[qi, b])
            add(p, s1[qi, b])
            cands = [c for c in linker.links(p) if c not in seen and qscores[c] > 0]
            cands.sort(key=lambda c: -qscores[c])
            for c in cands[:per_doc]:
                add(c, qscores[c])
        for j in range(d1.shape[1]):
            add(int(d1[qi, j]), s1[qi, j])
        results.append(ranked)
    return results


def _norm(scores):
    top = scores[:, :1]
    return np.divide(scores, top, out=np.zeros_like(scores, dtype=np.float64), where=top > 0)


def expansion_search(index, corpus, questions, k=20, beam=5, n2=20, lam=1.0):
    n1 = max(k, beam)
    d1, s1 = index.search(questions, n1)
    s1n = _norm(s1)

    beam = min(beam, d1.shape[1])
    q2 = []
    for qi, q in enumerate(questions):
        for b in range(beam):
            p = corpus[int(d1[qi, b])]
            q2.append(q + " " + p["title"] + " " + paragraph_text(p["sentences"]))
    d2, s2 = index.search(q2, n2 + 1)  # +1 because the hop-1 paragraph itself usually comes back first
    s2n = _norm(s2)

    results = []
    for qi in range(len(questions)):
        chains = []
        for b in range(beam):
            p = int(d1[qi, b])
            row = qi * beam + b
            for j in range(d2.shape[1]):
                d = int(d2[row, j])
                if d != p:
                    chains.append((s1n[qi, b] + lam * s2n[row, j], p, d))
        chains.sort(key=lambda c: -c[0])

        ranked, seen = [], set()
        for score, p, d in chains:
            for doc in (p, d):
                if doc not in seen:
                    seen.add(doc)
                    ranked.append((doc, float(score)))
            if len(ranked) >= k:
                break
        for j in range(d1.shape[1]):  # fill from hop 1
            if len(ranked) >= k:
                break
            doc = int(d1[qi, j])
            if doc not in seen:
                seen.add(doc)
                ranked.append((doc, float(s1n[qi, j])))
        results.append(ranked[:k])
    return results
