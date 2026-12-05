# Two-hop BM25 retriever with query expansion.
#
# In HotpotQA, bridge questions often mention the first entity but not the
# second. The first retrieved paragraph can help find the missing entity.
#
# Hop 1: retrieve the top `beam` paragraphs using the original question.
# Hop 2: add each paragraph's title and text to the question and search again,
# excluding the paragraph itself.
#
# Chain score = norm1(p) + lam * norm2(d | p)
# Scores are normalised by the highest score from each search so they
# are comparable across both hops.
#
# Return paragraphs from the highest-scoring chains, skipping duplicates.
# Fill any remaining slots with results from the first hop.
# No API calls or additional training needed.

import numpy as np

from .corpus import paragraph_text


def _norm(scores):
    top = scores[:, :1]
    return np.divide(scores, top, out=np.zeros_like(scores, dtype=np.float64), where=top > 0)


def multihop_search(index, corpus, questions, k=20, beam=5, n2=20, lam=1.0):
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
