# Retrieval metrics against HotpotQA gold supporting paragraphs (matched by title).
#   both_gold@K   both gold paragraphs are in the top K (what multi-hop needs)
#   any_gold@K    at least one gold paragraph is in the top K
#   para_recall@K fraction of gold paragraphs in the top K
#   answer_in_ctx@K  normalised answer string appears in the top-K text
#                    (span answers only, yes/no questions are skipped)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party"))
from hotpot_evaluate_v1 import normalize_answer  # noqa: E402

DEFAULT_KS = (2, 5, 10, 20)


def gold_titles(ex):
    return {t for t, _ in ex["supporting_facts"]}


def _scores(passages, ex, k):
    top = passages.get(ex["_id"], [])[:k]
    titles = {p["title"] for p in top}
    gold = gold_titles(ex)
    hit = len(gold & titles)
    row = {"both_gold": float(hit == len(gold)), "any_gold": float(hit > 0), "para_recall": hit / len(gold)}
    if ex["answer"].lower() not in ("yes", "no"):
        text = normalize_answer(" ".join(" ".join(p["sentences"]) for p in top))
        row["answer_in_ctx"] = float(normalize_answer(ex["answer"]) in text)
    return row


def recall_at_k(passages, examples, ks=DEFAULT_KS):
    """Returns {"all": {metric@K: value}, "bridge": {...}, "comparison": {...}, "n": ...}."""
    out = {}
    groups = {"all": examples,
              "bridge": [e for e in examples if e["type"] == "bridge"],
              "comparison": [e for e in examples if e["type"] == "comparison"]}
    for name, exs in groups.items():
        if not exs:
            continue
        res = {}
        for k in ks:
            rows = [_scores(passages, e, k) for e in exs]
            for m in ("both_gold", "any_gold", "para_recall", "answer_in_ctx"):
                vals = [r[m] for r in rows if m in r]
                if vals:
                    res[f"{m}@{k}"] = sum(vals) / len(vals)
        res["n"] = len(exs)
        out[name] = res
    out["missing_questions"] = sum(e["_id"] not in passages for e in examples)
    return out


def format_table(results, ks=DEFAULT_KS):
    lines = []
    for group in ("all", "bridge", "comparison"):
        if group not in results:
            continue
        r = results[group]
        lines.append(f"[{group}] n={r['n']}")
        lines.append("  metric         " + "".join(f"K={k:<7}" for k in ks))
        for m in ("both_gold", "any_gold", "para_recall", "answer_in_ctx"):
            if f"{m}@{ks[0]}" in r:
                lines.append(f"  {m:<15}" + "".join(f"{100 * r[f'{m}@{k}']:<9.1f}" for k in ks))
    return "\n".join(lines)
