import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party"))
import hotpot_evaluate_v1 as official

METRIC_KEYS = ["em", "f1", "prec", "recall",
               "sp_em", "sp_f1", "sp_prec", "sp_recall",
               "joint_em", "joint_f1", "joint_prec", "joint_recall"]


def score(pred, gold):
    # same as official.eval() but returns the dict, and doesn't crash if "sp" is missing
    answers = pred.get("answer", {})
    sp = pred.get("sp", {})
    metrics = {k: 0.0 for k in METRIC_KEYS}
    missing = 0
    for dp in gold:
        qid = dp["_id"]
        if qid not in answers:
            missing += 1
            official.update_sp(metrics, sp.get(qid, []), dp["supporting_facts"])
            continue
        em, prec, recall = official.update_answer(metrics, answers[qid], dp["answer"])
        sp_em, sp_prec, sp_recall = official.update_sp(metrics, sp.get(qid, []), dp["supporting_facts"])
        jp, jr = prec * sp_prec, recall * sp_recall
        metrics["joint_f1"] += 2 * jp * jr / (jp + jr) if jp + jr > 0 else 0.0
        metrics["joint_em"] += em * sp_em
        metrics["joint_prec"] += jp
        metrics["joint_recall"] += jr
    for k in metrics:
        metrics[k] /= len(gold)
    metrics["n"] = len(gold)
    metrics["missing_answers"] = missing
    return metrics


def per_question(pred, gold):
    out = {}
    for dp in gold:
        a = pred.get("answer", {}).get(dp["_id"])
        if a is None:
            out[dp["_id"]] = {"em": 0.0, "f1": 0.0}
        else:
            f1 = official.f1_score(a, dp["answer"])[0]
            out[dp["_id"]] = {"em": float(official.exact_match_score(a, dp["answer"])), "f1": f1}
    return out


# answerable = all gold paragraphs shown, or the answer is in the one that's left
# (comparison and yes/no need both)
def answerable(ex, paragraphs):
    shown = {t: sents for t, sents in paragraphs}
    gold_titles = {t for t, _ in ex["supporting_facts"]}
    if all(t in shown for t in gold_titles):
        return True
    ans = ex["answer"].lower()
    if ans in ("yes", "no") or ex.get("type") == "comparison":
        return False
    gold_text = " ".join(" ".join(shown[t]) for t in gold_titles if t in shown).lower()
    return re.search(r"(?<!\w)" + re.escape(ans) + r"(?!\w)", gold_text) is not None


# which gold paragraph is missing: "" (none), "all", "comparison", "answer" (the one with the answer) or "bridge"
def dropped_hop(ex, paragraphs):
    shown = {t for t, _ in paragraphs}
    ctx = dict((t, s) for t, s in ex["context"])
    gold = {t for t, _ in ex["supporting_facts"]}
    missing = [t for t in gold if t not in shown]
    if not missing:
        return ""
    if len(missing) == len(gold):
        return "all"
    if ex.get("type") == "comparison":
        return "comparison"
    text = " ".join(" ".join(ctx.get(t, [])) for t in missing).lower()
    found = re.search(r"(?<!\w)" + re.escape(ex["answer"].lower()) + r"(?!\w)", text)
    return "answer" if found else "bridge"


def add_labels(rows, examples, contexts):
    by_id = {ex["_id"]: ex for ex in examples}
    for r in rows:
        ex = by_id[r["_id"]]
        r["question"] = ex["question"]
        r["gold"] = ex["answer"]
        r["answerable"] = answerable(ex, contexts[r["_id"]])
        r["em"] = float(official.exact_match_score(r["answer"], ex["answer"]))
        r["dropped"] = dropped_hop(ex, contexts[r["_id"]])
    return rows


# EM counts abstaining as wrong, so score it separately
def abstain_scores(rows):
    n = len(rows) or 1
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if not r["abstained"]]
    abstained = [r for r in rows if r["abstained"]]
    return {
        "answerable_rate": len(ans) / n,
        "coverage": len(answered) / n,
        "selective_em": sum(r["em"] for r in answered) / len(answered) if answered else 0.0,
        "em_answerable": sum(r["em"] for r in ans) / len(ans) if ans else 0.0,
        "abstain_precision": sum(not r["answerable"] for r in abstained) / len(abstained) if abstained else 0.0,
        "abstain_recall": sum(r["abstained"] for r in unans) / len(unans) if unans else 0.0,
        "wrong_abstain_rate": sum(r["abstained"] for r in ans) / len(ans) if ans else 0.0,
        # right = correct answer when it's answerable, abstain when it isn't
        "em_abstain": (sum(r["em"] for r in ans) + sum(r["abstained"] for r in unans)) / n,
        # baseline: always abstain
        "always_abstain": len(unans) / n,
        "n_unanswerable": len(unans),
        "lucky_guesses": sum(r["em"] for r in unans),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--split", default="train_dev", choices=["train_dev", "train_fit", "dev"])
    ap.add_argument("--write-gold")
    args = ap.parse_args()

    from .data import load_examples
    gold = load_examples(args.split)
    with open(args.pred) as f:
        pred = json.load(f)
    if args.write_gold:
        with open(args.write_gold, "w") as f:
            json.dump(gold, f)

    m = score(pred, gold)
    print(json.dumps({k: round(v, 4) for k, v in m.items()}, indent=1))


if __name__ == "__main__":
    main()
