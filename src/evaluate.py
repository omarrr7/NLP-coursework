import argparse
import json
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
