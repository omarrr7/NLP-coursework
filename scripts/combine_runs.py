# combine saved runs per question (the hybrid strategies), no model calls
#   python scripts/combine_runs.py qwen3b_J6_smart_abstain_cmp_hotpot qwen3b_zeroshot_hotpot
#   python scripts/combine_runs.py qwen3b_J6_smart_abstain_cmp_missing_hop8 --gate qwen3b_J2_answer_only_missing_hop8
# first run = main reader, the others are the extra readers
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, resolve
from src.reader_format import ABSTAIN

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party"))
import hotpot_evaluate_v1 as official


def load_run(out_root, name):
    d = out_root / name
    if not d.exists() and (out_root.parent / "results" / name).exists():
        d = out_root.parent / "results" / name
    if (d / "answers.csv").exists():
        return {r["_id"]: r for r in csv.DictReader(open(d / "answers.csv"))}
    # B's prompted reader only saves preds.json (official format), gold and answerable come from the main run
    preds = json.load(open(d / "preds.json"))["answer"]
    return {q: {"_id": q, "answer": a} for q, a in preds.items()}


def norm(a):
    return official.normalize_answer(a)


def scores(answers, gold, answerable):
    n = len(answers)
    em = sum(official.exact_match_score(answers[q], gold[q]) for q in answers) / n
    # abstaining counts as right when the answer isn't there
    em_abst = sum(official.exact_match_score(answers[q], gold[q]) if answerable[q] else answers[q] == ABSTAIN
                  for q in answers) / n
    abst = sum(answers[q] == ABSTAIN for q in answers) / n
    return em, em_abst, abst


def vote(answers):
    # majority on the normalised answer, ties go to the first (main) reader
    counts = Counter(norm(a) for a in answers)
    best = max(counts.values())
    return next(a for a in answers if counts[norm(a)] == best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--gate", help="run whose abstentions decide when to abstain")
    ap.add_argument("--save", help="save this strategy's predictions to outputs/hybrid_<name>/")
    ap.add_argument("--strategy", default="fallback")
    args = ap.parse_args()

    out_root = resolve(load_config()["paths"]["outputs_dir"])
    runs = [load_run(out_root, r) for r in args.runs]
    qids = sorted(runs[0])
    assert all(sorted(r) == qids for r in runs), "runs are on different questions"
    gold = {q: runs[0][q]["gold"] for q in qids}
    answerable = {q: runs[0][q]["answerable"] == "1" for q in qids}
    ans = [{q: r[q]["answer"] for q in qids} for r in runs]
    right = [{q: official.exact_match_score(a[q], gold[q]) for q in qids} for a in ans]

    strategies = {}
    for name, a in zip(args.runs, ans):
        strategies[name] = a
    if len(runs) > 1:
        # oracle: right if any reader is right (upper bound, needs the gold answer)
        strategies["oracle"] = {q: gold[q] if any(r[q] for r in right) else ans[0][q] for q in qids}
        # fallback: main reader, the next one only when it abstains
        fb = {}
        for q in qids:
            fb[q] = next((a[q] for a in ans if a[q] != ABSTAIN), ABSTAIN)
        strategies["fallback"] = fb
    if len(runs) > 2:
        strategies["vote"] = {q: vote([a[q] for a in ans]) for q in qids}
    if args.gate:
        g = load_run(out_root, args.gate)
        strategies["gate"] = {q: ABSTAIN if g[q]["answer"] == ABSTAIN else ans[0][q] for q in qids}

    print(f"{len(qids)} questions, {sum(answerable.values())} answerable (heuristic)")
    if len(runs) > 1:
        agree = sum(norm(ans[0][q]) == norm(ans[1][q]) for q in qids)
        both = sum(right[0][q] and right[1][q] for q in qids)
        only0 = sum(right[0][q] and not right[1][q] for q in qids)
        only1 = sum(right[1][q] and not right[0][q] for q in qids)
        acc_agree = sum(right[0][q] for q in qids if norm(ans[0][q]) == norm(ans[1][q])) / max(agree, 1)
        acc_dis = sum(right[0][q] for q in qids if norm(ans[0][q]) != norm(ans[1][q])) / max(len(qids) - agree, 1)
        print(f"first two agree on {agree} ({agree / len(qids):.0%}); main reader EM {acc_agree:.3f} when they agree, "
              f"{acc_dis:.3f} when they don't")
        print(f"both right {both}, only first {only0}, only second {only1}")
    always = sum(not answerable[q] for q in qids) / len(qids)
    print(f"{'strategy':45s} {'EM':>6} {'EM+abst':>8} {'abstain':>8}")
    for name, a in strategies.items():
        em, em_abst, abst = scores(a, gold, answerable)
        print(f"{name:45s} {em:6.3f} {em_abst:8.3f} {abst:8.0%}")
    print(f"{'always abstain':45s} {0:6.3f} {always:8.3f} {1:8.0%}")

    if args.save:
        a = strategies[args.strategy]
        out = out_root / f"hybrid_{args.save}"
        out.mkdir(parents=True, exist_ok=True)
        # the eval script needs "sp" too, take the main reader's evidence
        main_preds = out_root / args.runs[0] / "preds.json"
        sp = json.load(open(main_preds)).get("sp", {}) if main_preds.exists() else {}
        with open(out / "preds.json", "w") as f:
            json.dump({"answer": a, "sp": sp}, f, ensure_ascii=False)
        print("saved", out / "preds.json")


if __name__ == "__main__":
    main()
