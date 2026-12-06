# paired comparison of two runs on the same questions: EM difference with a bootstrap 95% CI
# and an exact McNemar test on the questions where only one of them is right
#   python scripts/compare_runs.py qwen3b_J4_no_missing_hotpot qwen3b_J6_smart_abstain_cmp_hotpot
#   python scripts/compare_runs.py --abstain qwen3b_J2_answer_only_missing_hop8 always
import argparse
import csv
import random
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, resolve


def load_correct(out_root, name, abstain):
    rows = list(csv.DictReader(open(out_root / name / "answers.csv")))
    # with --abstain, abstaining on an unanswerable question also counts as right
    if abstain:
        return {r["_id"]: int(r["em"]) if r["answerable"] == "1" else int(r["abstained"]) for r in rows}
    return {r["_id"]: int(r["em"]) for r in rows}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    p = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * p)


def compare(a, b, n_boot=10000, seed=0):
    ids = sorted(a)
    diffs = [b[i] - a[i] for i in ids]
    rng = random.Random(seed)
    boot = sorted(sum(rng.choice(diffs) for _ in ids) / len(ids) for _ in range(n_boot))
    only_a = sum(d == -1 for d in diffs)
    only_b = sum(d == 1 for d in diffs)
    return {"n": len(ids), "a": sum(a.values()) / len(ids), "b": sum(b.values()) / len(ids),
            "diff": sum(diffs) / len(ids), "ci": (boot[int(0.025 * n_boot)], boot[int(0.975 * n_boot)]),
            "only_a": only_a, "only_b": only_b, "p": mcnemar(only_a, only_b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--abstain", action="store_true")
    args = ap.parse_args()

    out_root = resolve(load_config()["paths"]["outputs_dir"])
    b = load_correct(out_root, args.run_b, args.abstain)
    if args.run_a == "always":
        # baseline that always abstains
        rows = list(csv.DictReader(open(out_root / args.run_b / "answers.csv")))
        a = {r["_id"]: int(r["answerable"] == "0") for r in rows}
    else:
        a = load_correct(out_root, args.run_a, args.abstain)
    assert sorted(a) == sorted(b), "runs are on different questions"

    r = compare(a, b)
    print(f"{args.run_a} {r['a']:.3f} vs {args.run_b} {r['b']:.3f} (n={r['n']})")
    print(f"diff {r['diff']:+.3f}  95% CI [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  "
          f"only A right {r['only_a']}, only B right {r['only_b']}, McNemar p={r['p']:.3f}")


if __name__ == "__main__":
    main()
