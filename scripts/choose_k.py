#choose K for the retrieved passages: zero-shot runs at each K on train_dev, best answer F1 wins,
#the smaller K if it is within --margin of the best (shared standards). never on dev
#python scripts/choose_k.py --runs qwen3b_zeroshot_k2_train_dev qwen3b_zeroshot_k5_train_dev ...
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.runs import find_run


def k_of(name):
    m = re.search(r"_k(\d+)_", name + "_")
    if not m:
        sys.exit(f"{name}: no _k<number>_ in the run name")
    return int(m.group(1))


#[(k, f1)] -> the chosen k: the smallest k whose f1 is within margin of the best
def choose(scores, margin):
    best = max(f1 for _, f1 in scores)
    return min(k for k, f1 in scores if f1 >= best - margin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--margin", type=float, default=0.01, help="F1 difference that counts as close (0.01 = 1 point)")
    ap.add_argument("--out", default="outputs/k_choice.json")
    args = ap.parse_args()

    rows = []
    for name in args.runs:
        path = find_run(name, ROOT)
        if path is None:
            sys.exit(f"no run {name} in results/ or outputs/")
        cfg = json.loads((path / "config.json").read_text())
        if cfg.get("split") != "train_dev":
            sys.exit(f"{name}: K is chosen on train_dev only")
        m = json.loads((path / "metrics.json").read_text())
        rows.append({"run": name, "k": k_of(name), "n": m["n"], "em": m["em"], "f1": m["f1"]})
    if len({r["n"] for r in rows}) > 1:
        sys.exit("the runs are on different numbers of questions")
    rows.sort(key=lambda r: r["k"])
    k = choose([(r["k"], r["f1"]) for r in rows], args.margin)
    for r in rows:
        print(f"K={r['k']:>3}  EM {r['em']:.3f}  F1 {r['f1']:.3f}" + ("   <- chosen" if r["k"] == k else ""))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"chosen_k": k, "rule": f"best F1, smaller K if within {args.margin}",
                               "runs": rows}, indent=1))
    print("saved to", out)


if __name__ == "__main__":
    main()
