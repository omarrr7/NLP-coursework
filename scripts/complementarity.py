#do the prompted and fine-tuned readers get different questions wrong? (per question, same 200 questions)
#python scripts/complementarity.py                    #untrained qwen vs C's fine-tuned J1, J5, J6
#python scripts/complementarity.py --b J6_smart_abstain_cmp
#a = results/<model>_zeroshot_<condition> (prompted, no training), b = results/qwen3b_<b>_<condition> (C's runs)
#a run that is only in outputs/ (not copied to results/ yet) is used from there
#any two runs on the same questions, e.g. both readers on A's BM25 top 10:
#python scripts/complementarity.py --a-run qwen3b_zeroshot_k10_train_dev --b-run qwen3b_J6_smart_abstain_cmp_bm25k10 \
#    --label bm25_k10 --out results/complementarity_bm25
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "third_party"))
from compare_runs import mcnemar
from hotpot_evaluate_v1 import normalize_answer
from src.runs import find_run, load_answers

CONDITIONS = ["clean", "noisy2", "noisy4", "noisy8", "hotpot", "missing_hop8"]
#zeroshot is untrained qwen: compared only when A is a different model, not with itself
C_READERS = ["zeroshot", "J1", "J5_smart_abstain", "J6_smart_abstain_cmp"]


def load(path):
    return load_answers(path)


def table(a, b, types=None):
    assert sorted(a) == sorted(b), "runs are on different questions"
    ids = sorted(a)
    n = len(ids)
    ra = {i: int(a[i]["em"]) for i in ids}
    rb = {i: int(b[i]["em"]) for i in ids}
    both = sum(ra[i] and rb[i] for i in ids)
    only_a = sum(ra[i] and not rb[i] for i in ids)
    only_b = sum(rb[i] and not ra[i] for i in ids)
    agree = [i for i in ids if normalize_answer(a[i]["answer"]) == normalize_answer(b[i]["answer"])]
    out = {
        "n": n, "em_a": sum(ra.values()) / n, "em_b": sum(rb.values()) / n,
        "both": both, "only_a": only_a, "only_b": only_b, "neither": n - both - only_a - only_b,
        #oracle: pick whichever reader is right (upper bound for any way of combining them)
        "oracle": (both + only_a + only_b) / n,
        "agree": len(agree) / n,
        #agreeing doesn't mean right: how often are agreed answers wrong?
        "agree_wrong": sum(not ra[i] for i in agree) / len(agree) if agree else 0.0,
        "p": mcnemar(only_a, only_b),
    }
    out["gain"] = out["oracle"] - max(out["em_a"], out["em_b"])
    if types:
        for t in sorted(set(types.values())):
            sub = [i for i in ids if types[i] == t]
            out[f"oracle_{t}"] = sum(ra[i] or rb[i] for i in sub) / len(sub)
            out[f"only_a_{t}"] = sum(ra[i] and not rb[i] for i in sub)
            out[f"only_b_{t}"] = sum(rb[i] and not ra[i] for i in sub)
            out[f"n_{t}"] = len(sub)
    return out


#wrong by EM but the gold answer is inside a longer reply, e.g. "X (mentioned in ...) - Answer: Y"
def buried(rows):
    return sum(r["em"] == "0" and len(r["answer"]) > 2 * len(r["gold"]) + 10
               and normalize_answer(r["gold"]) in normalize_answer(r["answer"]) for r in rows.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3b", help="reader A, as in results/<model>_zeroshot_<condition>")
    ap.add_argument("--b", nargs="+", help="C's readers, as in results/qwen3b_<b>_<condition>")
    ap.add_argument("--out", default="results/complementarity")
    ap.add_argument("--a-run", help="one pair of runs by full name instead of the 6 conditions")
    ap.add_argument("--b-run")
    ap.add_argument("--label", default="passages", help="row name for --a-run/--b-run")
    args = ap.parse_args()
    if bool(args.a_run) != bool(args.b_run):
        sys.exit("--a-run and --b-run go together")
    if args.b is None:
        args.b = [b for b in C_READERS if f"qwen3b_{b}" != f"{args.model}_zeroshot"]

    from src.data import load_examples
    types = {ex["_id"]: ex["type"] for ex in load_examples("train_dev")}

    rows, lines = [], []
    head = ("| Condition | A EM | B EM | Both right | Only A | Only B | Neither | Oracle | Gain | "
            "Agree | Wrong when agree | McNemar p |")
    if args.a_run:
        groups = [(f"A = {args.a_run}, B = {args.b_run}", [(args.label, args.a_run, args.b_run)])]
    else:
        groups = [(f"A = {args.model} zero-shot, B = qwen3b {b}",
                   [(c, f"{args.model}_zeroshot_{c}", f"qwen3b_{b}_{c}") for c in CONDITIONS]) for b in args.b]
    for title, pairs in groups:
        lines += [f"\n### {title}\n", head, "|" + "---|" * 12]
        for c, name_a, name_b in pairs:
            pa, pb = find_run(name_a, ROOT), find_run(name_b, ROOT)
            if pa is None or pb is None:
                lines.append(f"| {c} | missing run: {name_a if pa is None else name_b} |")
                continue
            ra, rb = load(pa), load(pb)
            t = table(ra, rb, {i: types[i] for i in ra})
            t.update(condition=c, a=pa.name, b=pb.name, buried_a=buried(ra), buried_b=buried(rb))
            rows.append(t)
            lines.append(f"| {c} | {t['em_a']:.3f} | {t['em_b']:.3f} | {t['both']} | {t['only_a']} | {t['only_b']} | "
                         f"{t['neither']} | {t['oracle']:.3f} | {t['gain']:+.3f} | {t['agree']:.2f} | "
                         f"{t['agree_wrong']:.2f} | {t['p']:.3f} |")

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with open(out / "complementarity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    note = ("Oracle = right if either reader is right. Gain = oracle minus the better reader. "
            "Agree = same answer after the official normalisation. Wrong when agree = share of agreed answers that are wrong. "
            "McNemar p compares only-A vs only-B counts. Abstaining counts as wrong (plain EM).")
    text = "# Complementarity (200 train_dev questions)\n\n" + note + "\n" + "\n".join(lines) + "\n"
    (out / "complementarity.md").write_text(text)
    print(text)
    print("saved to", out)


if __name__ == "__main__":
    main()
