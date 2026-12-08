# final system on dev: router fitted on the train_dev runs only, then applied once to the dev runs
#   python scripts/final_dev.py \
#       --train full_J6_bm25_k10 qwen3b_cot_k10_train_dev ministral-3b-2512_zeroshot_bm25k10_train_dev \
#       --train-passages outputs/passages_bm25_train_dev.json \
#       --dev dev_J6_bm25_k10 qwen3b_cot_k10_dev ministral-3b-2512_zeroshot_bm25k10_dev \
#       --dev-passages outputs/passages_bm25_dev.json --name final_dev_bm25_k10
# runs in the same reader order in both lists (first = fine-tuned reader, its evidence is used for sp)
# writes outputs/<name>/preds.json in the official format and scores it with the official script
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party"))
import hotpot_evaluate_v1 as official
from scripts.combine_runs import load_run
from scripts.strategies import features, fit_logreg, mcnemar, norm, vote
from src.config import load_config, resolve


def load(out_root, names, passages_file, k):
    runs = [load_run(out_root, r) for r in names]
    qids = sorted(runs[0])
    assert all(sorted(r) == qids for r in runs), "runs are on different questions"
    ans = [{q: r[q]["answer"] for q in qids} for r in runs]
    gold = {q: runs[0][q]["gold"] for q in qids}
    question = {q: runs[0][q]["question"] for q in qids}
    passages = json.load(open(passages_file))
    texts = {q: norm(" ".join(" ".join(p["sentences"]) for p in passages[q][:k])) for q in qids}
    return qids, ans, gold, question, texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--train-passages", required=True)
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--dev-passages", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    assert len(args.train) == len(args.dev)

    out_root = resolve(load_config()["paths"]["outputs_dir"])
    tq, tans, tgold, tquestion, ttexts = load(out_root, args.train, args.train_passages, args.k)
    dq, dans, dgold, dquestion, dtexts = load(out_root, args.dev, args.dev_passages, args.k)

    # router: same features as in strategies.py, scaled with the train_dev numbers only
    xt = np.array([features(q, tans, ttexts, tquestion) for q in tq])
    xd = np.array([features(q, dans, dtexts, dquestion) for q in dq])
    mu, sd = xt.mean(0), xt.std(0) + 1e-9
    xt, xd = (xt - mu) / sd, (xd - mu) / sd
    probs = []
    for r in range(len(tans)):
        y = np.array([float(official.exact_match_score(tans[r][q], tgold[q])) for q in tq])
        w, b = fit_logreg(xt, y)
        probs.append(1 / (1 + np.exp(-(xd @ w + b))))
    pick = {}
    for i, q in enumerate(dq):
        best = max(range(len(dans)), key=lambda r: (probs[r][i], -r))
        pick[q] = dans[best][q]

    out = out_root / args.name
    out.mkdir(parents=True, exist_ok=True)
    first = out_root / args.dev[0]
    if not first.exists():
        first = out_root.parent / "results" / args.dev[0]
    sp = json.load(open(first / "preds.json")).get("sp", {})
    preds = {"answer": pick, "sp": {q: sp.get(q, []) for q in dq}}
    json.dump(preds, open(out / "preds.json", "w"), ensure_ascii=False)

    # dev scores for the record (dev is only used here, after everything was fixed on train_dev)
    rows = {}
    for name, a in list(zip(args.dev, dans)) + [("vote", {q: vote([x[q] for x in dans]) for q in dq}),
                                               ("router (final)", pick)]:
        em = {q: bool(official.exact_match_score(a[q], dgold[q])) for q in dq}
        f1 = sum(official.f1_score(a[q], dgold[q])[0] for q in dq) / len(dq)
        rows[name] = (em, f1)
    base = rows[args.dev[0]][0]
    print(f"{len(dq)} dev questions, top {args.k} passages")
    print(f"{'reader / strategy':46s} {'EM':>6} {'F1':>6} {'vs first':>9} {'p':>7}")
    summary = []
    for name, (em, f1) in rows.items():
        b = sum(em[q] and not base[q] for q in dq)
        c = sum(base[q] and not em[q] for q in dq)
        e = sum(em.values()) / len(dq)
        print(f"{name:46s} {e:6.3f} {f1:6.3f} {(b - c) / len(dq):+9.3f} {mcnemar(b, c):7.4f}")
        summary.append({"run": name, "em": round(e, 4), "f1": round(f1, 4), "p_vs_first": round(mcnemar(b, c), 4)})
    json.dump({"train": args.train, "dev": args.dev, "k": args.k, "rows": summary},
              open(out / "summary.json", "w"), indent=1)
    with open(out_root / "dev_runs.log", "a") as f:
        f.write(f"{datetime.now(timezone.utc).isoformat()} router {args.name}\n")
    print("saved", out / "preds.json")


if __name__ == "__main__":
    main()
