# compare ways of combining readers on the same questions (no model calls, uses saved runs)
#   python scripts/strategies.py full_J6_bm25_k10 qwen3b_cot_k10_train_dev ministral-3b-2512_zeroshot_bm25k10_train_dev \
#       --passages outputs/passages_bm25_train_dev.json --k 10 --save results/strategies_bm25_k10.json
# first run = fine-tuned reader (has gold + answerable in its answers.csv), the others are prompted readers
# router = one logistic regression per reader (is this reader right?), 5-fold cross-validation on train_dev
import argparse
import json
import random
import sys
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party"))
import hotpot_evaluate_v1 as official
from scripts.combine_runs import load_run
from src.config import load_config, resolve
from src.reader_format import ABSTAIN

YES_NO_START = ("is ", "are ", "was ", "were ", "do ", "does ", "did ", "can ", "could ", "has ", "have ", "will ")


def norm(a):
    return official.normalize_answer(a)


def mcnemar(b, c):
    # exact two-sided test on the questions where only one of the two is right
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def grounded(ans, text):
    a = norm(ans)
    return a in ("yes", "no") or (len(a) > 0 and a in text)


def vote(answers):
    counts = Counter(norm(a) for a in answers)
    best = max(counts.values())
    return next(a for a in answers if counts[norm(a)] == best)


def features(q, ans, texts, question):
    a = [x[q] for x in ans]
    n = [norm(x) for x in a]
    f = []
    for j in range(len(a)):
        for k in range(j + 1, len(a)):
            f.append(float(n[j] == n[k]))
    for j in range(len(a)):
        f += [float(a[j] == ABSTAIN), float(grounded(a[j], texts[q])), float(n[j] in ("yes", "no")),
              np.log1p(len(n[j].split()))]
    f.append(float(question[q].lower().startswith(YES_NO_START)))
    return f


def fit_logreg(x, y, steps=2000, lr=0.1, l2=1e-3):
    w = np.zeros(x.shape[1])
    b = 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(x @ w + b)))
        w -= lr * (x.T @ (p - y) / len(y) + l2 * w)
        b -= lr * np.mean(p - y)
    return w, b


def router(qids, ans, right, texts, question, folds=5, seed=42):
    x = np.array([features(q, ans, texts, question) for q in qids])
    mu, sd = x.mean(0), x.std(0) + 1e-9
    x = (x - mu) / sd
    order = list(range(len(qids)))
    random.Random(seed).shuffle(order)
    pick = {}
    for f in range(folds):
        test = set(order[f::folds])
        train = [i for i in range(len(qids)) if i not in test]
        probs = []
        for r in range(len(ans)):
            y = np.array([float(right[r][qids[i]]) for i in train])
            w, b = fit_logreg(x[train], y)
            probs.append(1 / (1 + np.exp(-(x @ w + b))))
        for i in test:
            # ties go to the first (fine-tuned) reader
            best = max(range(len(ans)), key=lambda r: (probs[r][i], -r))
            pick[qids[i]] = ans[best][qids[i]]
    return pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--passages", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--save")
    args = ap.parse_args()

    out_root = resolve(load_config()["paths"]["outputs_dir"])
    runs = [load_run(out_root, r) for r in args.runs]
    qids = sorted(runs[0])
    assert all(sorted(r) == qids for r in runs), "runs are on different questions"
    gold = {q: runs[0][q]["gold"] for q in qids}
    answerable = {q: runs[0][q]["answerable"] == "1" for q in qids}
    question = {q: runs[0][q]["question"] for q in qids}
    ans = [{q: r[q]["answer"] for q in qids} for r in runs]
    right = [{q: bool(official.exact_match_score(a[q], gold[q])) for q in qids} for a in ans]
    passages = json.load(open(args.passages))
    texts = {q: norm(" ".join(" ".join(p["sentences"]) for p in passages[q][:args.k])) for q in qids}

    n_read = len(ans)
    strategies = {}
    calls = {}
    for name, a in zip(args.runs, ans):
        strategies[name] = a
        calls[name] = 1.0
    # fallback: fine-tuned reader, the next reader only when it abstains
    fb, c = {}, 0
    for q in qids:
        for j, a in enumerate(ans):
            if a[q] != ABSTAIN or j == n_read - 1:
                fb[q] = a[q]
                c += j + 1
                break
    strategies["fallback"], calls["fallback"] = fb, c / len(qids)
    if n_read > 2:
        strategies["vote"], calls["vote"] = {q: vote([a[q] for a in ans]) for q in qids}, float(n_read)
        # cascade: ask the first two, only call the third when they disagree (same answer as vote, fewer calls)
        agree = sum(norm(ans[0][q]) == norm(ans[1][q]) for q in qids)
        strategies["cascade"] = {q: ans[0][q] if norm(ans[0][q]) == norm(ans[1][q]) else vote([a[q] for a in ans])
                                 for q in qids}
        calls["cascade"] = 2 + (len(qids) - agree) / len(qids)
        # grounded vote: answers that don't appear in the passages lose their vote (yes/no always count)
        gv = {}
        for q in qids:
            ok = [a[q] for a in ans if grounded(a[q], texts[q])]
            gv[q] = vote(ok) if ok else ans[0][q]
        strategies["grounded vote"], calls["grounded vote"] = gv, float(n_read)
    strategies["router (5-fold)"] = router(qids, ans, right, texts, question)
    calls["router (5-fold)"] = float(n_read)
    strategies["oracle"] = {q: gold[q] if any(r[q] for r in right) else ans[0][q] for q in qids}
    calls["oracle"] = float(n_read)

    base = right[0]
    rows = []
    print(f"{len(qids)} questions, {sum(answerable.values())} answerable (heuristic), top {args.k} passages")
    print(f"{'strategy':46s} {'EM':>6} {'F1':>6} {'EM+ab':>6} {'calls':>6} {'vs first':>9} {'p':>7}")
    for name, a in strategies.items():
        em = [bool(official.exact_match_score(a[q], gold[q])) for q in qids]
        f1 = sum(official.f1_score(a[q], gold[q])[0] for q in qids) / len(qids)
        ema = sum(e if answerable[q] else a[q] == ABSTAIN for e, q in zip(em, qids)) / len(qids)
        b = sum(e and not base[q] for e, q in zip(em, qids))
        c = sum(base[q] and not e for e, q in zip(em, qids))
        row = {"strategy": name, "em": round(sum(em) / len(qids), 4), "f1": round(f1, 4), "em_abstain": round(ema, 4),
               "calls": round(calls[name], 2), "only_this": b, "only_first": c, "p": round(mcnemar(b, c), 4)}
        rows.append(row)
        print(f"{name:46s} {row['em']:6.3f} {row['f1']:6.3f} {row['em_abstain']:6.3f} {row['calls']:6.2f} "
              f"{(b - c) / len(qids):+9.3f} {row['p']:7.4f}")
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"runs": args.runs, "passages": args.passages, "k": args.k, "n": len(qids), "rows": rows},
                  open(args.save, "w"), indent=1)
        print("saved", args.save)


if __name__ == "__main__":
    main()
