# Person A: retrieval entry point.
#
#   python -m retrieval.run build                                 # pooled corpus + BM25 index (once)
#   python -m retrieval.run retrieve --retriever bm25 --split train_dev
#   python -m retrieval.run tune                                  # multi-hop settings, train_dev only
#   python -m retrieval.run retrieve --retriever improved --split train_dev
#   python -m retrieval.run recall outputs/passages_bm25_train_dev.json --split train_dev
#   python -m retrieval.run retrieve --retriever bm25 --split dev --confirm-frozen   # after the freeze only
#
# Output (agreed format with team): outputs/passages_{retriever}_{split}.json
#   {question_id: [{"title", "sentences", "rank", "score"}, ...]}   best first, no answers/labels
# plus outputs/config_{retriever}_{split}.json and outputs/recall_{retriever}_{split}.json
import argparse
import itertools
import json
import subprocess
import time
from datetime import datetime, timezone

from src.config import ROOT, load_config, resolve
from src.data import load_examples

from .bm25 import BM25Index
from .corpus import build_corpus, load_corpus, save_corpus
from .multihop import multihop_search
from .recall import DEFAULT_KS, format_table, recall_at_k

# frozen defaults for the improved retriever (picked with `tune` on train_dev)
MULTIHOP_DEFAULTS = {"beam": 5, "n2": 20, "lam": 1.0}
SELECT_METRIC = "both_gold@10"


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def to_passages(ranked, corpus):
    return [{"title": corpus[d]["title"], "sentences": corpus[d]["sentences"], "rank": r + 1,
             "score": round(float(s), 4)} for r, (d, s) in enumerate(ranked)]


def run_retriever(name, index, corpus, examples, k, mh):
    questions = [e["question"] for e in examples]
    if name == "bm25":
        docs, scores = index.search(questions, k)
        ranked = [list(zip(docs[i].tolist(), scores[i].tolist())) for i in range(len(examples))]
    elif name == "improved":
        ranked = multihop_search(index, corpus, questions, k=k, **mh)
    else:
        raise ValueError(name)
    return {e["_id"]: to_passages(r, corpus) for e, r in zip(examples, ranked)}


def cmd_build(args, cfg):
    t = time.time()
    paragraphs, stats = build_corpus(cfg)
    path = save_corpus(paragraphs, stats, cfg)
    print(f"corpus: {stats['corpus_size']} paragraphs ({stats['duplicates_removed']} duplicates removed) -> {path}")
    index = BM25Index.build(paragraphs, k1=args.k1, b=args.b)
    index.save(cfg)
    print(f"bm25 index saved ({time.time() - t:.0f}s)")


def cmd_retrieve(args, cfg):
    if args.split == "dev":
        if not args.confirm_frozen:
            raise SystemExit("Dev retrieval is only allowed after the methodology freeze. "
                             "Re-run with --confirm-frozen once configs are tagged.")
        log = resolve(cfg["paths"]["outputs_dir"]) / "dev_runs.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now(timezone.utc).isoformat()} retrieval {args.retriever} commit={git_commit()}\n")

    corpus = load_corpus(cfg)
    index = BM25Index.load(cfg)
    examples = load_examples(args.split, cfg)
    mh = {"beam": args.beam, "n2": args.n2, "lam": args.lam}

    t = time.time()
    passages = run_retriever(args.retriever, index, corpus, examples, args.k, mh)
    secs = time.time() - t

    out_dir = resolve(cfg["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.retriever}_{args.split}"
    (out_dir / f"passages_{stem}.json").write_text(json.dumps(passages, ensure_ascii=False), encoding="utf-8")

    stats = json.loads((out_dir / "corpus_stats.json").read_text(encoding="utf-8")) if (out_dir / "corpus_stats.json").exists() else {}
    config = {"system": args.retriever, "split": args.split, "n_questions": len(examples), "top_k": args.k,
              "corpus_size": index.n_docs, "corpus_dedup": stats.get("dedup_key"), "bm25": index.params,
              "multihop": mh if args.retriever == "improved" else None,
              "seconds": round(secs, 1), "git_commit": git_commit(),
              "date": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out_dir / f"config_{stem}.json").write_text(json.dumps(config, indent=1), encoding="utf-8")

    res = recall_at_k(passages, examples)
    (out_dir / f"recall_{stem}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote passages_{stem}.json ({len(passages)} questions, {secs:.0f}s)")
    print(format_table(res))


def cmd_recall(args, cfg):
    with open(args.passages, encoding="utf-8") as f:
        passages = json.load(f)
    res = recall_at_k(passages, load_examples(args.split, cfg))
    print(format_table(res))


def cmd_tune(args, cfg):
    corpus = load_corpus(cfg)
    index = BM25Index.load(cfg)
    examples = load_examples("train_dev", cfg)  # never dev
    rows = []
    base = run_retriever("bm25", index, corpus, examples, 20, None)
    r = recall_at_k(base, examples)["all"]
    rows.append({"retriever": "bm25", **{m: r[m] for m in r if "@" in m}})
    print(f"bm25: {SELECT_METRIC}={r[SELECT_METRIC]:.4f}")
    for beam, lam in itertools.product(args.beams, args.lams):
        mh = {"beam": beam, "n2": 20, "lam": lam}
        r = recall_at_k(run_retriever("improved", index, corpus, examples, 20, mh), examples)["all"]
        rows.append({"retriever": "improved", **mh, **{m: r[m] for m in r if "@" in m}})
        print(f"improved beam={beam} lam={lam}: {SELECT_METRIC}={r[SELECT_METRIC]:.4f}  both_gold@2={r['both_gold@2']:.4f}")
    best = max((x for x in rows if x["retriever"] == "improved"), key=lambda x: x[SELECT_METRIC])
    out = resolve(cfg["paths"]["outputs_dir"]) / "retrieval_tuning_train_dev.json"
    out.write_text(json.dumps({"select_metric": SELECT_METRIC, "best": best, "grid": rows}, indent=1), encoding="utf-8")
    print(f"best: beam={best['beam']} lam={best['lam']} -> set MULTIHOP_DEFAULTS in retrieval/run.py, saved {out.name}")


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--k1", type=float, default=1.5)
    b.add_argument("--b", type=float, default=0.75)

    r = sub.add_parser("retrieve")
    r.add_argument("--retriever", choices=["bm25", "improved"], default="bm25")
    r.add_argument("--split", choices=["train_dev", "dev"], default="train_dev")
    r.add_argument("--k", type=int, default=20)
    r.add_argument("--beam", type=int, default=MULTIHOP_DEFAULTS["beam"])
    r.add_argument("--n2", type=int, default=MULTIHOP_DEFAULTS["n2"])
    r.add_argument("--lam", type=float, default=MULTIHOP_DEFAULTS["lam"])
    r.add_argument("--confirm-frozen", action="store_true")

    c = sub.add_parser("recall")
    c.add_argument("passages")
    c.add_argument("--split", choices=["train_dev", "dev"], default="train_dev")

    t = sub.add_parser("tune")
    t.add_argument("--beams", type=int, nargs="+", default=[3, 5, 10])
    t.add_argument("--lams", type=float, nargs="+", default=[0.5, 1.0, 2.0])

    args = ap.parse_args()
    {"build": cmd_build, "retrieve": cmd_retrieve, "recall": cmd_recall, "tune": cmd_tune}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
