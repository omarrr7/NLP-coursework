# Person A: retrieval entry point.
#
#   python -m retrieval.run build                                 # pooled corpus + BM25 index (once)
#   python -m retrieval.run retrieve --retriever bm25 --split train_dev
#   python -m retrieval.run tune                                  # link-following settings, train_dev only
#   python -m retrieval.run retrieve --retriever improved --split train_dev
#   python -m retrieval.run recall outputs/passages_bm25_train_dev.json --split train_dev
#   python -m retrieval.run retrieve --retriever bm25 --split dev --confirm-frozen   # after the freeze only
#
# Retrievers:
#   bm25      BM25 over the pooled corpus (baseline)
#   improved  BM25 + title-link following for the second hop (retrieval/multihop.py: link_search)
#   expand    first two-hop attempt, whole-paragraph query expansion (ablation / negative result)
#
# Output (agreed format): outputs/passages_{retriever}_{split}.json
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
from .multihop import TitleLinker, expansion_search, link_search
from .recall import format_table, recall_at_k

# frozen settings, picked with `tune` on train_dev (both_gold@10)
LINK_DEFAULTS = {"beam": 3, "per_doc": 2, "min_tokens": 2}
EXPAND_DEFAULTS = {"beam": 5, "n2": 20, "lam": 1.0}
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


def run_retriever(name, index, corpus, examples, k, params=None, linker=None):
    questions = [e["question"] for e in examples]
    if name == "bm25":
        docs, scores = index.search(questions, k)
        ranked = [list(zip(docs[i].tolist(), scores[i].tolist())) for i in range(len(examples))]
    elif name == "improved":
        p = {**LINK_DEFAULTS, **(params or {})}
        linker = linker or TitleLinker(corpus, min_tokens=p["min_tokens"])
        ranked = link_search(index, corpus, linker, questions, k=k, beam=p["beam"], per_doc=p["per_doc"])
    elif name == "expand":
        ranked = expansion_search(index, corpus, questions, k=k, **{**EXPAND_DEFAULTS, **(params or {})})
    else:
        raise ValueError(name)
    return {e["_id"]: to_passages(r, corpus) for e, r in zip(examples, ranked)}


def retriever_params(args):
    if args.retriever == "improved":
        p = dict(LINK_DEFAULTS)
        for key in ("beam", "per_doc", "min_tokens"):
            if getattr(args, key) is not None:
                p[key] = getattr(args, key)
        return p
    if args.retriever == "expand":
        p = dict(EXPAND_DEFAULTS)
        for key in ("beam", "n2", "lam"):
            if getattr(args, key) is not None:
                p[key] = getattr(args, key)
        return p
    return None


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
    params = retriever_params(args)

    t = time.time()
    passages = run_retriever(args.retriever, index, corpus, examples, args.k, params)
    secs = time.time() - t

    out_dir = resolve(cfg["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.retriever}_{args.split}"
    (out_dir / f"passages_{stem}.json").write_text(json.dumps(passages, ensure_ascii=False), encoding="utf-8")

    stats_file = out_dir / "corpus_stats.json"
    stats = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.exists() else {}
    config = {"system": args.retriever, "split": args.split, "n_questions": len(examples), "top_k": args.k,
              "corpus_size": index.n_docs, "corpus_dedup": stats.get("dedup_key"), "bm25": index.params,
              "params": params, "seconds": round(secs, 1), "git_commit": git_commit(),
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


def _metrics(r):
    return {m: r[m] for m in r if "@" in m}


def cmd_tune(args, cfg):
    corpus = load_corpus(cfg)
    index = BM25Index.load(cfg)
    examples = load_examples("train_dev", cfg)  # never dev
    rows = []
    r = recall_at_k(run_retriever("bm25", index, corpus, examples, 20), examples)["all"]
    rows.append({"retriever": "bm25", **_metrics(r)})
    print(f"bm25: {SELECT_METRIC}={r[SELECT_METRIC]:.4f}", flush=True)

    if args.retriever == "improved":
        grid = [{"min_tokens": m, "beam": b, "per_doc": p}
                for m in args.min_tokens for b in args.beams for p in args.per_docs]
        linkers = {}
        for g in grid:
            if g["min_tokens"] not in linkers:
                linkers[g["min_tokens"]] = TitleLinker(corpus, min_tokens=g["min_tokens"])
            r = recall_at_k(run_retriever("improved", index, corpus, examples, 20, g, linkers[g["min_tokens"]]),
                            examples)["all"]
            rows.append({"retriever": "improved", **g, **_metrics(r)})
            print(f"improved {g}: {SELECT_METRIC}={r[SELECT_METRIC]:.4f}  both_gold@2={r['both_gold@2']:.4f}",
                  flush=True)
    else:
        for beam, lam in itertools.product(args.beams, args.lams):
            g = {"beam": beam, "n2": 20, "lam": lam}
            r = recall_at_k(run_retriever("expand", index, corpus, examples, 20, g), examples)["all"]
            rows.append({"retriever": "expand", **g, **_metrics(r)})
            print(f"expand {g}: {SELECT_METRIC}={r[SELECT_METRIC]:.4f}", flush=True)

    best = max((x for x in rows if x["retriever"] == args.retriever), key=lambda x: x[SELECT_METRIC])
    out = resolve(cfg["paths"]["outputs_dir"]) / f"retrieval_tuning_{args.retriever}_train_dev.json"
    out.write_text(json.dumps({"select_metric": SELECT_METRIC, "best": best, "grid": rows}, indent=1),
                   encoding="utf-8")
    settings = {k: v for k, v in best.items() if "@" not in k and k != "retriever"}
    print(f"best: {settings} -> frozen defaults in retrieval/run.py, saved {out.name}")


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--k1", type=float, default=1.5)
    b.add_argument("--b", type=float, default=0.75)

    r = sub.add_parser("retrieve")
    r.add_argument("--retriever", choices=["bm25", "improved", "expand"], default="bm25")
    r.add_argument("--split", choices=["train_dev", "dev"], default="train_dev")
    r.add_argument("--k", type=int, default=20)
    r.add_argument("--beam", type=int, help="hop-1 paragraphs to expand (improved, expand)")
    r.add_argument("--per-doc", dest="per_doc", type=int, help="links kept per paragraph (improved)")
    r.add_argument("--min-tokens", dest="min_tokens", type=int, help="shortest title to link, in words (improved)")
    r.add_argument("--n2", type=int, help="hop-2 results per query (expand)")
    r.add_argument("--lam", type=float, help="hop-2 weight (expand)")
    r.add_argument("--confirm-frozen", action="store_true")

    c = sub.add_parser("recall")
    c.add_argument("passages")
    c.add_argument("--split", choices=["train_dev", "dev"], default="train_dev")

    t = sub.add_parser("tune")
    t.add_argument("--retriever", choices=["improved", "expand"], default="improved")
    t.add_argument("--beams", type=int, nargs="+", default=None)
    t.add_argument("--per-docs", dest="per_docs", type=int, nargs="+", default=[1, 2])
    t.add_argument("--min-tokens", dest="min_tokens", type=int, nargs="+", default=[1, 2])
    t.add_argument("--lams", type=float, nargs="+", default=[0.5, 1.0, 2.0])

    args = ap.parse_args()
    if args.cmd == "tune" and args.beams is None:
        args.beams = [1, 2, 3, 5] if args.retriever == "improved" else [3, 5, 10]
    {"build": cmd_build, "retrieve": cmd_retrieve, "recall": cmd_recall, "tune": cmd_tune}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
