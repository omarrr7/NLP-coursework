# run a reader on train_dev (or dev) and score it, results go to outputs/<name>/
#   python scripts/run_reader.py --name mistral_zeroshot --limit 200
#   python scripts/run_reader.py --name qwen3b_J1 --backend local --adapter adapters/J1_main
#   python scripts/run_reader.py --name qwen3b_J1_noisy8 --backend local --adapter adapters/J1_main --condition noisy --k 8
import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, resolve
from src.data import load_examples
from src.evaluate import add_labels, score
from src.llm import MistralChat
from src.reader import contexts_for, run_reader, save_run, to_prediction


ROOT = Path(__file__).resolve().parent.parent


# changes if the args, config, model/adapter or the prompt/context code change
def fingerprint(args, cfg, model_name):
    h = hashlib.sha1()
    a = {k: v for k, v in vars(args).items() if k not in ("workers", "skip_done")}
    h.update(json.dumps([a, cfg, model_name], sort_keys=True).encode())
    for f in ["src/reader_format.py", "src/reader.py", "src/sft_data.py"]:
        h.update((ROOT / f).read_bytes())
    if args.passages:
        h.update(Path(args.passages).read_bytes())
    return h.hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="train_dev", choices=["train_dev", "dev"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--condition", default="hotpot", choices=["hotpot", "clean", "noisy", "missing_hop", "no_gold", "passages"])
    ap.add_argument("--k", type=int)
    ap.add_argument("--passages")
    ap.add_argument("--backend", default="mistral", choices=["mistral", "local"])
    ap.add_argument("--model")
    ap.add_argument("--adapter")
    ap.add_argument("--target", default="evidence", choices=["evidence", "answer"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    if args.split == "dev" and args.condition in ("clean", "noisy", "missing_hop"):
        print("warning: this uses gold labels on dev, only ok for analysis after the freeze")
    if args.split == "dev":
        # every dev run is logged, same file as the dev retrieval
        with open(resolve(cfg["paths"]["outputs_dir"]) / "dev_runs.log", "a") as f:
            f.write(f"{datetime.now(timezone.utc).isoformat()} reader {args.name}\n")

    if args.backend == "local":
        from src.local_llm import LocalChat
        llm = LocalChat(cfg, base_model=args.model, adapter=args.adapter)
        model_name, decoding = llm.name, {"greedy": True, "max_new_tokens": llm.max_new_tokens}
    else:
        llm = MistralChat(cfg)
        model_name = args.model or cfg["mistral"]["model"]
        decoding = {"temperature": cfg["mistral"]["temperature"], "max_tokens": cfg["mistral"]["max_tokens"]}

    out = resolve(cfg["paths"]["outputs_dir"]) / args.name
    fp = fingerprint(args, cfg, model_name)
    done = out / "summary.json"
    if args.skip_done and done.exists() and json.load(open(done)).get("fingerprint") == fp:
        print(args.name, "already done")
        return

    examples = load_examples(args.split, cfg)
    if args.limit:
        examples = sorted(random.Random(cfg["seed"]).sample(examples, args.limit), key=lambda e: e["_id"])
    passages = json.load(open(args.passages)) if args.passages else None
    contexts = contexts_for(examples, args.condition, cfg["sft"], cfg["seed"], k=args.k, passages=passages)

    rows = run_reader(llm, examples, contexts, model=args.model, target=args.target, workers=args.workers)

    add_labels(rows, examples, contexts)
    metrics = score(to_prediction(rows), examples)
    info = {"name": args.name, "split": args.split, "condition": args.condition, "k": args.k,
            "backend": args.backend, "model": model_name, "adapter": args.adapter,
            "target": args.target, "decoding": decoding, "fingerprint": fp}
    save_run(out, rows, metrics, info)

    s = json.load(open(out / "summary.json"))
    print(f"{args.name}: EM {metrics['em']:.3f}  F1 {metrics['f1']:.3f}  sp F1 {metrics['sp_f1']:.3f}  "
          f"format ok {s['format_ok_rate']:.0%}  abstain {s['abstain_rate']:.0%}")
    a = s["abstain"]
    print(f"answerable {a['answerable_rate']:.0%}  coverage {a['coverage']:.0%}  selective EM {a['selective_em']:.3f}  "
          f"abstain P/R {a['abstain_precision']:.2f}/{a['abstain_recall']:.2f}  EM+abstain {a['em_abstain']:.3f}")
    print(f"tokens in {s['prompt_tokens']:,} out {s['completion_tokens']:,}, "
          f"{llm.usage['calls']} new calls, {llm.usage['cached']} cached")


if __name__ == "__main__":
    main()
