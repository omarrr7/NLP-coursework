# whole system in one go: retrieval -> fine-tuned reader + prompted reader + mistral baseline -> hybrid
#   python scripts/run_all.py --split train_dev --limit 200 --context hotpot     (test without retrieval)
#   python scripts/run_all.py --split dev --passages outputs/passages_bm25_dev.json   (final run after the freeze)
# every step is cached / skipped if it already ran
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd):
    print(">>", " ".join(cmd))
    subprocess.run([sys.executable] + cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train_dev", choices=["train_dev", "dev"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--context", default="passages", choices=["passages", "hotpot"])
    ap.add_argument("--passages", help="retrieval output, made by person A's retrieval script if not given")
    ap.add_argument("--k", type=int, default=10, help="top k retrieved passages")
    ap.add_argument("--adapter", default="adapters/J6_smart_abstain_cmp")
    ap.add_argument("--mistral-model", default="ministral-3b-2512")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-mistral", action="store_true", help="skip the mistral baseline (no api key)")
    ap.add_argument("--strategy", default="vote", help="what the hybrid saves: vote, fallback or oracle")
    args = ap.parse_args()

    tag = args.tag or f"{args.split}_{args.context}" + (f"_{args.limit}" if args.limit else "")
    limit = ["--limit", str(args.limit)] if args.limit else []
    context = []

    # ============================================
    # RETRIEVAL (A)
    # ============================================
    if args.context == "passages":
        passages = args.passages or f"outputs/passages_bm25_{args.split}.json"
        if not (ROOT / passages).exists():
            run(["-m", "retrieval.run", "retrieve", "--retriever", "bm25", "--split", args.split]
                + (["--confirm-frozen"] if args.split == "dev" else []))
        context = ["--condition", "passages", "--passages", passages, "--k", str(args.k)]

    # ============================================
    # READERS
    # ============================================
    out = ROOT / "outputs"
    # fine-tuned reader (C) first, the hybrid uses it as the main reader
    names = [f"all_finetuned_{tag}"]
    run(["scripts/run_reader.py", "--name", names[0], "--backend", "local", "--adapter", args.adapter,
         "--split", args.split, "--skip-done"] + limit + context)

    # prompted reader (B): same qwen base model, no adapter
    names.append(f"all_prompted_{tag}")
    if not (out / names[-1] / "preds.json").exists():
        run(["-m", "src.prompt_reader", "--run", names[-1], "--split", args.split]
            + (["--final"] if args.split == "dev" else []) + limit + context)

    # zero-shot mistral, the baseline from the proposal
    if not args.no_mistral:
        names.append(f"all_mistral_{tag}")
        run(["scripts/run_reader.py", "--name", names[-1], "--backend", "mistral", "--model", args.mistral_model,
             "--split", args.split, "--skip-done"] + limit + context)

    # ============================================
    # HYBRID
    # ============================================
    strategy = args.strategy if len(names) > 2 or args.strategy != "vote" else "fallback"
    run(["scripts/combine_runs.py"] + names + ["--save", tag, "--strategy", strategy])
    print("done:", ", ".join(f"outputs/{n}" for n in names), f"outputs/hybrid_{tag}")


if __name__ == "__main__":
    main()
