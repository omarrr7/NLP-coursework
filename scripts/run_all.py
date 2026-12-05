# whole system in one go: retrieval -> prompted reader + fine-tuned reader -> hybrid
#   python scripts/run_all.py --split train_dev --limit 200 --context hotpot     (test without retrieval)
#   python scripts/run_all.py --split dev --passages outputs/passages_dev.json   (final run after the freeze)
# every step is cached / skipped if it already ran with the same settings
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
    ap.add_argument("--adapter", default="adapters/J6_smart_abstain_cmp")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-prompted", action="store_true", help="skip the mistral reader (no api key)")
    args = ap.parse_args()

    tag = args.tag or f"{args.split}_{args.context}" + (f"_{args.limit}" if args.limit else "")
    common = ["--split", args.split, "--skip-done"] + (["--limit", str(args.limit)] if args.limit else [])

    # ============================================
    # RETRIEVAL
    # ============================================
    if args.context == "passages":
        passages = args.passages or f"outputs/passages_{args.split}.json"
        if not (ROOT / passages).exists():
            retrieve = ROOT / "scripts" / "retrieve.py"
            if not retrieve.exists():
                sys.exit(f"no {passages} and no scripts/retrieve.py yet (retrieval is person A's part)")
            run(["scripts/retrieve.py", "--split", args.split, "--out", passages])
        common += ["--condition", "passages", "--passages", passages]

    # ============================================
    # READERS
    # ============================================
    names = []
    if not args.no_prompted:
        names.append(f"all_mistral_{tag}")
        run(["scripts/run_reader.py", "--name", names[-1], "--backend", "mistral"] + common)
    names.append(f"all_finetuned_{tag}")
    run(["scripts/run_reader.py", "--name", names[-1], "--backend", "local", "--adapter", args.adapter] + common)

    # ============================================
    # HYBRID
    # ============================================
    # fine-tuned reader first, falls back to the other one when it abstains (placeholder until we pick the strategy)
    if len(names) > 1:
        run(["scripts/combine_runs.py", names[1], names[0], "--save", tag, "--strategy", "fallback"])
    print("done:", ", ".join(f"outputs/{n}" for n in names))


if __name__ == "__main__":
    main()
