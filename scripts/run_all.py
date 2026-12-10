# whole system in one go: retrieval -> fine-tuned reader + prompted reader (CoT) + mistral -> router
#   python scripts/run_all.py --split train_dev --limit 200        (quick test, train_dev only)
#   python scripts/run_all.py --split train_dev                    (strategy table on all 2000)
#   python scripts/run_all.py --split dev                          (final run after the freeze)
#   stage 1 (bm25) is already saved, see the readme to rebuild it without running dev again
# the router is always fitted on train_dev, so --split dev also runs the readers on train_dev first
# every step is cached / skipped if it already ran
import argparse
import gzip
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"


def run(cmd):
    print(">>", " ".join(cmd))
    subprocess.run([sys.executable] + cmd, cwd=ROOT, check=True)


def passages_for(retriever, split):
    path = OUT / f"passages_{retriever}_{split}.json"
    gz = path.with_name(path.name + ".gz")
    if not path.exists() and gz.exists():
        # dev passages are kept gzipped in the repo
        with gzip.open(gz, "rb") as f, open(path, "wb") as g:
            shutil.copyfileobj(f, g)
    if not path.exists():
        run(["-m", "retrieval.run", "retrieve", "--retriever", retriever, "--split", split]
            + (["--confirm-frozen"] if split == "dev" else []))
    return path.relative_to(ROOT).as_posix()


def done(name):
    # a finished run can be in outputs/ or already copied to results/
    return any((d / name / "preds.json").exists() for d in (OUT, ROOT / "results"))


def readers(split, retriever, args):
    passages = passages_for(retriever, split)
    context = ["--condition", "passages", "--passages", passages, "--k", str(args.k)]
    limit = ["--limit", str(args.limit)] if args.limit else []
    tag = f"{retriever}_k{args.k}_{split}" + (f"_n{args.limit}" if args.limit else "")

    # fine-tuned reader (C) first, the router breaks ties towards it
    names = [f"all_finetuned_{tag}"]
    # the J6 train_dev runs were saved under their first names (full_J6_bm25_k10, full_J6_improved_k10)
    if split == "train_dev" and not args.limit and done(f"full_J6_{retriever}_k{args.k}"):
        names = [f"full_J6_{retriever}_k{args.k}"]
    if not done(names[0]):
        run(["scripts/run_reader.py", "--name", names[0], "--backend", "local", "--adapter", args.adapter,
             "--split", split, "--skip-done"] + limit + context)

    # prompted reader (B): same qwen base model, no adapter, chain-of-thought prompt
    names.append(f"all_cot_{tag}")
    if not done(names[-1]):
        run(["-m", "src.prompt_reader", "--strategy", "cot", "--run", names[-1], "--split", split]
            + (["--final"] if split == "dev" else []) + limit + context)

    # zero-shot ministral through the api
    if not args.no_mistral:
        names.append(f"all_mistral_{tag}")
        if not done(names[-1]):
            run(["scripts/run_reader.py", "--name", names[-1], "--backend", "mistral", "--model", args.mistral_model,
                 "--split", split, "--skip-done"] + limit + context)
    return names, passages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train_dev", choices=["train_dev", "dev"])
    ap.add_argument("--retriever", default="improved", choices=["improved", "bm25"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--k", type=int, default=10, help="top k retrieved passages")
    ap.add_argument("--adapter", default="adapters/J6_smart_abstain_cmp")
    ap.add_argument("--mistral-model", default="ministral-3b-2512")
    ap.add_argument("--no-mistral", action="store_true", help="skip the mistral reader (no api key)")
    args = ap.parse_args()

    train, train_passages = readers("train_dev", args.retriever, args)
    tag = f"{args.retriever}_k{args.k}" + (f"_n{args.limit}" if args.limit else "")
    # strategy table on train_dev (router scored with 5-fold cross-validation)
    run(["scripts/strategies.py"] + train + ["--passages", train_passages, "--k", str(args.k),
                                             "--save", f"outputs/strategies_{tag}.json"])
    if args.split == "dev":
        dev, dev_passages = readers("dev", args.retriever, args)
        # router fitted on train_dev only, applied once to dev
        run(["scripts/final_dev.py", "--train"] + train + ["--train-passages", train_passages,
             "--dev"] + dev + ["--dev-passages", dev_passages, "--k", str(args.k),
             "--name", f"final_dev_{tag}"])
        print("final predictions:", f"outputs/final_dev_{tag}/preds.json")


if __name__ == "__main__":
    main()
