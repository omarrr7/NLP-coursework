# add the abstain scores + answers.csv to older runs
#   python scripts/rescore_runs.py
#   python scripts/rescore_runs.py "qwen3b_*missing_hop*"
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, resolve
from src.data import load_examples
from src.evaluate import add_labels, score
from src.reader import contexts_for, save_run, summarise, to_prediction
from src.reader_format import parse_output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?", default="*")
    args = ap.parse_args()

    cfg = load_config()
    out_root = resolve(cfg["paths"]["outputs_dir"])
    examples_by_split = {}

    for summary_file in sorted(out_root.glob(f"{args.pattern}/summary.json")):
        out = summary_file.parent
        s = json.load(open(summary_file))
        if s["condition"] == "passages":
            print("skip", out.name, "(passages)")
            continue
        if s["split"] not in examples_by_split:
            examples_by_split[s["split"]] = {ex["_id"]: ex for ex in load_examples(s["split"], cfg)}
        rows = [json.loads(l) for l in open(out / "raw.jsonl")]
        examples = [examples_by_split[s["split"]][r["_id"]] for r in rows]
        contexts = contexts_for(examples, s["condition"], cfg["sft"], cfg["seed"], k=s["k"])

        # make sure we rebuilt the same contexts the run used
        for r in rows:
            assert parse_output(r["raw"], contexts[r["_id"]])["sp"] == r["sp"], (out.name, r["_id"])

        add_labels(rows, examples, contexts)
        metrics = score(to_prediction(rows), examples)
        info = {k: v for k, v in s.items() if k not in summarise(rows) and k not in ("metrics", "abstain")}
        save_run(out, rows, metrics, info)

        a = json.load(open(summary_file))["abstain"]
        print(f"{out.name:42s} EM {metrics['em']:.3f}  answerable {a['answerable_rate']:.0%}  "
              f"cov {a['coverage']:.0%}  selEM {a['selective_em']:.3f}  "
              f"abst P/R {a['abstain_precision']:.2f}/{a['abstain_recall']:.2f}  EM+abst {a['em_abstain']:.3f}")


if __name__ == "__main__":
    main()
