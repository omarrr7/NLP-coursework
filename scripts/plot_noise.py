# EM vs number of distractors for a few readers, from the saved summary.json files
#   python scripts/plot_noise.py --out noise.pdf
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, resolve

READERS = [("qwen3b_zeroshot", "Qwen2.5-3B zero-shot"), ("qwen3b_J1", "J1 (abstain on missing hop)"),
           ("qwen3b_J5_smart_abstain", "J5"), ("qwen3b_J6_smart_abstain_cmp", "J6")]
CONDITIONS = [(0, "clean"), (2, "noisy2"), (4, "noisy4"), (8, "noisy8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="noise.pdf")
    args = ap.parse_args()

    out_root = resolve(load_config()["paths"]["outputs_dir"])
    plt.figure(figsize=(3.3, 2.4))
    for prefix, label in READERS:
        xs, ys = [], []
        for k, cond in CONDITIONS:
            f = out_root / f"{prefix}_{cond}" / "summary.json"
            if f.exists():
                xs.append(k)
                ys.append(json.load(open(f))["metrics"]["em"])
        plt.plot(xs, ys, marker="o", markersize=3, label=label)
    plt.xticks([0, 2, 4, 8])
    plt.xlabel("distractors added")
    plt.ylabel("EM")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(args.out, bbox_inches="tight")
    print("saved", args.out)


if __name__ == "__main__":
    main()
