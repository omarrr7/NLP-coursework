# picks 2000 train questions (same bridge/comparison ratio) that we keep for tuning.
# already committed in splits/, only rerun with --force
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, resolve
from src.data import load_split


def main():
    cfg = load_config()
    out = resolve(cfg["train_dev"]["ids_file"])
    if out.exists() and "--force" not in sys.argv:
        print(out, "already exists")
        return

    train = load_split("train", cfg)
    ids, types = list(train["id"]), list(train["type"])
    by_type = defaultdict(list)
    for qid, t in zip(ids, types):
        by_type[t].append(qid)

    size = cfg["train_dev"]["size"]
    rng = random.Random(cfg["seed"])
    picked = []
    for t in sorted(by_type):
        k = round(size * len(by_type[t]) / len(ids))
        picked += rng.sample(sorted(by_type[t]), k)
    picked.sort()

    picked_set = set(picked)
    counts = Counter(t for qid, t in zip(ids, types) if qid in picked_set)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"seed": cfg["seed"], "source_split": "train", "size": len(picked),
                   "type_counts": dict(counts), "train_total": len(ids), "ids": picked}, f, indent=1)
    print(f"saved {len(picked)} ids {dict(counts)}")


if __name__ == "__main__":
    main()
