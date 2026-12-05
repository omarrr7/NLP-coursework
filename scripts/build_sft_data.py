# writes data/sft/<job>/train.jsonl, val.jsonl, train_meta.jsonl and manifest.json
# python scripts/build_sft_data.py  (or give job names to only build some)
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, resolve
from src.data import load_examples
from src.sft_data import JOBS, assign_kinds, build_job, sample_questions


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def approx_tokens(records):
    return sum(len(m["content"]) for r in records for m in r["messages"]) // 4


def main():
    cfg = load_config()
    sft, seed = cfg["sft"], cfg["seed"]
    jobs = sys.argv[1:] or list(JOBS)

    train_fit = load_examples("train_fit", cfg)
    train_qs, val_qs = sample_questions(train_fit, sft["n_train"], sft["n_val"], seed)
    kinds_train = assign_kinds([e["_id"] for e in train_qs], sft, seed)
    kinds_val = assign_kinds([e["_id"] for e in val_qs], sft, seed + 1)
    qid_hash = hashlib.sha1(",".join(e["_id"] for e in train_qs).encode()).hexdigest()[:12]

    for job in jobs:
        out = resolve(sft["out_dir"]) / job
        out.mkdir(parents=True, exist_ok=True)
        n = JOBS[job].get("n", len(train_qs))
        train, meta = build_job(job, train_qs[:n], kinds_train, sft, seed)
        val, _ = build_job(job, val_qs, kinds_val, sft, seed)
        write_jsonl(out / "train.jsonl", train)
        write_jsonl(out / "val.jsonl", val)
        write_jsonl(out / "train_meta.jsonl", meta)

        manifest = {"job": job, **JOBS[job], "seed": seed, "n_train": len(train), "n_val": len(val),
                    "train_question_ids_sha1": qid_hash,
                    "context_types": dict(Counter(m["kind"] for m in meta)),
                    "question_types": dict(Counter(m["type"] for m in meta)),
                    "missing_hop_target": JOBS[job].get("missing_target", sft["missing_hop_target"]),
                    "approx_train_tokens": approx_tokens(train)}
        with open(out / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=1)
        print(f"{job}: {len(train)} train, {len(val)} val, ~{manifest['approx_train_tokens']:,} tokens, {manifest['context_types']}")


if __name__ == "__main__":
    main()
