import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor

from .evaluate import abstain_scores
from .reader_format import build_user_message, parse_output
from .sft_data import make_context


# condition: hotpot (the 10 given paragraphs), clean, noisy, missing_hop, no_gold, or passages (retrieval output)
# clean/noisy/missing_hop use the gold labels so on dev they're only for analysis after the freeze
def contexts_for(examples, condition, sft_cfg, seed, k=None, passages=None):
    if condition == "hotpot":
        return {ex["_id"]: [(t, s) for t, s in ex["context"]] for ex in examples}
    if condition == "passages":
        # evidence ids have to match hotpot's own sentence numbers, so text alone isn't enough
        for qid, ps in passages.items():
            if any("sentences" not in p for p in ps):
                raise ValueError(f"passages for {qid} need the original hotpot 'sentences' list")
        # passages are ranked best first, --k keeps the top k
        return {ex["_id"]: [(p["title"], p["sentences"]) for p in passages[ex["_id"]][:k]] for ex in examples}
    cfg = dict(sft_cfg)
    if k is not None:
        cfg["noisy_k"] = [k]
        cfg["missing_hop_k"] = [k]
    contexts = {ex["_id"]: make_context(ex, condition, cfg, f"eval{seed}")[0] for ex in examples}
    # a question only has 8 distractors, so for 9 or 10 the rest come from other questions
    if k is not None and k > 8 and condition in ("missing_hop", "no_gold"):
        pool = [(t, s) for ex in examples for t, s in ex["context"]]
        for ex in examples:
            ps = contexts[ex["_id"]]
            gold_titles = {t for t, _ in ex["supporting_facts"]}
            need = k - sum(t not in gold_titles for t, _ in ps)
            if need > 0:
                own = {t for t, _ in ex["context"]}
                rng = random.Random(f"eval{seed}|{ex['_id']}|topup")
                for p in rng.sample([p for p in pool if p[0] not in own], need):
                    ps.insert(rng.randrange(len(ps) + 1), p)
    return contexts


def run_reader(llm, examples, contexts, model=None, target="evidence", workers=4, **params):
    prompts = [[{"role": "user", "content": build_user_message(ex["question"], contexts[ex["_id"]], target)}]
               for ex in examples]

    if hasattr(llm, "chat_batch"):  # local model
        outs = llm.chat_batch(prompts)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outs = list(pool.map(lambda m: llm.chat(m, model=model, **params), prompts))

    rows = []
    for ex, out in zip(examples, outs):
        parsed = parse_output(out["text"], contexts[ex["_id"]])
        rows.append({"_id": ex["_id"], "raw": out["text"], **parsed,
                     "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
                     "cached": out["cached"]})
    return rows


def to_prediction(rows):
    return {"answer": {r["_id"]: r["answer"] for r in rows},
            "sp": {r["_id"]: r["sp"] for r in rows}}


def summarise(rows):
    n = len(rows) or 1
    return {
        "n": len(rows),
        "format_ok_rate": sum(r["format_ok"] for r in rows) / n,
        "abstain_rate": sum(r["abstained"] for r in rows) / n,
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "from_cache": sum(r["cached"] for r in rows),
    }


def save_run(out_dir, rows, metrics, run_info):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "preds.json", "w") as f:
        json.dump(to_prediction(rows), f, ensure_ascii=False)
    with open(out_dir / "raw.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {**run_info, **summarise(rows), "metrics": metrics}
    if rows and "answerable" in rows[0]:
        summary["abstain"] = abstain_scores(rows)
        # easier to read than raw.jsonl
        with open(out_dir / "answers.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["_id", "question", "gold", "answer", "em", "abstained", "answerable", "dropped", "raw"])
            for r in rows:
                w.writerow([r["_id"], r["question"], r["gold"], r["answer"], int(r["em"]), int(r["abstained"]),
                            int(r["answerable"]), r["dropped"], r["raw"].replace("\n", " | ")])
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
