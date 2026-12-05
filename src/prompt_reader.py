#prompting reader: question + passages -> short answer
#Qwen2.5-3B-Instruct on the gpu, no adapter (the same 4-bit base model as C's fine-tuned reader)
#python -m src.prompt_reader --limit 20 --dry-run
#python -m src.prompt_reader --limit 200 --condition noisy --k 8      #same contexts as C's runs
#python -m src.prompt_reader --limit 200 --strategy closedbook         #no passages at all
#python -m src.prompt_reader --passages data/passages.json --k 10     #retrieved passages
import argparse
import json
import random
import re
import sys
import time
from datetime import datetime

from .config import ROOT, load_config, resolve
from .data import load_examples
from .evaluate import per_question, score
from .passages import format_passages, load_passages

#start of every run folder name. the model is lora.base_model in config.yaml (shared with C)
TAG = "qwen3b"
#hotpot/clean/noisy/missing_hop are built by C's code from the gold labels, passages = a retrieval file
CONDITIONS = ["hotpot", "clean", "noisy", "missing_hop", "passages"]
#"yes"/"no" alone or before an explanation ("Yes, both are American"),
#but not titles that start with the word ("No Country for Old Men", "Yes Minister")
YES_NO = re.compile(r"^(yes|no)\s*(?:$|[,;:]|\.\s*$|\.\s+[A-Z])", re.I)


#model reply -> the short answer that gets scored. used by every strategy, so strategies only differ in the prompt
def clean_answer(text):
    #keep what comes after the last "Answer:" (CoT reasoning comes before it), ** bold allowed
    parts = re.split(r"\**\banswer\**\s*:\**", text, flags=re.I)
    tail = parts[-1] if len(parts) > 1 else text
    lines = [l.strip() for l in tail.splitlines() if l.strip()]
    if not lines:
        return ""
    #drop "The answer is", then bold/backticks
    a = re.sub(r"^(the )?(final )?answer is:?\s+", "", lines[0].strip("*` "), flags=re.I)
    a = a.strip("*` ")
    #hotpot's yes/no gold answers are one word
    m = YES_NO.match(a)
    if m:
        return m.group(1).lower()
    if len(a) > 1 and (a[0], a[-1]) in {('"', '"'), ("'", "'"), ("“", "”")}:
        a = a[1:-1]
    #EM ignores case and punctuation anyway, the full stop only matters for printing
    return a.rstrip(" .")


#one text file per strategy in prompts/, so a new strategy needs no code
def load_template(strategy):
    return (ROOT / "prompts" / f"{strategy}.txt").read_text()


#closed-book templates have no {passages} slot
def uses_passages(template):
    return "{passages}" in template


#replace() and not format(): passages can contain { }
def build_prompt(template, question, passages):
    if not uses_passages(template):  #closed-book
        return template.replace("{question}", question).strip()
    head, tail = template.split("{passages}")
    return (head.replace("{question}", question) + format_passages(passages) + tail.replace("{question}", question)).strip()


#fixed random sample, so --limit 200 gives the same 200 questions as C's runs every time
def pick_examples(examples, limit, seed):
    if not limit or limit >= len(examples):
        return examples
    return random.Random(seed).sample(examples, limit)


#all questions in batches on the gpu. k cuts a retrieval file to its top k.
#no per-question time: a batch takes as long as its longest answer
def run(examples, passages, template, llm, k=None, max_tokens=None, temperature=0.0):
    def prompt_for(ex):
        ps = passages[ex["_id"]] if passages is not None else []
        return build_prompt(template, ex["question"], ps[:k] if k else ps)

    outs = llm.chat_batch([[{"role": "user", "content": prompt_for(ex)}] for ex in examples],
                          max_new_tokens=max_tokens, temperature=temperature)
    return [{"_id": ex["_id"], "question": ex["question"], "gold": ex["answer"], "type": ex["type"],
             "answer": clean_answer(r["text"]), "response": r["text"], "seconds": None, "cached": r["cached"],
             "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"]}
            for ex, r in zip(examples, outs)]


#official EM/F1 (all and per question type), empty answers, tokens and time per question
def summarise(rows, examples):
    pred = {"answer": {r["_id"]: r["answer"] for r in rows}, "sp": {}}

    #score only the questions we ran, not the whole split
    def em_f1(exs):
        m = score(pred, exs)
        return {"n": len(exs), "em": round(m["em"], 4), "f1": round(m["f1"], 4)}

    out = em_f1(examples)
    out["by_type"] = {t: em_f1([e for e in examples if e["type"] == t]) for t in sorted({e["type"] for e in examples})}
    out["empty"] = sum(not r["answer"] for r in rows)
    out["prompt_tokens"] = sum(r.get("prompt_tokens", 0) for r in rows)
    out["completion_tokens"] = sum(r.get("completion_tokens", 0) for r in rows)
    secs = sorted(r["seconds"] for r in rows if r.get("seconds") is not None)
    if secs:
        out["seconds_p50"], out["seconds_p95"] = secs[len(secs) // 2], secs[min(len(secs) - 1, int(len(secs) * 0.95))]
    return pred, out


#same seed and code as C's runner, so both readers see the same paragraphs in the same order
def condition_passages(examples, condition, k, cfg, path=None):
    if condition == "passages":
        return load_passages(path, [e["_id"] for e in examples])
    from .reader import contexts_for  #C's
    ctx = contexts_for(examples, condition, cfg["sft"], cfg["seed"], k=k)
    return {q: [{"title": t, "sentences": list(s), "rank": i} for i, (t, s) in enumerate(ps, 1)]
            for q, ps in ctx.items()}


#part of the run folder name, e.g. noisy8, missing_hop8, k10, nopassages
def source_tag(template, condition, k):
    if not uses_passages(template):
        return "nopassages"
    if condition == "passages":
        return f"k{k or 'all'}"
    return f"{condition}{k}" if condition in ("noisy", "missing_hop") else condition


#message for options that don't fit together, None if fine. also fills in the default condition
def check_args(args, template):
    if args.split == "dev" and not args.final:
        return "dev is only for the final run after the freeze, add --final"
    if not uses_passages(template):
        if args.passages or args.condition or args.k:
            return f"{args.strategy} uses no passages, drop --passages / --condition / --k"
        return None
    if args.condition is None:
        args.condition = "passages" if args.passages else "hotpot"
    if (args.condition == "passages") != bool(args.passages):
        return "--condition passages and --passages go together"
    if args.condition in ("noisy", "missing_hop") and not args.k:
        return f"--condition {args.condition} needs --k (number of distractors, e.g. 8)"
    if args.condition in ("hotpot", "clean") and args.k:
        return f"--k does nothing with --condition {args.condition}"
    return None


#command line: build the prompts, call the model, score, save the run folder
def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="zeroshot")
    ap.add_argument("--split", default="train_dev", choices=["train_dev", "dev"])
    ap.add_argument("--condition", choices=CONDITIONS,
                    help="hotpot (default, the 10 given paragraphs), clean, noisy, missing_hop (C's code) or passages")
    ap.add_argument("--passages", help="retrieved passages.json (goes with --condition passages)")
    ap.add_argument("--k", type=int, help="noisy/missing_hop: number of distractors. passages: keep the top k")
    ap.add_argument("--limit", type=int, help="random sample of this many questions (fixed seed)")
    ap.add_argument("--max-tokens", type=int, default=cfg["local"]["max_new_tokens"],
                    help="answer length limit, default 64 (config.yaml). CoT needs more")
    ap.add_argument("--run", help="run name, default is built from the options")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the first prompt, no api call")
    ap.add_argument("--final", action="store_true", help="needed for --split dev, only after the freeze")
    args = ap.parse_args()

    template = load_template(args.strategy)
    problem = check_args(args, template)
    if problem:
        sys.exit(problem)
    if args.split == "dev" and args.condition in ("clean", "noisy", "missing_hop"):
        print("warning: this condition uses gold labels on dev, only ok for analysis after the freeze")
    examples = pick_examples(load_examples(args.split, cfg), args.limit, cfg["seed"])
    passages = None
    if uses_passages(template):
        passages = condition_passages(examples, args.condition, args.k, cfg, args.passages)
    #only a retrieval file gets cut to the top k, for the conditions k is the number of distractors
    cut = args.k if args.condition == "passages" else None

    if args.dry_run:
        ex = examples[0]
        ps = passages[ex["_id"]] if passages is not None else []
        print(build_prompt(template, ex["question"], ps[:cut] if cut else ps))
        return

    source = source_tag(template, args.condition, args.k)
    name = args.run or f"{TAG}_{args.strategy}_{source}_{args.split}" + (f"_n{args.limit}" if args.limit else "")
    out = resolve(cfg["paths"]["outputs_dir"]) / name
    if out.exists() and not args.overwrite:
        sys.exit(f"{out} already exists, use --run or --overwrite")
    from .local_llm import HAS_UNSLOTH, LocalChat  #needs torch, so only imported here
    #only the pinned 4-bit checkpoint, the one C's readers use: no full-precision fallback
    if not HAS_UNSLOTH:
        sys.exit("needs a cuda gpu (colab): the reader uses the 4-bit checkpoint "
                 f"{cfg['lora']['quantized_model']}, which only loads there")
    llm = LocalChat(cfg)

    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    if args.split == "dev":
        with open(out.parent / "dev_log.csv", "a") as f:
            f.write(f"{stamp},{name}\n")
    t0 = time.perf_counter()
    rows = run(examples, passages, template, llm, k=cut, max_tokens=args.max_tokens, temperature=0.0)
    pred, metrics = summarise(rows, examples)
    #whole run, for the cost table (gpu time for the local model). cached answers make it shorter
    metrics["wall_seconds"] = round(time.perf_counter() - t0, 1)
    metrics["cached"] = sum(bool(r.get("cached")) for r in rows)
    pq = per_question(pred, examples)
    (out / "config.json").write_text(json.dumps(
        {**vars(args), "run": name, "model": llm.name, "checkpoint": llm.checkpoint(), "seed": cfg["seed"], "temperature": 0.0,
         "prompt": template, "time": stamp}, indent=1))
    (out / "preds.json").write_text(json.dumps(pred, indent=1, ensure_ascii=False))
    (out / "raw.jsonl").write_text("".join(json.dumps({**r, **pq[r["_id"]]}, ensure_ascii=False) + "\n" for r in rows))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))
    print("saved to", out)


if __name__ == "__main__":
    main()
