#prompting reader: question + passages -> short answer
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
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from .config import ROOT, load_config, resolve
from .data import load_examples
from .evaluate import per_question, score
from .llm import MistralChat, get_api_key
from .passages import format_passages, load_passages

#3B like the fine-tuned qwen reader (config.yaml is shared, so not changed there)
MODEL = "ministral-3b-2512"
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


#one call (cached by MistralChat): cleaned answer, raw reply, tokens and time for the cost table
def answer_one(llm, prompt, **params):
    t0 = time.perf_counter()
    r = llm.chat([{"role": "user", "content": prompt}], **params)
    #no timing for cache hits, they would make latency look like 0
    seconds = None if r["cached"] else round(time.perf_counter() - t0, 3)
    return {"answer": clean_answer(r["text"]), "response": r["text"], "seconds": seconds, "cached": r["cached"],
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"]}


#all questions, in parallel. k cuts a retrieval file to its top k.
#one failed call is recorded and counts as wrong, the run carries on
def run(examples, passages, template, llm, k=None, workers=1, **params):
    def one(ex):
        ps = passages[ex["_id"]] if passages is not None else []
        prompt = build_prompt(template, ex["question"], ps[:k] if k else ps)
        try:
            row = answer_one(llm, prompt, **params)
        except Exception as e:
            #a wrong key or model fails for every question, so stop
            if getattr(e, "status_code", None) in (400, 401, 403, 404, 422):
                raise
            row = {"answer": "", "response": None, "error": f"{type(e).__name__}: {e}"}
        return {"_id": ex["_id"], "question": ex["question"], "gold": ex["answer"], "type": ex["type"], **row}

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, examples))


#official EM/F1 (all and per question type), failed and empty answers, tokens and time per question
def summarise(rows, examples):
    pred = {"answer": {r["_id"]: r["answer"] for r in rows}, "sp": {}}

    #score only the questions we ran, not the whole split
    def em_f1(exs):
        m = score(pred, exs)
        return {"n": len(exs), "em": round(m["em"], 4), "f1": round(m["f1"], 4)}

    out = em_f1(examples)
    out["by_type"] = {t: em_f1([e for e in examples if e["type"] == t]) for t in sorted({e["type"] for e in examples})}
    out["errors"] = sum("error" in r for r in rows)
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
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-tokens", type=int, default=cfg["mistral"]["max_tokens"])
    ap.add_argument("--workers", type=int, default=1)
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
    name = args.run or f"{args.model}_{args.strategy}_{source}_{args.split}" + (f"_n{args.limit}" if args.limit else "")
    out = resolve(cfg["paths"]["outputs_dir"]) / name
    if out.exists() and not args.overwrite:
        sys.exit(f"{out} already exists, use --run or --overwrite")
    if args.model.endswith("-latest"):
        print(f"note: {args.model} can change, pin a dated version before real runs")
    try:
        get_api_key()
    except RuntimeError as e:
        sys.exit(f"{e}: put MISTRAL_API_KEY=... in .env")

    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    if args.split == "dev":
        with open(out.parent / "dev_log.csv", "a") as f:
            f.write(f"{stamp},{name}\n")
    rows = run(examples, passages, template, MistralChat(cfg), k=cut, workers=args.workers,
               model=args.model, max_tokens=args.max_tokens, temperature=0.0)
    pred, metrics = summarise(rows, examples)
    pq = per_question(pred, examples)
    (out / "config.json").write_text(json.dumps(
        {**vars(args), "run": name, "seed": cfg["seed"], "temperature": 0.0, "prompt": template, "time": stamp}, indent=1))
    (out / "preds.json").write_text(json.dumps(pred, indent=1, ensure_ascii=False))
    (out / "raw.jsonl").write_text("".join(json.dumps({**r, **pq[r["_id"]]}, ensure_ascii=False) + "\n" for r in rows))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))
    print("saved to", out)
    if metrics["errors"]:
        sys.exit(f"{metrics['errors']} questions failed, they count as wrong. rerun with --overwrite to retry them")


if __name__ == "__main__":
    main()
