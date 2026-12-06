#prompting reader: question + passages -> short answer
#Qwen2.5-3B-Instruct on the gpu, no adapter (the same 4-bit base model as C's fine-tuned reader)
#python -m src.prompt_reader --limit 20 --dry-run
#python -m src.prompt_reader --limit 200 --condition noisy --k 8      #same contexts as C's runs
#python -m src.prompt_reader --limit 200 --strategy closedbook         #no passages at all
#python -m src.prompt_reader --passages outputs/passages_bm25_train_dev.json --k 10   #A's BM25 top 10
#--strategy: zeroshot, closedbook, fewshot, cot, sc (self-consistency: 5 cot samples at 0.7, majority vote)
import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime

from .config import ROOT, load_config, resolve
from .data import load_examples
from .evaluate import per_question, score
from .passages import format_passages, load_passages

sys.path.insert(0, str(ROOT / "third_party"))
from hotpot_evaluate_v1 import normalize_answer  #noqa: E402

#start of every run folder name. the model is lora.base_model in config.yaml (shared with C)
TAG = "qwen3b"
#strategy -> prompt file. sc uses the cot prompt, sampled
TEMPLATES = {"zeroshot": "zeroshot", "closedbook": "closedbook", "fewshot": "fewshot", "cot": "cot", "sc": "cot"}
#reasoning needs room: ~300 tokens for cot (shared standards), the config's 64 for direct answers
REASONING = {"cot", "sc"}
COT_TOKENS = 300
#few-shot: 2 bridge + 2 comparison training questions (not train_dev), each with its 2 gold paragraphs and
#1 distractor from its own context, seed 42. the same examples for every question
FEWSHOT_PER_TYPE = 2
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


#one text file per strategy in prompts/
def load_template(strategy):
    return (ROOT / "prompts" / f"{TEMPLATES.get(strategy, strategy)}.txt").read_text()


#one pass over a piece of the template, so text put in (passages, examples) is never filled again
def fill(text, **parts):
    return re.sub(r"\{(\w+)\}", lambda m: parts.get(m.group(1), m.group(0)), text)


#closed-book templates have no {passages} slot
def uses_passages(template):
    return "{passages}" in template


#not format(): passages and questions can contain { }
def build_prompt(template, question, passages, examples=""):
    if not uses_passages(template):  #closed-book
        return fill(template, question=question, examples=examples).strip()
    head, tail = template.split("{passages}")
    return (fill(head, question=question, examples=examples) + format_passages(passages)
            + fill(tail, question=question, examples=examples)).strip()


#the fixed few-shot examples: from train, never from train_dev (the tuning questions) or dev
def pick_fewshot(cfg, per_type=FEWSHOT_PER_TYPE, seed=None):
    from .data import load_split, load_train_dev_ids, to_raw
    seed = cfg["seed"] if seed is None else seed
    held_out = load_train_dev_ids(cfg)
    train = load_split("train", cfg)
    order = list(range(len(train)))
    random.Random(f"{seed}|fewshot").shuffle(order)
    picked = {"bridge": [], "comparison": []}
    for i in order:
        ex = to_raw(train[i])
        if ex["_id"] in held_out or len(picked.get(ex["type"], [per_type] * per_type)) >= per_type:
            continue
        picked[ex["type"]].append(ex)
        if all(len(v) >= per_type for v in picked.values()):
            break
    exs = picked["bridge"] + picked["comparison"]
    random.Random(f"{seed}|fewshot-order").shuffle(exs)
    return exs


#each example: its gold paragraphs + 1 distractor (shuffled), the question and the short answer
def format_fewshot(examples, seed):
    blocks = []
    for n, ex in enumerate(examples, 1):
        gold = {t for t, _ in ex["supporting_facts"]}
        rng = random.Random(f"{seed}|{ex['_id']}")
        paras = [(t, s) for t, s in ex["context"] if t in gold]
        others = [(t, s) for t, s in ex["context"] if t not in gold]
        paras += rng.sample(others, min(1, len(others)))
        rng.shuffle(paras)
        ps = format_passages([{"title": t, "sentences": s} for t, s in paras])
        blocks.append(f"Example {n}\nPassages:\n{ps}\n\nQuestion: {ex['question']}\nAnswer: {ex['answer']}")
    return "\n\n".join(blocks)


#most common answer (official normalisation) over the samples. ties and all-empty go to the greedy answer
def vote(greedy, samples):
    counts = Counter(normalize_answer(a) for a in samples if a.strip())
    if not counts:
        return greedy
    top = max(counts.values())
    winners = [a for a, c in counts.items() if c == top]
    if len(winners) > 1:
        return greedy
    return next(a for a in samples if normalize_answer(a) == winners[0])


#fixed random sample, so --limit 200 gives the same 200 questions as C's runs every time
def pick_examples(examples, limit, seed):
    if not limit or limit >= len(examples):
        return examples
    return random.Random(seed).sample(examples, limit)


#all questions in batches on the gpu. k cuts a retrieval file to its top k.
#no per-question time: a batch takes as long as its longest answer.
#samples > 0: self-consistency. the greedy answer (the cot run, from the cache if done) plus that many samples at
#sample_temperature, each with its own seed and cache entry; the answer is the vote
def run(examples, passages, template, llm, k=None, max_tokens=None, temperature=0.0, examples_text="",
        samples=0, sample_temperature=0.7):
    def prompt_for(ex):
        ps = passages[ex["_id"]] if passages is not None else []
        return build_prompt(template, ex["question"], ps[:k] if k else ps, examples_text)

    msgs = [[{"role": "user", "content": prompt_for(ex)}] for ex in examples]
    outs = llm.chat_batch(msgs, max_new_tokens=max_tokens, temperature=temperature)
    rows = [{"_id": ex["_id"], "question": ex["question"], "gold": ex["answer"], "type": ex["type"],
             "answer": clean_answer(r["text"]), "response": r["text"], "seconds": None, "cached": r["cached"],
             "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"]}
            for ex, r in zip(examples, outs)]
    if not samples:
        return rows
    sampled = [llm.chat_batch(msgs, max_new_tokens=max_tokens, temperature=sample_temperature, sample_idx=i)
               for i in range(samples)]
    for j, row in enumerate(rows):
        answers = [clean_answer(s[j]["text"]) for s in sampled]
        row["greedy_answer"] = row["answer"]
        row["samples"] = answers
        row["answer"] = vote(row["answer"], answers)
        row["cached"] = row["cached"] and all(s[j]["cached"] for s in sampled)
        row["prompt_tokens"] += sum(s[j]["prompt_tokens"] for s in sampled)
        row["completion_tokens"] += sum(s[j]["completion_tokens"] for s in sampled)
    return rows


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
    ap.add_argument("--strategy", default="zeroshot", choices=list(TEMPLATES))
    ap.add_argument("--split", default="train_dev", choices=["train_dev", "dev"])
    ap.add_argument("--condition", choices=CONDITIONS,
                    help="hotpot (default, the 10 given paragraphs), clean, noisy, missing_hop (C's code) or passages")
    ap.add_argument("--passages", help="retrieved passages.json (goes with --condition passages)")
    ap.add_argument("--k", type=int, help="noisy/missing_hop: number of distractors. passages: keep the top k")
    ap.add_argument("--limit", type=int, help="random sample of this many questions (fixed seed)")
    ap.add_argument("--max-tokens", type=int,
                    help=f"answer length limit. default {COT_TOKENS} for cot/sc, 64 (config.yaml) otherwise")
    ap.add_argument("--batch-size", type=int, help="questions per gpu batch, default 8 (config.yaml). 32 is fine on an A100")
    ap.add_argument("--max-seq-length", type=int,
                    help="context limit in tokens (prompt + answer), default 4096 (config.yaml). "
                         "K = 20 needs 4914: longest prompt 4850 + 64")
    ap.add_argument("--samples", type=int, default=5, help="sc only: number of samples")
    ap.add_argument("--sample-temperature", type=float, default=0.7, help="sc only")
    ap.add_argument("--run", help="run name, default is built from the options")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the first prompt, no api call")
    ap.add_argument("--final", action="store_true", help="needed for --split dev, only after the freeze")
    args = ap.parse_args()

    template = load_template(args.strategy)
    if args.max_tokens is None:
        args.max_tokens = COT_TOKENS if args.strategy in REASONING else cfg["local"]["max_new_tokens"]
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
    shots = pick_fewshot(cfg) if "{examples}" in template else []
    examples_text = format_fewshot(shots, cfg["seed"]) if shots else ""
    samples = args.samples if args.strategy == "sc" else 0

    if args.dry_run:
        ex = examples[0]
        ps = passages[ex["_id"]] if passages is not None else []
        print(build_prompt(template, ex["question"], ps[:cut] if cut else ps, examples_text))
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
    if args.batch_size:
        llm.batch_size = args.batch_size
    if args.max_seq_length:
        llm.max_seq_length = args.max_seq_length

    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().isoformat(timespec="seconds")
    if args.split == "dev":
        with open(out.parent / "dev_log.csv", "a") as f:
            f.write(f"{stamp},{name}\n")
    t0 = time.perf_counter()
    rows = run(examples, passages, template, llm, k=cut, max_tokens=args.max_tokens, temperature=0.0,
               examples_text=examples_text, samples=samples, sample_temperature=args.sample_temperature)
    pred, metrics = summarise(rows, examples)
    #whole run, for the cost table (gpu time for the local model). cached answers make it shorter
    metrics["wall_seconds"] = round(time.perf_counter() - t0, 1)
    metrics["cached"] = sum(bool(r.get("cached")) for r in rows)
    pq = per_question(pred, examples)
    (out / "config.json").write_text(json.dumps(
        {**vars(args), "run": name, "model": llm.name, "checkpoint": llm.checkpoint(), "gpu": llm.device_name(),
         "dtype": cfg["local"].get("dtype"), "batch_size_used": llm.batch_size,
         "max_seq_length_used": llm.max_seq_length, "seed": cfg["seed"], "temperature": 0.0,
         "samples": samples, "sample_temperature": args.sample_temperature if samples else None,
         "fewshot_ids": [e["_id"] for e in shots], "prompt": template, "examples_text": examples_text,
         "time": stamp}, indent=1))
    (out / "preds.json").write_text(json.dumps(pred, indent=1, ensure_ascii=False))
    (out / "raw.jsonl").write_text("".join(json.dumps({**r, **pq[r["_id"]]}, ensure_ascii=False) + "\n" for r in rows))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))
    print("saved to", out)


if __name__ == "__main__":
    main()
