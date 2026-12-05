#hybrid of two readers on the same questions: disagreement-triggered verification (S4)
#and, with --always, the always-verify control (C1). the verifier is untrained Qwen2.5-3B-Instruct on the gpu
#python scripts/run_verifier.py --limit 5            #quick test on the first 5 questions
#python scripts/run_verifier.py                      #all 200, all conditions
#python scripts/run_verifier.py --always             #also the always-verify control
#a = reader A (default: untrained qwen, qwen3b_zeroshot), b = reader B (default: C's J6), both results/<name>_<condition>
#a run that is only in outputs/ (not copied to results/ yet) is used from there. same 200 questions, same contexts
#retrieved passages: both readers' runs by full name, on the same file and top k
#python scripts/run_verifier.py --passages outputs/passages_bm25_train_dev.json --k 10 \
#    --a-run qwen3b_zeroshot_k10_train_dev --b-run qwen3b_J6_smart_abstain_cmp_bm25k10 --always
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from compare_runs import mcnemar
from src.config import load_config
from src.data import load_examples
from src.passages import load_passages
from src.reader import contexts_for
from src.runs import find_run, load_answers
from src.verifier import (decide_one, decide_two, load_prompt, one_prompt, order, parse_verdict, same,
                          two_prompt)
from hotpot_evaluate_v1 import exact_match_score  #noqa: E402  (path set by src.verifier)

CONDITIONS = {"clean": ("clean", None), "noisy2": ("noisy", 2), "noisy4": ("noisy", 4), "noisy8": ("noisy", 8),
              "hotpot": ("hotpot", None), "missing_hop8": ("missing_hop", 8)}


#results/<name>, or outputs/<name> if it isn't in results/ yet
def run_dir(name):
    path = find_run(name, ROOT)
    if path is None:
        sys.exit(f"no answers.csv or raw.jsonl for {name} in results/ or outputs/")
    return path


#what to run: (label, run A, run B, condition, k, passages). the 6 test conditions, or one retrieval file
def plan(args):
    if not args.passages:
        return [(n, f"{args.a}_{n}", f"{args.b}_{n}", *CONDITIONS[n], None) for n in args.conditions]
    if not (args.k and args.a_run and args.b_run):
        sys.exit("--passages needs --k, --a-run and --b-run")
    label = Path(args.passages).stem.replace("passages_", "") + f"_k{args.k}"
    return [(label, args.a_run, args.b_run, "passages", args.k, args.passages)]


def em(answer, gold):
    return float(exact_match_score(answer, gold))


def run_condition(name, ra, rb, examples, contexts, llm, args, t2, t1):
    by_id = {e["_id"]: e for e in examples}
    ids = [i for i in sorted(ra) if i in by_id]
    jobs = []
    for i in ids:
        a, b = ra[i]["answer"], rb[i]["answer"]
        ps = contexts[i]
        if not same(a, b):
            swapped = order(i, args.seed)
            first, second = (b, a) if swapped else (a, b)
            jobs.append((i, "two", swapped, two_prompt(t2, by_id[i]["question"], ps, first, second)))
        elif args.always:
            jobs.append((i, "one", False, one_prompt(t1, by_id[i]["question"], ps, a)))

    msgs = [[{"role": "user", "content": job[3]}] for job in jobs]
    outs = llm.chat_batch(msgs, max_new_tokens=args.max_tokens) if jobs else []
    replies = {job[0]: (job, r) for job, r in zip(jobs, outs)}

    rows = []
    for i in ids:
        gold, a, b = by_id[i]["answer"], ra[i]["answer"], rb[i]["answer"]
        row = {"_id": i, "type": by_id[i]["type"], "gold": gold, "a": a, "b": b, "agree": same(a, b),
               "em_a": em(a, gold), "em_b": em(b, gold), "verdict": "", "swapped": "", "raw": "", "tokens": 0}
        s4 = a  #agree -> keep it
        c1 = a
        if i in replies:
            job, r = replies[i]
            v = parse_verdict(r["text"])
            row.update(verdict=v or "UNPARSED", raw=r["text"].replace("\n", " | "),
                       tokens=r["prompt_tokens"] + r["completion_tokens"])
            if job[1] == "two":
                row["swapped"] = job[2]
                s4 = c1 = decide_two(v, job[2], a, b, args.fallback)
            else:
                c1 = decide_one(v, a)
        row["s4"], row["em_s4"] = s4, em(s4, gold)
        if args.always:
            row["c1"], row["em_c1"] = c1, em(c1, gold)
        rows.append(row)
    return rows


def summarise(name, rows, always):
    n = len(rows)
    dis = [r for r in rows if not r["agree"]]
    #disagreements where exactly one reader is right: did the verifier pick it?
    one_right = [r for r in dis if r["em_a"] != r["em_b"]]
    out = {
        "condition": name, "n": n,
        "em_a": sum(r["em_a"] for r in rows) / n, "em_b": sum(r["em_b"] for r in rows) / n,
        "oracle": sum(max(r["em_a"], r["em_b"]) for r in rows) / n,
        "em_s4": sum(r["em_s4"] for r in rows) / n,
        "disagree": len(dis) / n,
        "picked_right": sum(r["em_s4"] for r in one_right) / len(one_right) if one_right else 0.0,
        "n_one_right": len(one_right),
        "none_or_unparsed": sum(r["verdict"] in ("NONE", "UNPARSED") for r in dis),
        "unparsed": sum(r["verdict"] == "UNPARSED" for r in rows),
        "calls_s4": len(dis) / n,
    }
    better = "em_b" if out["em_b"] >= out["em_a"] else "em_a"
    s4_only = sum(int(r["em_s4"] > r[better]) for r in rows)
    best_only = sum(int(r[better] > r["em_s4"]) for r in rows)
    out["vs_better"] = better.replace("em_", "")
    out["p_s4_vs_better"] = mcnemar(s4_only, best_only)
    if always:
        out["em_c1"] = sum(r["em_c1"] for r in rows) / n
        out["calls_c1"] = sum(r["verdict"] != "" for r in rows) / n
        out["p_c1_vs_s4"] = mcnemar(sum(int(r["em_c1"] > r["em_s4"]) for r in rows),
                                    sum(int(r["em_s4"] > r["em_c1"]) for r in rows))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="qwen3b_zeroshot", help="reader A, results/<a>_<condition>")
    ap.add_argument("--b", default="qwen3b_J6_smart_abstain_cmp", help="reader B, results/<b>_<condition>")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--passages", help="a retrieval file (A's passages_*.json) instead of the 6 test conditions")
    ap.add_argument("--k", type=int, help="with --passages: the top k both readers saw")
    ap.add_argument("--a-run", help="with --passages: reader A's run folder name")
    ap.add_argument("--b-run", help="with --passages: reader B's run folder name")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--fallback", default="b", choices=["a", "b", "abstain"],
                    help="answer when the verifier says NONE (b = C's fine-tuned reader, the better one on train_dev)")
    ap.add_argument("--always", action="store_true", help="also run the always-verify control (C1)")
    ap.add_argument("--limit", type=int, help="only the first n questions (sorted by id), for a quick test")
    ap.add_argument("--dry-run", action="store_true", help="print the first verifier prompt, no model call")
    ap.add_argument("--run", default="hybrid_s4")
    ap.add_argument("--batch-size", type=int, help="questions per gpu batch, default 8 (config.yaml)")
    args = ap.parse_args()

    cfg = load_config()
    args.seed = cfg["seed"]
    args.model = cfg["lora"]["base_model"]
    examples = {e["_id"]: e for e in load_examples("train_dev", cfg)}
    t2, t1 = load_prompt("verify_two"), load_prompt("verify_one")
    llm = None
    if not args.dry_run:
        from src.local_llm import HAS_UNSLOTH, LocalChat  #needs torch, so only imported here
        if not HAS_UNSLOTH:  #only the pinned 4-bit checkpoint, no full-precision fallback
            sys.exit("needs a cuda gpu (colab): the verifier uses the 4-bit checkpoint "
                     f"{cfg['lora']['quantized_model']}, which only loads there")
        llm = LocalChat(cfg)
        if args.batch_size:
            llm.batch_size = args.batch_size
        args.model = llm.name
        args.gpu = llm.device_name()
        args.dtype = cfg["local"].get("dtype")
        args.checkpoint = llm.checkpoint()  #saved in summary.json
    out = ROOT / "outputs" / args.run
    summaries, lines = [], []

    print(f"A = {args.a}, B = {args.b}, verifier = {args.model}")
    for name, run_a, run_b, cond, k, pfile in plan(args):
        ra = load_answers(run_dir(run_a))
        rb = load_answers(run_dir(run_b))
        assert sorted(ra) == sorted(rb), f"{name}: the two runs are on different questions"
        ids = sorted(ra)[:args.limit] if args.limit else sorted(ra)
        exs = [examples[i] for i in ids]
        #same seed and code as the readers' runs, so these are the paragraphs both readers saw
        ps = load_passages(pfile, ids) if pfile else None
        contexts = contexts_for(exs, cond, cfg["sft"], cfg["seed"], k=k, passages=ps)

        if args.dry_run:
            i = next((i for i in ids if not same(ra[i]["answer"], rb[i]["answer"])), ids[0])
            print(two_prompt(t2, examples[i]["question"], contexts[i], ra[i]["answer"], rb[i]["answer"]))
            return

        rows = run_condition(name, {i: ra[i] for i in ids}, {i: rb[i] for i in ids}, exs, contexts, llm, args, t2, t1)
        s = summarise(name, rows, args.always)
        summaries.append(s)
        (out / name).mkdir(parents=True, exist_ok=True)
        with open(out / name / "answers.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (out / name / "preds.json").write_text(json.dumps({"answer": {r["_id"]: r["s4"] for r in rows}, "sp": {}},
                                                          ensure_ascii=False))
        c1 = f" · always-verify {s['em_c1']:.3f} ({s['calls_c1']:.2f} calls/q)" if args.always else ""
        line = (f"{name}: A {s['em_a']:.3f} · B {s['em_b']:.3f} · S4 {s['em_s4']:.3f} · oracle {s['oracle']:.3f}"
                f" · picked right {s['picked_right']:.0%} of {s['n_one_right']} · {s['calls_s4']:.2f} calls/q{c1}")
        print(line, flush=True)
        lines.append(line)

    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"args": {k: v for k, v in vars(args).items()},
                                                  "prompts": {"two": t2, "one": t1}, "results": summaries}, indent=1))
    print("saved to", out)


if __name__ == "__main__":
    main()
