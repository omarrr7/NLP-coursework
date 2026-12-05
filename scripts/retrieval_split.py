#retrieval failures vs reader failures: a reader run on retrieved passages, split by whether both gold
#paragraphs were in the top k the reader saw (by title), and by whether the answer text was anywhere in it
#python scripts/retrieval_split.py --run qwen3b_zeroshot_k10_train_dev --passages outputs/passages_bm25_train_dev.json --k 10
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party"))
from hotpot_evaluate_v1 import normalize_answer
from src.data import load_examples
from src.passages import load_passages
from src.runs import find_run, load_answers


def gold_found(ex, passages):
    titles = {p["title"] for p in passages}
    return all(t in titles for t, _ in ex["supporting_facts"])


def answer_found(ex, passages):
    text = normalize_answer(" ".join(" ".join(p["sentences"]) for p in passages))
    return normalize_answer(ex["answer"]) in text


#{group: (n, EM)} for: all, both gold retrieved, not, answer in context, not
def split(examples, answers, passages, k):
    groups = {"all": [], "both_gold": [], "not_both_gold": [], "answer_in_ctx": [], "answer_not_in_ctx": []}
    for ex in examples:
        top = passages[ex["_id"]][:k]
        em = float(answers[ex["_id"]]["em"])
        groups["all"].append(em)
        groups["both_gold" if gold_found(ex, top) else "not_both_gold"].append(em)
        groups["answer_in_ctx" if answer_found(ex, top) else "answer_not_in_ctx"].append(em)
    return {g: {"n": len(v), "em": round(sum(v) / len(v), 4) if v else None} for g, v in groups.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--passages", required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--split", default="train_dev", choices=["train_dev", "dev"])
    args = ap.parse_args()

    path = find_run(args.run, ROOT)
    if path is None:
        sys.exit(f"no run {args.run} in results/ or outputs/")
    answers = load_answers(path)
    examples = [e for e in load_examples(args.split) if e["_id"] in answers]
    passages = load_passages(args.passages, [e["_id"] for e in examples])
    res = split(examples, answers, passages, args.k)
    for g, r in res.items():
        print(f"{g:18s} n={r['n']:5d}  EM {r['em'] if r['em'] is not None else '-'}")
    (path / f"retrieval_split_k{args.k}.json").write_text(json.dumps(res, indent=1))
    print("saved to", path / f"retrieval_split_k{args.k}.json")


if __name__ == "__main__":
    main()
