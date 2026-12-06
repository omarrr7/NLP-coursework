# checks on the sft files (run build_sft_data.py first)
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party"))
import hotpot_evaluate_v1 as official
from src.config import load_config, resolve
from src.data import load_examples, load_train_dev_ids
from src.evaluate import answerable
from src.reader_format import ABSTAIN, parse_output
from src.sft_data import JOBS, split_gold

PARA_RE = re.compile(r"^\[P(\d+)\] (.*)$", re.M)
SENT_RE = re.compile(r"^\[P(\d+):S(\d+)\] ", re.M)


def read_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


# get the paragraphs back out of the prompt so the parser can be run on the target
def paragraphs_from_prompt(user_msg):
    ctx = user_msg.split("Context:\n", 1)[1].rsplit("\n\nQuestion:", 1)[0]
    titles = {int(n): t for n, t in PARA_RE.findall(ctx)}
    n_sents = {}
    for p, s in SENT_RE.findall(ctx):
        n_sents[int(p)] = max(n_sents.get(int(p), 0), int(s) + 1)
    return [(titles[i], [""] * n_sents.get(i, 0)) for i in sorted(titles)]


def context_part(user_msg):
    return user_msg.split("Context:\n", 1)[1]


def main():
    cfg = load_config()
    out = resolve(cfg["sft"]["out_dir"])
    by_id = {ex["_id"]: ex for ex in load_examples("train_fit", cfg)}
    held_out = load_train_dev_ids(cfg)
    data = {j: (read_jsonl(out / j / "train.jsonl"), read_jsonl(out / j / "train_meta.jsonl")) for j in JOBS}

    qids = [m["_id"] for m in data["J1_main"][1]]
    for j in JOBS:
        n = JOBS[j].get("n", len(qids))
        assert [m["_id"] for m in data[j][1]] == qids[:n], j
    assert not held_out & set(qids)
    print(f"same {len(qids)} questions in every job (J7 uses the first 500 / 1000), none from train_dev")

    n_missing = 0
    for rec, meta in zip(*data["J1_main"]):
        ex = by_id[meta["_id"]]
        paras = paragraphs_from_prompt(rec["messages"][0]["content"])
        parsed = parse_output(rec["messages"][1]["content"], paras)
        gold, _, facts = split_gold(ex)
        shown_gold = [t for t, _ in paras if t in {g[0] for g in gold}]
        if meta["kind"] == "missing_hop":
            assert len(shown_gold) == 1 and parsed["answer"] == ABSTAIN and parsed["sp"] == []
            n_missing += 1
        else:
            assert len(shown_gold) == len(gold)
            assert official.exact_match_score(parsed["answer"], ex["answer"]), (parsed, ex["answer"])
            assert sorted(map(tuple, parsed["sp"])) == sorted(facts)
        assert parsed["format_ok"]
    print(f"J1 targets parse back to the gold answer + supporting facts ({n_missing} missing-hop)")

    for (r1, _), (r2, _) in zip(zip(*data["J1_main"]), zip(*data["J2_answer_only"])):
        assert context_part(r1["messages"][0]["content"]) == context_part(r2["messages"][0]["content"])
    same = 0
    for (r1, m1), (r4, m4) in zip(zip(*data["J1_main"]), zip(*data["J4_no_missing"])):
        assert m4["kind"] != "missing_hop"
        if m1["kind"] == "noisy":
            assert r1 == r4
            same += 1
    assert all(m["kind"] == "clean" for m in data["J3_clean"][1])
    print(f"J1/J2 same contexts, J4 = J1 on {same} noisy ones, J3 all clean")

    for j in ["J7_n500", "J7_n1000"]:
        assert data[j][0] == data["J1_main"][0][:JOBS[j]["n"]], j
    n_clean = 0
    for (r1, m1), (r8, m8) in zip(zip(*data["J1_main"]), zip(*data["J8_no_distractors"])):
        if m1["kind"] == "noisy":
            assert m8["kind"] == "clean"
            n_clean += 1
        else:
            assert r1 == r8
    for (r8, m8), (r9, m9) in zip(zip(*data["J8_no_distractors"]), zip(*data["J9_no_distractors_any"])):
        if m9["kind"] == "missing_hop":
            assert m9["n_paragraphs"] == 1 and m9["dropped_title"] == m8["dropped_title"]
        else:
            assert r8 == r9
    kinds7 = [m["kind"] for m in data["J7_n500"][1]]
    print(f"J7 = first part of J1 (n500 mix: {kinds7.count('clean')} clean / {kinds7.count('noisy')} noisy / "
          f"{kinds7.count('missing_hop')} missing), J8 = J1 with {n_clean} noisy ones made clean")

    for job in ["J5_smart_abstain", "J6_smart_abstain_cmp"]:
        n_abstain = n_answer = n_same = 0
        for (r1, m1), (r5, m5) in zip(zip(*data["J1_main"]), zip(*data[job])):
            assert context_part(r1["messages"][0]["content"]) == context_part(r5["messages"][0]["content"])
            if m5["kind"] != "missing_hop":
                assert r1 == r5
                continue
            ex = by_id[m5["_id"]]
            paras = paragraphs_from_prompt(r5["messages"][0]["content"])
            parsed = parse_output(r5["messages"][1]["content"], paras)
            should_answer = m5["answer_in_kept"]
            if job == "J6_smart_abstain_cmp":
                should_answer = should_answer and ex["type"] != "comparison"
                # eval matches whole words, training used a substring
                full = [(t, dict(ex["context"])[t]) for t, _ in paras]
                n_same += answerable(ex, full) == bool(should_answer)
            if should_answer:
                assert official.exact_match_score(parsed["answer"], ex["answer"]), (parsed, ex["answer"])
                shown = {t for t, _ in paras}
                assert sorted(map(tuple, parsed["sp"])) == sorted(f for f in split_gold(ex)[2] if f[0] in shown)
                n_answer += 1
            else:
                assert parsed["answer"] == ABSTAIN
                n_abstain += 1
        print(f"{job} = J1 apart from missing-hop: {n_answer} answer from what's left, {n_abstain} abstain")
        if job == "J6_smart_abstain_cmp":
            print(f"J6 target agrees with the eval's answerable label on {n_same}/{n_answer + n_abstain}")

    before = {j: (out / j / "train.jsonl").read_bytes() for j in JOBS}
    subprocess.run([sys.executable, str(ROOT / "scripts/build_sft_data.py")], check=True, capture_output=True)
    for j in JOBS:
        assert (out / j / "train.jsonl").read_bytes() == before[j], j
    print("rebuild gives the same files")

    paras = [("Fran Drescher", ["a", "b"]), ("The Nanny", ["c"])]
    cases = {
        "Evidence: P1:S0, P2:S0\nAnswer: 1957": ("1957", [["Fran Drescher", 0], ["The Nanny", 0]]),
        "Let me think. P1 says...\nEvidence: P1 : S1, P9:S0\nAnswer: \"The Nanny\".": ("The Nanny", [["Fran Drescher", 1]]),
        "answer: yes": ("yes", []),
        "Washington, D.C.": ("Washington, D.C.", []),
        f"Evidence: none\nAnswer: {ABSTAIN}": (ABSTAIN, []),
    }
    for text, (ans, sp) in cases.items():
        p = parse_output(text, paras)
        assert p["answer"] == ans and p["sp"] == sp, (text, p)
    print("parser ok")
    print("all checks passed")


if __name__ == "__main__":
    main()
