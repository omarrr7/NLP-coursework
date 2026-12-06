#choose_k, retrieval_split, the run loader, the k cut for retrieved passages and the verifier's plan
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from choose_k import choose, k_of
from retrieval_split import split
from src.reader import contexts_for
from src.runs import find_run, load_answers


def test_choose_k_prefers_smaller_when_close():
    assert choose([(2, 0.40), (5, 0.55), (10, 0.556), (20, 0.50)], 0.01) == 5
    assert choose([(2, 0.40), (5, 0.50), (10, 0.556)], 0.01) == 10
    assert k_of("qwen3b_zeroshot_k10_train_dev") == 10 and k_of("qwen3b_zeroshot_k2_train_dev_n200") == 2


def test_load_answers_reads_both_run_formats(tmp_path):
    a = tmp_path / "results" / "c_run"
    a.mkdir(parents=True)
    (a / "answers.csv").write_text("_id,answer,gold,em\nq1,x,x,1\n")
    b = tmp_path / "outputs" / "b_run"
    b.mkdir(parents=True)
    (b / "raw.jsonl").write_text(json.dumps({"_id": "q1", "answer": "y", "gold": "x", "em": 0.0}) + "\n")
    assert find_run("c_run", tmp_path) == a and find_run("b_run", tmp_path) == b and find_run("no", tmp_path) is None
    assert load_answers(a)["q1"]["em"] == "1" and load_answers(b)["q1"]["em"] == "0"


def test_passages_condition_cuts_to_top_k():
    ps = {"q1": [{"title": f"T{i}", "sentences": ["s"]} for i in range(5)]}
    ex = [{"_id": "q1"}]
    assert [t for t, _ in contexts_for(ex, "passages", {}, 42, k=2, passages=ps)["q1"]] == ["T0", "T1"]
    assert len(contexts_for(ex, "passages", {}, 42, passages=ps)["q1"]) == 5


def test_retrieval_split_by_gold_in_top_k():
    exs = [{"_id": "q1", "answer": "Paris", "supporting_facts": [["A", 0], ["B", 0]]},
           {"_id": "q2", "answer": "Rome", "supporting_facts": [["C", 0], ["D", 0]]}]
    ps = {"q1": [{"title": "A", "sentences": ["in Paris"]}, {"title": "B", "sentences": ["x"]}],
          "q2": [{"title": "C", "sentences": ["x"]}, {"title": "Z", "sentences": ["x"]}, {"title": "D", "sentences": ["Rome"]}]}
    res = split(exs, {"q1": {"em": "1"}, "q2": {"em": "0"}}, ps, k=2)
    assert res["both_gold"] == {"n": 1, "em": 1.0} and res["not_both_gold"] == {"n": 1, "em": 0.0}
    assert res["answer_in_ctx"]["n"] == 1 and res["answer_not_in_ctx"]["n"] == 1


def test_verifier_plan_for_a_passages_file():
    from run_verifier import plan
    args = SimpleNamespace(passages="outputs/passages_bm25_train_dev.json", k=10, a_run="A", b_run="B",
                           a="x", b="y", conditions=[])
    assert plan(args) == [("bm25_train_dev_k10", "A", "B", "passages", 10, "outputs/passages_bm25_train_dev.json")]
    with pytest.raises(SystemExit):
        plan(SimpleNamespace(**{**vars(args), "a_run": None}))
    six = plan(SimpleNamespace(passages=None, a="qa", b="qb", conditions=["noisy8"]))
    assert six == [("noisy8", "qa_noisy8", "qb_noisy8", "noisy", 8, None)]
