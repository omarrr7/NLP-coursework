import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.llm import MistralChat
from src.passages import format_passages, from_context, load_passages
from src.config import load_config
from src.prompt_reader import (build_prompt, check_args, clean_answer, condition_passages, load_template,
                               pick_examples, run, source_tag, summarise)
from src.reader import contexts_for


def ex(i, answer="1957", type_="bridge"):
    return {"_id": f"q{i}", "question": f"question {i}?", "answer": answer, "type": type_,
            "supporting_facts": [["A", 0]], "context": [[t, [f"{t} one.", " two."]] for t in "ABCDEFGHIJ"]}


def fake_llm(tmp_path, reply):
    calls = []

    def complete(**kw):
        calls.append(kw)
        text = reply(kw["messages"][0]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2))
    client = SimpleNamespace(chat=SimpleNamespace(complete=complete))
    cfg = {"mistral": {"model": "m", "temperature": 0.0, "max_tokens": 128, "max_retries": 1}}
    return MistralChat(cfg=cfg, client=client, cache_path=tmp_path / "c.sqlite"), calls


@pytest.mark.parametrize("text,want", [
    ("Answer: 1957", "1957"),
    ("1957", "1957"),
    ("Some reasoning.\nAnswer: Fran Drescher.", "Fran Drescher"),
    ("**Answer:** Jaime Meline", "Jaime Meline"),
    ("Answer: first try\nAnswer: 1957", "1957"),
    ("Answer:\n1957", "1957"),
    ("The answer is Paris.", "Paris"),
    ("Answer: The answer is Paris", "Paris"),
    ("Answer: Yes, both are American.", "yes"),
    ("Answer: No.", "no"),
    ("answer: yes", "yes"),
    ("Answer: No Country for Old Men", "No Country for Old Men"),
    ("Answer: No. 5 Collingwood", "No. 5 Collingwood"),
    ("Answer: Yes Minister", "Yes Minister"),
    ("Answer: Norway", "Norway"),
    ("Answer: \"Graduation\"", "Graduation"),
    ("Answer: The Bear: A Joke in One Act", "The Bear: A Joke in One Act"),
    ("Answer: ", ""),
    ("", ""),
])
def test_clean_answer(text, want):
    assert clean_answer(text) == want


def test_context_is_shuffled_the_same_way_every_time_and_has_no_labels():
    a, b = from_context([ex(1), ex(2)], 42), from_context([ex(2)], 42)
    assert a["q2"] == b["q2"]
    assert [p["title"] for p in a["q1"]] != list("ABCDEFGHIJ")
    assert sorted(p["title"] for p in a["q1"]) == list("ABCDEFGHIJ")
    assert all(set(p) == {"title", "sentences", "rank", "score"} for p in a["q1"])


def test_format_has_no_double_spaces():
    assert format_passages([{"title": "A", "sentences": ["One.", " Two."]}]) == "[1] A: One. Two."


def test_prompt_survives_braces_and_placeholders_in_passages():
    p = build_prompt(load_template("zeroshot"), "who {x}?", [{"title": "{question}", "sentences": ["a {passages} b"]}])
    assert "[1] {question}: a {passages} b" in p and "Question: who {x}?" in p


def write(tmp_path, data):
    f = tmp_path / "p.json"
    f.write_text(json.dumps(data))
    return f


def test_load_passages_sorts_and_checks(tmp_path):
    p = {"title": "A", "sentences": ["x"], "rank": 2, "score": 1.0}
    f = write(tmp_path, {"q1": [p, {**p, "title": "B", "rank": 1}], "q2": []})
    assert [x["title"] for x in load_passages(f, ["q1"])["q1"]] == ["B", "A"]
    assert load_passages(f, ["q2"])["q2"] == []
    with pytest.raises(ValueError, match="no entry"):
        load_passages(f, ["q3"])


def test_load_passages_without_rank_keeps_list_order(tmp_path):
    f = write(tmp_path, {"q1": [{"title": t, "sentences": ["x"]} for t in "CAB"],
                         "q2": [{"title": "D", "sentences": ["x"], "score": 3.2}]})
    out = load_passages(f, ["q1", "q2"])
    assert [(p["title"], p["rank"]) for p in out["q1"]] == [("C", 1), ("A", 2), ("B", 3)]
    assert out["q2"][0]["score"] == 3.2


def test_load_passages_rejects_rank_on_only_some(tmp_path):
    p = {"title": "A", "sentences": ["x"]}
    with pytest.raises(ValueError, match="only 1 of 2"):
        load_passages(write(tmp_path, {"q1": [{**p, "rank": 1}, p]}), ["q1"])


def test_load_passages_still_needs_title_and_sentences(tmp_path):
    with pytest.raises(ValueError, match="missing fields"):
        load_passages(write(tmp_path, {"q1": [{"title": "A", "text": "x"}]}), ["q1"])


@pytest.mark.parametrize("bad", [{"is_gold": True}, {"sentences": "one string"}])
def test_load_passages_rejects_labels_and_wrong_types(tmp_path, bad):
    p = {"title": "A", "sentences": ["x"], "rank": 1, "score": 1.0, **bad}
    with pytest.raises(ValueError):
        load_passages(write(tmp_path, {"q1": [p]}), ["q1"])


def test_run_end_to_end_scores_only_the_questions_run(tmp_path):
    exs = [ex(1), ex(2), ex(3, "yes", "comparison"), ex(4, "Paris")]
    llm, calls = fake_llm(tmp_path, lambda p: "Answer: Yes, they are" if "question 3" in p else "Answer: 1957")
    ps = from_context(exs, 42)
    rows = run(exs, ps, load_template("zeroshot"), llm, workers=2)
    pred, m = summarise(rows, exs)
    assert pred["answer"] == {"q1": "1957", "q2": "1957", "q3": "yes", "q4": "1957"} and pred["sp"] == {}
    assert m["em"] == 0.75 and m["by_type"]["comparison"]["em"] == 1 and m["prompt_tokens"] == 40
    again = run(exs, ps, load_template("zeroshot"), llm)
    assert len(calls) == 4 and all(r["cached"] and r["seconds"] is None for r in again)


def test_gold_answer_never_reaches_the_prompt(tmp_path):
    e = ex(1, answer="SECRETGOLD")
    llm, calls = fake_llm(tmp_path, lambda p: "Answer: x")
    run([e], from_context([e], 42), load_template("zeroshot"), llm)
    assert "SECRETGOLD" not in json.dumps(calls)


def test_k_keeps_the_top_passages(tmp_path):
    e = ex(1)
    llm, calls = fake_llm(tmp_path, lambda p: "Answer: x")
    ps = {"q1": [{"title": f"T{i}", "sentences": ["s"], "rank": i, "score": 0} for i in range(1, 6)]}
    run([e], ps, load_template("zeroshot"), llm, k=2)
    prompt = calls[0]["messages"][0]["content"]
    assert "T2" in prompt and "T3" not in prompt


def test_one_failure_is_recorded_and_counts_as_wrong(tmp_path):
    def reply(p):
        if "question 2" in p:
            raise ConnectionError("down")
        return "Answer: 1957"
    llm, _ = fake_llm(tmp_path, reply)
    exs = [ex(1), ex(2)]
    rows = run(exs, from_context(exs, 42), load_template("zeroshot"), llm)
    pred, m = summarise(rows, exs)
    assert m["errors"] == 1 and m["em"] == 0.5 and pred["answer"]["q2"] == ""


def test_bad_key_stops_the_run(tmp_path):
    class Unauthorized(Exception):
        status_code = 401

    def reply(p):
        raise Unauthorized()
    llm, _ = fake_llm(tmp_path, reply)
    with pytest.raises(Unauthorized):
        run([ex(1)], from_context([ex(1)], 42), load_template("zeroshot"), llm)


def test_sample_is_fixed():
    exs = [ex(i) for i in range(50)]
    assert [e["_id"] for e in pick_examples(exs, 5, 42)] == [e["_id"] for e in pick_examples(exs, 5, 42)]
    assert pick_examples(exs, None, 42) == exs


def args(**kw):
    base = {"strategy": "zeroshot", "split": "train_dev", "final": False, "condition": None, "passages": None, "k": None}
    return SimpleNamespace(**{**base, **kw})


def test_closed_book_prompt_has_no_passages(tmp_path):
    e = ex(1)
    llm, calls = fake_llm(tmp_path, lambda p: "Answer: 1957")
    rows = run([e], None, load_template("closedbook"), llm)
    prompt = calls[0]["messages"][0]["content"]
    assert "question 1?" in prompt and "A one." not in prompt and "{" not in prompt
    assert rows[0]["answer"] == "1957"


@pytest.mark.parametrize("kw,problem", [
    ({}, None),
    ({"condition": "noisy", "k": 8}, None),
    ({"condition": "noisy"}, "needs --k"),
    ({"condition": "clean", "k": 8}, "does nothing"),
    ({"passages": "p.json"}, None),
    ({"condition": "passages"}, "go together"),
    ({"split": "dev"}, "add --final"),
    ({"strategy": "closedbook"}, None),
    ({"strategy": "closedbook", "condition": "noisy", "k": 8}, "uses no passages"),
])
def test_check_args(kw, problem):
    a = args(**kw)
    got = check_args(a, load_template(a.strategy))
    assert (got is None) if problem is None else (problem in got)


def test_default_condition_is_the_given_paragraphs():
    a = args()
    check_args(a, load_template("zeroshot"))
    assert a.condition == "hotpot"
    b = args(passages="p.json")
    check_args(b, load_template("zeroshot"))
    assert b.condition == "passages"


def test_run_names():
    zs, cb = load_template("zeroshot"), load_template("closedbook")
    assert source_tag(zs, "noisy", 8) == "noisy8" and source_tag(zs, "missing_hop", 8) == "missing_hop8"
    assert source_tag(zs, "hotpot", None) == "hotpot" and source_tag(zs, "passages", 10) == "k10"
    assert source_tag(cb, None, None) == "nopassages"


@pytest.mark.parametrize("cond,k", [("hotpot", None), ("clean", None), ("noisy", 8), ("missing_hop", 8)])
def test_conditions_match_cs_runner(cond, k):
    #same paragraphs in the same order as C's runs, so the two readers can be compared per question
    cfg = load_config()
    exs = [{**ex(i), "supporting_facts": [["A", 0], ["B", 1]], "answer": "A one"} for i in range(5)]
    mine = condition_passages(exs, cond, k, cfg)
    cs = contexts_for(exs, cond, cfg["sft"], cfg["seed"], k=k)
    for e in exs:
        assert [(p["title"], p["sentences"]) for p in mine[e["_id"]]] == [(t, list(s)) for t, s in cs[e["_id"]]]
        assert [p["rank"] for p in mine[e["_id"]]] == list(range(1, len(cs[e["_id"]]) + 1))
