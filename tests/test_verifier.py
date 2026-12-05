import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.reader_format import ABSTAIN
from src.verifier import decide_one, decide_two, fill, load_prompt, order, parse_verdict, same, two_prompt


def test_parse_verdict():
    assert parse_verdict("Verdict: A") == "A"
    assert parse_verdict("**Verdict:** b") == "B"
    assert parse_verdict("Verdict - NONE") == "NONE"
    assert parse_verdict("Looking at P2... Verdict: A. Actually Verdict: B") == "B"
    assert parse_verdict("B") == "B" and parse_verdict("Verdict: YES") == "YES"
    assert parse_verdict("Candidate A seems right") is None and parse_verdict("") is None


def test_decide_two_maps_back_through_the_swap():
    assert decide_two("A", False, "x", "y", "b") == "x"
    assert decide_two("A", True, "x", "y", "b") == "y"   #y was shown first
    assert decide_two("B", True, "x", "y", "b") == "x"
    assert decide_two("NONE", False, "x", "y", "b") == "y"
    assert decide_two(None, False, "x", "y", "a") == "x"
    assert decide_two("NONE", False, "x", "y", "abstain") == ABSTAIN


def test_decide_one():
    assert decide_one("YES", "x") == "x" and decide_one("NO", "x") == ABSTAIN and decide_one(None, "x") == "x"


def test_order_is_fixed_and_mixed():
    swaps = [order(f"q{i}", 42) for i in range(200)]
    assert swaps == [order(f"q{i}", 42) for i in range(200)]
    assert 70 < sum(swaps) < 130


def test_prompt_keeps_braces_and_lists_both():
    p = two_prompt(load_prompt("verify_two"), "who {x}?", [("T", ["a {question} b"])], "Paris", "Rome")
    assert "Candidate A: Paris" in p and "Candidate B: Rome" in p and "a {question} b" in p and "who {x}?" in p
    assert "{" not in fill("{a}{b}", a="1", b="2")


def test_same_uses_official_normalisation():
    assert same("The Beatles.", "beatles") and not same("Paris", "Rome")
