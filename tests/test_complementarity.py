import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from complementarity import buried, table


def rows(ems, answers=None):
    answers = answers or ["x"] * len(ems)
    return {f"q{i}": {"em": str(e), "answer": a, "gold": "x"} for i, (e, a) in enumerate(zip(ems, answers))}


def test_two_by_two_and_oracle():
    a = rows([1, 1, 0, 0, 1], ["x", "x", "y", "z", "x"])
    b = rows([1, 0, 1, 0, 0], ["x", "w", "x", "z", "v"])
    t = table(a, b, {f"q{i}": "bridge" if i < 3 else "comparison" for i in range(5)})
    assert (t["both"], t["only_a"], t["only_b"], t["neither"]) == (1, 2, 1, 1)
    assert t["oracle"] == 0.8 and round(t["gain"], 3) == 0.2
    #agree on q0 (right) and q3 (both "z", wrong)
    assert t["agree"] == 0.4 and t["agree_wrong"] == 0.5
    assert t["oracle_bridge"] == 1.0 and t["n_comparison"] == 2 and t["only_a_comparison"] == 1


def test_agreement_uses_official_normalisation():
    t = table(rows([1], ["The Beatles."]), rows([1], ["beatles"]))
    assert t["agree"] == 1.0


def test_buried_answer():
    r = {"q": {"em": "0", "gold": "The Black Sun", "answer": "Die Glocke (a device) - Answer: The Black Sun (2005 novel)"}}
    assert buried(r) == 1
    assert buried({"q": {"em": "0", "gold": "The Black Sun", "answer": "Die Glocke"}}) == 0
