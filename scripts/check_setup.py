# sanity checks: splits don't overlap, our score() gives the same as the official script, cache works
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_examples, load_train_dev_ids
from src.evaluate import score
from src.llm import MistralChat


def check_splits():
    held = load_train_dev_ids()
    fit = load_examples("train_fit")
    dev = load_examples("train_dev")
    assert len(dev) == len(held)
    assert not held & {ex["_id"] for ex in fit}
    print(f"splits ok: train_fit={len(fit)} train_dev={len(dev)}")
    return dev


def check_eval(gold):
    perfect = {"answer": {d["_id"]: d["answer"] for d in gold},
               "sp": {d["_id"]: d["supporting_facts"] for d in gold}}
    m = score(perfect, gold)
    assert m["em"] == 1 and m["joint_em"] == 1
    assert score({"answer": {}}, gold)["em"] == 0

    # break some answers and compare with what the official script prints
    noisy = {"answer": {d["_id"]: (d["answer"] if i % 3 else "the " + d["answer"] + " x") for i, d in enumerate(gold)},
             "sp": {d["_id"]: d["supporting_facts"][:1] for d in gold}}
    ours = score(noisy, gold)
    with tempfile.TemporaryDirectory() as tmp:
        pf, gf = Path(tmp) / "p.json", Path(tmp) / "g.json"
        pf.write_text(json.dumps(noisy))
        gf.write_text(json.dumps(gold))
        out = subprocess.run([sys.executable, str(ROOT / "third_party/hotpot_evaluate_v1.py"), str(pf), str(gf)],
                             capture_output=True, text=True, check=True).stdout
    official = eval(out.strip().splitlines()[-1])
    for k, v in official.items():
        assert abs(ours[k] - v) < 1e-9, k
    print(f"eval ok: same as official script (em={ours['em']:.4f} f1={ours['f1']:.4f})")


def check_cache():
    calls = []

    class FakeChat:
        def complete(self, **kw):
            calls.append(kw)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Paris"))],
                                   usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1))

    with tempfile.TemporaryDirectory() as tmp:
        llm = MistralChat(client=SimpleNamespace(chat=FakeChat()), cache_path=Path(tmp) / "c.sqlite")
        msgs = [{"role": "user", "content": "capital of France?"}]
        a = llm.chat(msgs)
        b = llm.chat(msgs)
        llm.chat(msgs, sample_idx=1, temperature=0.7)
    assert a["text"] == b["text"] == "Paris" and b["cached"] and len(calls) == 2
    print("cache ok")


if __name__ == "__main__":
    gold = check_splits()
    check_eval(gold)
    check_cache()
    print("all checks passed")
