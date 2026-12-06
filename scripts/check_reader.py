# tests the reader pipeline without the api: a fake model that always gives the gold
# answer + evidence, so everything should come out as EM 1.0
import random
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config
from src.data import load_examples
from src.evaluate import score
from src.llm import MistralChat
from src.reader import contexts_for, run_reader, to_prediction
from src.reader_format import build_target
from src.sft_data import evidence_refs, split_gold


def fake_client(by_question):
    class Chat:
        def complete(self, model, messages, **kw):
            msg = messages[-1]["content"]
            ex = by_question[msg.rsplit("Question: ", 1)[1]]
            paras = [(t, None) for t in re.findall(r"^\[P\d+\] (.*)$", msg, re.M)]
            text = build_target(ex["answer"], evidence_refs(paras, split_gold(ex)[2]))
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                                   usage=SimpleNamespace(prompt_tokens=len(msg) // 4, completion_tokens=10))
    return SimpleNamespace(chat=Chat())


def main():
    cfg = load_config()
    examples = sorted(random.Random(0).sample(load_examples("train_dev", cfg), 100), key=lambda e: e["_id"])
    by_q = {ex["question"]: ex for ex in examples}

    with tempfile.TemporaryDirectory() as tmp:
        llm = MistralChat(cfg, client=fake_client(by_q), cache_path=Path(tmp) / "c.sqlite")
        for cond, k in [("clean", None), ("noisy", 8), ("hotpot", None)]:
            ctx = contexts_for(examples, cond, cfg["sft"], cfg["seed"], k=k)
            m = score(to_prediction(run_reader(llm, examples, ctx, workers=8)), examples)
            assert m["em"] == 1.0 and m["sp_em"] == 1.0, (cond, m["em"], m["sp_em"])
            print(f"{cond} k={k}: EM {m['em']:.2f} sp EM {m['sp_em']:.2f}")
        before = llm.usage["calls"]
        run_reader(llm, examples, contexts_for(examples, "clean", cfg["sft"], cfg["seed"]), workers=8)
        assert llm.usage["calls"] == before
        print("second run all from cache")
    print("all checks passed")


if __name__ == "__main__":
    main()
