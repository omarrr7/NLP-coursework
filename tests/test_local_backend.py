#local qwen backend without a gpu: torch/transformers are stubbed (not installed on the mac venv)
#and generate() is replaced, so these test the plumbing (cache keys, options, batching), not the model
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.llm import MistralChat
from src.prompt_reader import load_template, run


def ex(i):
    return {"_id": f"q{i}", "question": f"question {i}?", "answer": "1957", "type": "bridge"}


@pytest.fixture
def LocalChat(monkeypatch):
    torch = types.ModuleType("torch")
    torch.no_grad = lambda: (lambda f: f)
    torch.float16 = "float16"
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    tf = types.ModuleType("transformers")
    tf.AutoModelForCausalLM = tf.AutoTokenizer = object
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.delitem(sys.modules, "src.local_llm", raising=False)
    monkeypatch.delitem(sys.modules, "src.hf_utils", raising=False)
    from src.local_llm import LocalChat
    return LocalChat


@pytest.fixture
def chat(LocalChat, tmp_path, monkeypatch):
    #the prompt is just the user text, no chat template
    monkeypatch.setattr(sys.modules["src.local_llm"], "chat_text", lambda tok, msgs, **kw: msgs[0]["content"])
    cfg = {"lora": {"base_model": "unsloth/Qwen2.5-3B-Instruct", "load_in_4bit": True, "max_seq_length": 4096},
           "local": {"batch_size": 2, "max_new_tokens": 64}, "paths": {"cache_dir": str(tmp_path)}}
    c = LocalChat(cfg, cache_path=tmp_path / "local.sqlite")
    c.calls = []
    c.load = lambda: None
    c.tok = object()

    def generate(prompts, max_new_tokens=None, temperature=0.0, seed=None):
        c.calls.append({"n": len(prompts), "max_new_tokens": max_new_tokens, "temperature": temperature, "seed": seed})
        return [f"Answer: {p} t={temperature} s={seed}" for p in prompts], [10] * len(prompts), [3] * len(prompts)
    c.generate = generate
    return c


def msg(text):
    return [{"role": "user", "content": text}]


def test_greedy_key_is_unchanged_so_old_cached_answers_still_match(chat):
    old = MistralChat.make_key({"model": chat.name, "messages": msg("x"),
                                "params": {"greedy": True, "max_new_tokens": 64}})
    assert chat.key(msg("x")) == old
    assert chat.key(msg("x"), max_new_tokens=64) == old


def test_token_limit_and_samples_get_their_own_cache_entries(chat):
    keys = {chat.key(msg("x")), chat.key(msg("x"), max_new_tokens=256),
            chat.key(msg("x"), temperature=0.7), chat.key(msg("x"), temperature=0.7, sample_idx=1)}
    assert len(keys) == 4
    #greedy answers don't depend on the sample number
    assert chat.key(msg("x"), sample_idx=3) == chat.key(msg("x"))


def test_chat_batch_passes_options_batches_and_caches(chat):
    msgs = [msg(f"q{i}") for i in range(3)]
    out = chat.chat_batch(msgs, max_new_tokens=256)
    assert [c["n"] for c in chat.calls] == [2, 1]  #batch_size 2
    assert all(c["max_new_tokens"] == 256 and c["temperature"] == 0.0 for c in chat.calls)
    assert not any(r["cached"] for r in out)
    again = chat.chat_batch(msgs, max_new_tokens=256)
    assert all(r["cached"] for r in again) and len(chat.calls) == 2
    #a different limit is a new call, not the cached answer
    chat.chat_batch(msgs[:1])
    assert len(chat.calls) == 3


def test_samples_use_different_seeds(chat):
    a = chat.chat_batch([msg("q")], temperature=0.7, sample_idx=0)[0]["text"]
    b = chat.chat_batch([msg("q")], temperature=0.7, sample_idx=1)[0]["text"]
    assert a != b and chat.calls[0]["seed"] != chat.calls[1]["seed"]


def test_chat_is_one_question_through_the_batch_path(chat):
    r = chat.chat(msg("q"), max_tokens=128)
    assert r["text"].startswith("Answer: q") and chat.calls[-1]["max_new_tokens"] == 128
    with pytest.raises(ValueError, match="loaded"):
        chat.chat(msg("q"), model="ministral-3b-2512")


def test_prompt_reader_uses_batches_with_the_local_model(chat):
    rows = run([ex(1), ex(2)], None, load_template("closedbook"), chat, max_tokens=200, temperature=0.0)
    assert [c["n"] for c in chat.calls] == [2] and chat.calls[0]["max_new_tokens"] == 200
    assert rows[0]["_id"] == "q1" and rows[0]["response"].startswith("Answer: Answer the question.")
    assert "question 1?" in rows[0]["response"] and "question 2?" in rows[1]["response"]
    assert rows[0]["gold"] == "1957" and rows[0]["seconds"] is None


def test_pinned_repo_and_commit(chat, monkeypatch):
    chat.lc = {**chat.lc, "base_revision": "base_sha", "quantized_model": "unsloth/q-unsloth-bnb-4bit",
               "quantized_revision": "q_sha"}
    #no cuda: the original repo at its commit
    assert chat.pretrained() == ("unsloth/Qwen2.5-3B-Instruct", "base_sha")
    #gpu, 4-bit: unsloth's 4-bit repo at its commit, since unsloth ignores a revision for the original name
    monkeypatch.setattr(sys.modules["src.local_llm"], "HAS_UNSLOTH", True)
    assert chat.pretrained() == ("unsloth/q-unsloth-bnb-4bit", "q_sha")
    #any other model is not pinned
    chat.base = "Qwen/Qwen2.5-7B-Instruct"
    assert chat.pretrained() == ("Qwen/Qwen2.5-7B-Instruct", None)


def test_pin_keeps_the_cache_name(chat):
    #same weights as before the pin, so old cached answers must still match
    assert chat.name == "unsloth/Qwen2.5-3B-Instruct"


def test_checkpoint_names_repo_and_commit(chat, monkeypatch):
    chat.lc = {**chat.lc, "quantized_model": "unsloth/q-unsloth-bnb-4bit", "quantized_revision": "q_sha"}
    monkeypatch.setattr(sys.modules["src.local_llm"], "HAS_UNSLOTH", True)
    assert chat.checkpoint() == "unsloth/q-unsloth-bnb-4bit@q_sha"


def test_precision_is_fixed_to_what_c_used(chat):
    chat.cfg = {**chat.cfg, "local": {**chat.cfg["local"], "dtype": "float16"}}
    assert chat.dtype() == "float16"
    chat.cfg["local"].pop("dtype")
    assert chat.dtype() is None   #unsloth's own choice


def test_context_limit_is_the_training_one_unless_a_run_raises_it(chat):
    assert chat.max_seq_length == 4096
