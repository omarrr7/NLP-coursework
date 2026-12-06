import hashlib
from pathlib import Path

import torch

try:
    from unsloth import FastLanguageModel  # has to be imported before transformers
    HAS_UNSLOTH = torch.cuda.is_available()
except Exception:
    HAS_UNSLOTH = False

from .config import load_config, resolve
from .hf_utils import chat_text, load_model, load_tokenizer, pick_device, pick_dtype
from .llm import Cache, MistralChat


# open model (base or base + lora adapter), same cache as the mistral calls
class LocalChat:
    def __init__(self, cfg=None, base_model=None, adapter=None, cache_path=None):
        self.cfg = cfg or load_config()
        self.lc = self.cfg["lora"]
        self.base = base_model or self.lc["base_model"]
        self.adapter = adapter
        self.batch_size = self.cfg["local"]["batch_size"]
        self.max_new_tokens = self.cfg["local"]["max_new_tokens"]
        # longest prompt + answer the model takes. the training value (4096) unless a run sets it higher:
        # at K = 20 the longest prompt is 4850 tokens. qwen2.5 itself handles 32k
        self.max_seq_length = self.lc["max_seq_length"]
        self.device = pick_device()

        self.name = self.base + ("-4bit" if HAS_UNSLOTH and self.lc["load_in_4bit"] else "")
        if adapter:
            # hash of the adapter so a retrained one doesn't use old cached answers
            w = (Path(adapter) / "adapter_model.safetensors").read_bytes()
            self.name += f"+{Path(adapter).name}:{hashlib.sha1(w).hexdigest()[:10]}"

        self.cache = Cache(cache_path or resolve(self.cfg["paths"]["cache_dir"]) / "local.sqlite")
        self.model, self.tok = None, None
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0}

    # repo and pinned commit to load (config.yaml). in 4-bit, unsloth swaps base_model for its own 4-bit repo
    # and drops a revision given for the original name, so the pin goes on the 4-bit repo directly.
    # with an adapter, unsloth reads the base from the adapter's config: that load stays as it was (same repo)
    def pretrained(self):
        if self.base != self.lc["base_model"]:
            return self.base, None
        if HAS_UNSLOTH:
            if self.lc["load_in_4bit"] and self.lc.get("quantized_model"):
                return self.lc["quantized_model"], self.lc.get("quantized_revision")
            return self.base, None
        return self.base, self.lc.get("base_revision")

    # config.yaml local.dtype (float16, what unsloth picked on C's T4). None = unsloth's own choice
    def dtype(self):
        name = self.cfg["local"].get("dtype")
        return getattr(torch, name) if name else None

    # the gpu, for run configs
    def device_name(self):
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else self.device

    # "repo@commit" for run configs, so every result names the exact weights
    def checkpoint(self):
        name, revision = self.pretrained()
        return f"{name}@{revision}" if revision else name

    def load(self):
        if self.model is not None:
            return
        name, revision = self.pretrained()
        if HAS_UNSLOTH:
            pin = {} if self.adapter or revision is None else {"revision": revision}
            model, tok = FastLanguageModel.from_pretrained(
                model_name=self.adapter or name,
                max_seq_length=self.max_seq_length,
                dtype=self.dtype(),
                load_in_4bit=self.lc["load_in_4bit"],
                **pin,
            )
            FastLanguageModel.for_inference(model)
        else:
            tok = load_tokenizer(name, revision=revision)
            model = load_model(name, self.device, pick_dtype(self.device), revision=revision)
            if self.adapter:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, self.adapter).merge_and_unload()
            model.eval()
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self.model, self.tok = model, tok

    # greedy keys are the same as before max_new_tokens/temperature were options, so old cached answers still match
    def key(self, messages, max_new_tokens=None, temperature=0.0, sample_idx=0):
        n = max_new_tokens or self.max_new_tokens
        if temperature > 0:
            params = {"temperature": temperature, "top_p": 1.0, "max_new_tokens": n}
            return MistralChat.make_key({"model": self.name, "messages": messages, "params": params,
                                         "sample_idx": sample_idx})
        return MistralChat.make_key({"model": self.name, "messages": messages,
                                     "params": {"greedy": True, "max_new_tokens": n}})

    # temperature > 0 samples (top_p 1, no top_k, like the mistral api), seed makes a batch repeatable
    @torch.no_grad()
    def generate(self, prompts, max_new_tokens=None, temperature=0.0, seed=None):
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        if temperature > 0:
            torch.manual_seed(seed or 0)
            decoding = {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0}
        else:
            decoding = {"do_sample": False}
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens or self.max_new_tokens, **decoding,
                                  use_cache=True, pad_token_id=self.tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        texts = self.tok.batch_decode(new, skip_special_tokens=True)
        n_new = [(row != self.tok.pad_token_id).sum().item() for row in new]
        n_in = enc["attention_mask"].sum(dim=1).tolist()
        return texts, n_in, n_new

    # max_new_tokens: None = config value (64). sample_idx: a different sample when temperature > 0
    def chat_batch(self, all_messages, max_new_tokens=None, temperature=0.0, sample_idx=0):
        opts = {"max_new_tokens": max_new_tokens, "temperature": temperature, "sample_idx": sample_idx}
        results = [None] * len(all_messages)
        todo = []
        for i, msgs in enumerate(all_messages):
            hit = self.cache.get(self.key(msgs, **opts))
            if hit is not None:
                results[i] = hit
                self.usage["cached"] += 1
            else:
                todo.append(i)
        if not todo:
            return results

        self.load()
        prompts = {i: chat_text(self.tok, all_messages[i], add_generation_prompt=True) for i in todo}
        todo.sort(key=lambda i: len(prompts[i]))  # less padding
        for b in range(0, len(todo), self.batch_size):
            idx = todo[b:b + self.batch_size]
            # the seed depends on the sample and the batch, so it is only repeatable from an empty cache
            seed = 1000 * sample_idx + b // self.batch_size
            texts, n_in, n_new = self.generate([prompts[i] for i in idx], max_new_tokens, temperature, seed)
            for i, text, pt, ct in zip(idx, texts, n_in, n_new):
                self.cache.put(self.key(all_messages[i], **opts), {"model": self.name, **opts}, text, pt, ct)
                results[i] = {"text": text, "prompt_tokens": pt, "completion_tokens": ct, "cached": False}
                self.usage["calls"] += 1
                self.usage["prompt_tokens"] += pt
                self.usage["completion_tokens"] += ct
            if (b // self.batch_size) % 25 == 0:
                print(f"{min(b + self.batch_size, len(todo))}/{len(todo)}")
        return results

    # same call as MistralChat.chat, so scripts can use either backend. one question at a time is slow on a gpu:
    # use chat_batch for many questions. model can't change here, it is loaded once in __init__
    def chat(self, messages, model=None, sample_idx=0, max_tokens=None, temperature=0.0, **_):
        if model and model != self.base:
            raise ValueError(f"LocalChat has {self.base} loaded, not {model}")
        return self.chat_batch([messages], max_new_tokens=max_tokens, temperature=temperature,
                               sample_idx=sample_idx)[0]
