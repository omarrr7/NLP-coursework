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
        self.device = pick_device()

        self.name = self.base + ("-4bit" if HAS_UNSLOTH and self.lc["load_in_4bit"] else "")
        if adapter:
            # hash of the adapter so a retrained one doesn't use old cached answers
            w = (Path(adapter) / "adapter_model.safetensors").read_bytes()
            self.name += f"+{Path(adapter).name}:{hashlib.sha1(w).hexdigest()[:10]}"

        self.cache = Cache(cache_path or resolve(self.cfg["paths"]["cache_dir"]) / "local.sqlite")
        self.model, self.tok = None, None
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def load(self):
        if self.model is not None:
            return
        if HAS_UNSLOTH:
            model, tok = FastLanguageModel.from_pretrained(
                model_name=self.adapter or self.base,
                max_seq_length=self.lc["max_seq_length"],
                dtype=None,
                load_in_4bit=self.lc["load_in_4bit"],
            )
            FastLanguageModel.for_inference(model)
        else:
            tok = load_tokenizer(self.base)
            model = load_model(self.base, self.device, pick_dtype(self.device))
            if self.adapter:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, self.adapter).merge_and_unload()
            model.eval()
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self.model, self.tok = model, tok

    def key(self, messages):
        return MistralChat.make_key({"model": self.name, "messages": messages,
                                     "params": {"greedy": True, "max_new_tokens": self.max_new_tokens}})

    @torch.no_grad()
    def generate(self, prompts):
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                  use_cache=True, pad_token_id=self.tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        texts = self.tok.batch_decode(new, skip_special_tokens=True)
        n_new = [(row != self.tok.pad_token_id).sum().item() for row in new]
        n_in = enc["attention_mask"].sum(dim=1).tolist()
        return texts, n_in, n_new

    def chat_batch(self, all_messages):
        results = [None] * len(all_messages)
        todo = []
        for i, msgs in enumerate(all_messages):
            hit = self.cache.get(self.key(msgs))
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
            texts, n_in, n_new = self.generate([prompts[i] for i in idx])
            for i, text, pt, ct in zip(idx, texts, n_in, n_new):
                self.cache.put(self.key(all_messages[i]), {"model": self.name}, text, pt, ct)
                results[i] = {"text": text, "prompt_tokens": pt, "completion_tokens": ct, "cached": False}
                self.usage["calls"] += 1
                self.usage["prompt_tokens"] += pt
                self.usage["completion_tokens"] += ct
            if (b // self.batch_size) % 25 == 0:
                print(f"{min(b + self.batch_size, len(todo))}/{len(todo)}")
        return results
