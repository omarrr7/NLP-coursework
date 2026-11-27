import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from .config import load_config, resolve


def get_api_key():
    key = os.environ.get("MISTRAL_API_KEY")
    if key:
        return key
    try:
        from google.colab import userdata
        key = userdata.get("MISTRAL_API_KEY")
        if key:
            return key
    except Exception:
        pass
    env = resolve(".env")
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("MISTRAL_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"')
    raise RuntimeError("MISTRAL_API_KEY not set")


def make_client():
    try:
        from mistralai import Mistral
    except ImportError:
        from mistralai.client import Mistral
    return Mistral(api_key=get_api_key())


# saves every response so we don't pay twice for the same prompt
class Cache:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, request TEXT, response TEXT, "
                        "prompt_tokens INT, completion_tokens INT, created REAL)")
        self.db.commit()

    def get(self, key):
        with self.lock:
            row = self.db.execute("SELECT response, prompt_tokens, completion_tokens FROM calls WHERE key=?",
                                  (key,)).fetchone()
        if row is None:
            return None
        return {"text": row[0], "prompt_tokens": row[1], "completion_tokens": row[2], "cached": True}

    def put(self, key, request, text, pt, ct):
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?)",
                            (key, json.dumps(request), text, pt, ct, time.time()))
            self.db.commit()


class MistralChat:
    def __init__(self, cfg=None, client=None, cache_path=None):
        self.cfg = cfg or load_config()
        m = self.cfg["mistral"]
        self.default_model = m["model"]
        self.defaults = {"temperature": m["temperature"], "max_tokens": m["max_tokens"]}
        self.max_retries = m.get("max_retries", 6)
        self.cache = Cache(cache_path or resolve(self.cfg["paths"]["cache_dir"]) / "mistral.sqlite")
        self._client = client
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._lock = threading.Lock()

    @property
    def client(self):
        if self._client is None:
            self._client = make_client()
        return self._client

    @staticmethod
    def make_key(request):
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

    # sample_idx is in the cache key so we can get different samples when temperature > 0
    def chat(self, messages, model=None, sample_idx=0, **params):
        p = {**self.defaults, **params}
        request = {"model": model or self.default_model, "messages": messages, "params": p, "sample_idx": sample_idx}
        key = self.make_key(request)
        hit = self.cache.get(key)
        if hit is not None:
            with self._lock:
                self.usage["cached"] += 1
            return hit

        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.complete(model=request["model"], messages=messages, **p)
                break
            except Exception as e:
                status = getattr(e, "status_code", None)
                # only retry rate limits and server errors
                if (status is not None and status < 500 and status != 429) or attempt == self.max_retries - 1:
                    raise
                time.sleep(min(60, 2 ** attempt))

        text = resp.choices[0].message.content or ""
        pt = resp.usage.prompt_tokens or 0
        ct = resp.usage.completion_tokens or 0
        self.cache.put(key, request, text, pt, ct)
        with self._lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += pt
            self.usage["completion_tokens"] += ct
        return {"text": text, "prompt_tokens": pt, "completion_tokens": ct, "cached": False}


_chat = None


def basic_prompt(question, model="mistral-small-latest"):
    global _chat
    if _chat is None:
        _chat = MistralChat()
    return _chat.chat([{"role": "user", "content": question}], model=model)["text"]
