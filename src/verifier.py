#disagreement-triggered verification (S4) and always-verify (control C1)
#two readers answer the same question; if they agree we keep the answer, if not a verifier
#prompt checks both against the context and picks one
import random
import re

from .config import ROOT
from .reader_format import ABSTAIN, format_context

import sys
sys.path.insert(0, str(ROOT / "third_party"))
from hotpot_evaluate_v1 import normalize_answer  #noqa: E402

VERDICT = re.compile(r"verdict\W*\s*(a|b|none|yes|no)\b", re.I)


def load_prompt(name):
    return (ROOT / "prompts" / f"{name}.txt").read_text()


#one pass over the template only: passages and answers can contain {question} etc.
def fill(template, **parts):
    return re.sub(r"\{(\w+)\}", lambda m: parts.get(m.group(1), m.group(0)), template)


def same(a, b):
    return normalize_answer(a) == normalize_answer(b)


#last "Verdict: X" in the reply, or a reply that is just the letter/word
def parse_verdict(text):
    found = VERDICT.findall(text or "")
    if found:
        return found[-1].upper()
    bare = (text or "").strip().strip("*.` ").upper()
    return bare if bare in {"A", "B", "NONE", "YES", "NO"} else None


#random but fixed order per question, so the verifier can't just favour the first slot
def order(qid, seed):
    return random.Random(f"{seed}|{qid}|verify").random() < 0.5


def two_prompt(template, question, paragraphs, first, second):
    return fill(template, context=format_context(paragraphs), question=question, a=first, b=second)


def one_prompt(template, question, paragraphs, answer):
    return fill(template, context=format_context(paragraphs), question=question, a=answer)


#what the hybrid answers when the verifier can't decide
def fallback_answer(a, b, rule):
    if rule == "a":
        return a
    if rule == "b":
        return b
    return ABSTAIN


def decide_two(verdict, swapped, a, b, fallback):
    if verdict in ("A", "B"):
        pick_first = verdict == "A"
        first_is_a = not swapped
        return a if pick_first == first_is_a else b
    return fallback_answer(a, b, fallback)


def decide_one(verdict, answer):
    return ABSTAIN if verdict == "NO" else answer
