import random

from .reader_format import ABSTAIN, build_target, build_user_message

# every job uses the same questions, each one changes the data or the target compared to J1
JOBS = {
    "J1_main": {"target": "evidence", "mix": "main"},
    "J2_answer_only": {"target": "answer", "mix": "main"},
    "J3_clean": {"target": "evidence", "mix": "clean"},
    "J4_no_missing": {"target": "evidence", "mix": "no_missing"},
    # like J1 but only abstains when the answer isn't in the gold paragraph that's left
    "J5_smart_abstain": {"target": "evidence", "mix": "main", "missing_target": "auto"},
    # J5 + comparison questions abstain too
    "J6_smart_abstain_cmp": {"target": "evidence", "mix": "main", "missing_target": "auto_cmp"},
    # J1 with fewer training questions (the first n of the same 2000)
    "J7_n500": {"target": "evidence", "mix": "main", "n": 500},
    "J7_n1000": {"target": "evidence", "mix": "main", "n": 1000},
    # J1 but the noisy ones are clean, missing-hop ones stay, so only the distractors change
    "J8_no_distractors": {"target": "evidence", "mix": "no_distractors"},
    # J8 learned "distractors = abstain", so here the missing-hop ones have no distractors either
    "J9_no_distractors_any": {"target": "evidence", "mix": "no_distractors", "missing_k": 0},
}


def split_gold(ex):
    ctx = {t: sents for t, sents in ex["context"]}
    gold_titles = {t for t, _ in ex["supporting_facts"] if t in ctx}
    gold = [(t, s) for t, s in ex["context"] if t in gold_titles]
    distractors = [(t, s) for t, s in ex["context"] if t not in gold_titles]
    # some supporting facts point to sentences that don't exist
    facts = [(t, i) for t, i in ex["supporting_facts"] if t in ctx and 0 <= i < len(ctx[t])]
    return gold, distractors, facts


def make_context(ex, kind, cfg, seed, extra_distractors=None):
    gold, distractors, _ = split_gold(ex)
    if extra_distractors:
        gold_titles = {g[0] for g in gold}
        distractors = distractors + [p for p in extra_distractors if p[0] not in gold_titles]
    if kind == "missing_hop" and len(gold) < 2:
        kind = "noisy"
    rng = random.Random(f"{seed}|{ex['_id']}|{kind}")
    info = {"kind": kind, "k": 0, "dropped_title": None, "dropped_has_answer": None, "answer_in_kept": None}

    if kind == "clean":
        shown = list(gold)
    elif kind == "noisy":
        k = min(rng.choice(cfg["noisy_k"]), len(distractors))
        shown = gold + rng.sample(distractors, k)
        info["k"] = k
    elif kind == "missing_hop":
        drop = rng.choice(gold)
        kept = [g for g in gold if g[0] != drop[0]]
        k = min(rng.choice(cfg["missing_hop_k"]), len(distractors))
        shown = kept + rng.sample(distractors, k)
        info["k"] = k
        info["dropped_title"] = drop[0]
        # did we drop the paragraph that has the answer? (for error analysis later)
        if ex["answer"].lower() not in ("yes", "no"):
            info["dropped_has_answer"] = ex["answer"].lower() in " ".join(drop[1]).lower()
            kept_text = " ".join(" ".join(g[1]) for g in kept).lower()
            info["answer_in_kept"] = ex["answer"].lower() in kept_text
    elif kind == "no_gold":
        k = min(rng.choice(cfg["missing_hop_k"]), len(distractors))
        shown = rng.sample(distractors, k)
        info["k"] = k
    else:
        raise ValueError(kind)

    rng.shuffle(shown)
    return shown, info


def evidence_refs(paragraphs, facts):
    pos = {t: i for i, (t, _) in enumerate(paragraphs, start=1)}
    return sorted((pos[t], s) for t, s in facts if t in pos)


def assign_kinds(qids, cfg, seed):
    order = sorted(qids)
    random.Random(f"{seed}|kinds").shuffle(order)
    n_clean = round(len(order) * cfg["mix"]["clean"])
    n_missing = round(len(order) * cfg["mix"]["missing_hop"])
    kinds = {}
    for i, q in enumerate(order):
        if i < n_clean:
            kinds[q] = "clean"
        elif i < n_clean + n_missing:
            kinds[q] = "missing_hop"
        else:
            kinds[q] = "noisy"
    return kinds


def build_example(ex, kind, target, cfg, seed, missing_target=None):
    paragraphs, info = make_context(ex, kind, cfg, seed)
    _, _, facts = split_gold(ex)
    missing_target = missing_target or cfg["missing_hop_target"]
    # auto: yes/no questions need both paragraphs, so those still abstain
    if missing_target == "auto":
        abstain = not info["answer_in_kept"]
    elif missing_target == "auto_cmp":
        abstain = not info["answer_in_kept"] or ex["type"] == "comparison"
    else:
        abstain = missing_target == "abstain"
    if info["kind"] == "missing_hop" and abstain:
        answer, refs = ABSTAIN, []
    else:
        answer, refs = ex["answer"], evidence_refs(paragraphs, facts)
    record = {"messages": [
        {"role": "user", "content": build_user_message(ex["question"], paragraphs, target)},
        {"role": "assistant", "content": build_target(answer, refs, target)},
    ]}
    meta = {"_id": ex["_id"], "type": ex["type"], **info, "n_paragraphs": len(paragraphs)}
    return record, meta


def build_job(job, examples, kinds, cfg, seed):
    spec = JOBS[job]
    records, metas = [], []
    for ex in examples:
        kind = kinds[ex["_id"]]
        if spec["mix"] == "clean":
            kind = "clean"
        elif spec["mix"] == "no_missing" and kind == "missing_hop":
            kind = "noisy"
        elif spec["mix"] == "no_distractors" and kind == "noisy":
            kind = "clean"
        job_cfg = dict(cfg, missing_hop_k=[spec["missing_k"]]) if "missing_k" in spec else cfg
        r, m = build_example(ex, kind, spec["target"], job_cfg, seed, spec.get("missing_target"))
        records.append(r)
        metas.append(m)
    return records, metas


def sample_questions(train_fit, n_train, n_val, seed):
    by_id = {ex["_id"]: ex for ex in train_fit}
    picked = random.Random(f"{seed}|sft-sample").sample(sorted(by_id), n_train + n_val)
    return [by_id[q] for q in picked[:n_train]], [by_id[q] for q in picked[n_train:]]
