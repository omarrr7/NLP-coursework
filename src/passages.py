#passages.json: {question id: [{"title", "sentences"}, ...]}, best first, no labels inside
#"rank" and "score" are optional
import json
import random


#the paragraphs that come with each question, shuffled per question with a fixed seed.
#only used in the tests now: the reader uses C's conditions instead, so both readers match
def from_context(examples, seed):
    out = {}
    for ex in examples:
        paras = list(ex["context"])
        random.Random(f"{seed}-{ex['_id']}").shuffle(paras)
        out[ex["_id"]] = [{"title": t, "sentences": list(s), "rank": i + 1, "score": 0.0}
                          for i, (t, s) in enumerate(paras)]
    return out


#{qid: passages best first} for the questions asked for.
#stops on anything that could give silently wrong scores instead of guessing
def load_passages(path, qids):
    with open(path) as f:
        data = json.load(f)
    missing = [q for q in qids if q not in data]
    if missing:
        raise ValueError(f"{path}: {len(missing)} questions have no entry, e.g. {missing[0]}")
    out = {}
    for q in qids:
        for p in data[q]:
            #extra fields could be labels (e.g. is_gold), which the model must never see
            extra = set(p) - {"title", "sentences", "rank", "score"}
            lost = {"title", "sentences"} - set(p)
            if extra or lost:
                raise ValueError(f"{path}: {q}: unexpected fields {sorted(extra)}, missing fields {sorted(lost)}")
            #joined text instead of a sentence list would shift the supporting-fact sentence ids
            if not isinstance(p["sentences"], list):
                raise ValueError(f"{path}: {q}: sentences must be a list")
        ranked = sum("rank" in p for p in data[q])
        if ranked == 0:
            #no ranks: the list order is the ranking
            out[q] = [{**p, "rank": i} for i, p in enumerate(data[q], 1)]
        elif ranked == len(data[q]):
            out[q] = sorted(data[q], key=lambda p: p["rank"])
        else:
            raise ValueError(f"{path}: {q}: only {ranked} of {len(data[q])} passages have a rank")
    return out


#"[1] Title: sentence sentence ..." per passage.
#hotpot sentences already start with a space, so strip before joining
def format_passages(passages):
    return "\n".join(f"[{i}] {p['title']}: " + " ".join(s.strip() for s in p["sentences"])
                     for i, p in enumerate(passages, 1))
