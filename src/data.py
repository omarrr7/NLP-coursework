import json

from datasets import load_dataset

from .config import load_config, resolve


def load_split(split, cfg=None):
    cfg = cfg or load_config()
    return load_dataset(cfg["dataset"]["name"], cfg["dataset"]["config"], split=split)


# HF format -> original hotpot json format (what the eval script uses)
def to_raw(ex):
    sf, ctx = ex["supporting_facts"], ex["context"]
    return {
        "_id": ex["id"],
        "question": ex["question"],
        "answer": ex["answer"],
        "type": ex["type"],
        "level": ex["level"],
        "supporting_facts": [[t, int(s)] for t, s in zip(sf["title"], sf["sent_id"])],
        "context": [[t, list(sents)] for t, sents in zip(ctx["title"], ctx["sentences"])],
    }


def load_train_dev_ids(cfg=None):
    cfg = cfg or load_config()
    with open(resolve(cfg["train_dev"]["ids_file"])) as f:
        return set(json.load(f)["ids"])


# train_dev = held out part of train, train_fit = the rest, dev = official dev set
def load_examples(name, cfg=None):
    cfg = cfg or load_config()
    if name == "dev":
        return [to_raw(ex) for ex in load_split("validation", cfg)]

    held_out = load_train_dev_ids(cfg)
    train = load_split("train", cfg)
    if name == "train_dev":
        return [to_raw(ex) for ex in train if ex["id"] in held_out]
    if name == "train_fit":
        return [to_raw(ex) for ex in train if ex["id"] not in held_out]
    raise ValueError(name)
