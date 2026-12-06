# Builds the fixed retrieval corpus: every context paragraph from the HotpotQA
# distractor Train + Dev splits (gold and distractor paragraphs alike), pooled and
# deduplicated by (title, text). Retrieval always searches this whole corpus,
# never the 10 paragraphs that come with a question.
import json
from pathlib import Path

from src.config import load_config, resolve
from src.data import load_split

CORPUS_FILE = "corpus.jsonl"


def paragraph_text(sentences):
    # HotpotQA sentences keep their leading spaces, so "".join gives the original paragraph
    return "".join(sentences)


def iter_contexts(split, cfg):
    ds = load_split(split, cfg).select_columns(["context"])
    for batch in ds.iter(batch_size=2000):
        for ctx in batch["context"]:
            for title, sents in zip(ctx["title"], ctx["sentences"]):
                yield title, list(sents)


def build_corpus(cfg=None, splits=("train", "validation")):
    cfg = cfg or load_config()
    seen = {}
    paragraphs = []
    stats = {"paragraphs_before_dedup": 0, "per_split": {}}
    for split in splits:
        n = 0
        for title, sents in iter_contexts(split, cfg):
            n += 1
            key = (title, paragraph_text(sents))
            if key in seen:
                continue
            seen[key] = len(paragraphs)
            paragraphs.append({"pid": len(paragraphs), "title": title, "sentences": sents})
        stats["per_split"][split] = n
        stats["paragraphs_before_dedup"] += n

    stats["corpus_size"] = len(paragraphs)
    stats["unique_titles"] = len({p["title"] for p in paragraphs})
    stats["duplicates_removed"] = stats["paragraphs_before_dedup"] - stats["corpus_size"]
    stats["dedup_key"] = "(title, text)"
    stats["splits"] = list(splits)
    return paragraphs, stats


def corpus_path(cfg=None):
    cfg = cfg or load_config()
    return resolve(cfg["paths"]["data_dir"]) / CORPUS_FILE


def save_corpus(paragraphs, stats, cfg=None):
    cfg = cfg or load_config()
    path = corpus_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in paragraphs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    out = resolve(cfg["paths"]["outputs_dir"]) / "corpus_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=1))
    return path


def load_corpus(cfg=None):
    path = corpus_path(cfg)
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found, run: python -m retrieval.run build")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]
