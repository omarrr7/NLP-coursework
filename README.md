# NLP coursework - multi-hop QA on HotpotQA

6CCSANLP group project: prompted vs fine-tuned readers with irrelevant retrieved context, and combining them.

## Setup

Python 3.12

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Mistral key: `export MISTRAL_API_KEY=...`, a colab secret called `MISTRAL_API_KEY`, or a `.env` file (don't commit it).

## Data and evaluation

- `splits/train_dev_ids.json`: 2000 train questions we keep for tuning. Dev (HF `validation`) is only used for the final run.
- `src/data.py`: loads HotpotQA in the original json format. `load_examples("train_dev" | "train_fit" | "dev")`
- `src/evaluate.py`: EM/F1 with the official functions (`third_party/hotpot_evaluate_v1.py`)
- `src/llm.py`: mistral client, every call is cached in `cache/`

```bash
python scripts/check_setup.py
python -m src.evaluate outputs/<run>/preds.json --split train_dev
python third_party/hotpot_evaluate_v1.py preds.json gold.json   # official script (gold file via --write-gold)
```

## Retrieval (Person A)

Corpus: every context paragraph from the distractor Train + Dev splits (gold and distractors), deduplicated by (title, text). Retrieval searches this whole corpus, not a question's own 10 paragraphs. Each paragraph is indexed as title + text.

```bash
python -m retrieval.run build                                  # corpus + BM25 index into data/ (once)
python -m retrieval.run retrieve --retriever bm25 --split train_dev
python -m retrieval.run tune                                   # multi-hop settings, train_dev only
python -m retrieval.run retrieve --retriever improved --split train_dev
python -m retrieval.run retrieve --retriever bm25 --split dev --confirm-frozen   # after the freeze only, logged
```

- `bm25`: BM25 (bm25s, Lucene variant, k1=1.5, b=0.75, English stopwords + Snowball stemmer).
- `improved`: two-hop BM25. The top hop-1 paragraphs are appended to the question to form hop-2 queries (finds the bridge entity); paragraph chains are ranked by normalised hop-1 + hop-2 score.
- Outputs in `outputs/`: `passages_{retriever}_{split}.json` = `{question_id: [{title, sentences, rank, score}]}`, top 20, best first, sentences exactly as in HotpotQA, no answers. Also `config_*.json`, `recall_*.json` (both-gold / any-gold / paragraph recall / answer-in-context at K = 2, 5, 10, 20, split by bridge and comparison), `corpus_stats.json`.

## Credits

- HotpotQA (Yang et al., 2018), CC BY-SA 4.0, and the official eval script (Apache 2.0)
- mistral client / `basic_prompt` from the week 7 coursework skeleton
