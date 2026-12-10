# NLP coursework - multi-hop QA on HotpotQA

6CCSANLP group project: prompted vs fine-tuned readers with irrelevant retrieved context, and combining them.

How it fits together: the retriever (A) finds the top 10 paragraphs for a question, three readers answer from them
(J6 = our fine-tuned Qwen (C), Qwen with a CoT prompt (B), Ministral through the Mistral API), and a small router
picks one answer per question. All choices are made on train_dev; Dev is only used for the final runs.

| folder | what's in it |
|---|---|
| `retrieval/` | corpus, BM25 and the improved (title-link) retriever (A) |
| `src/` | data loading, eval, reader prompts, fine-tuning data (C), prompted reader (B) |
| `scripts/` | running readers, training, combining readers, `run_all.py` |
| `prompts/` | prompt templates for the prompted reader |
| `notebooks/` | colab notebooks for the gpu parts |
| `outputs/` | retrieval outputs (passages, recall, configs) |
| `results/` | finished reader runs (answers + scores per question) |
| `splits/` | the 2000 train questions held out as train_dev |

## Setup

Python 3.12

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-gpu.txt   # only for the fine-tuned reader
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
python -m retrieval.run tune                                   # link-following settings, train_dev only
python -m retrieval.run retrieve --retriever improved --split train_dev
python -m retrieval.run retrieve --retriever bm25 --split dev --confirm-frozen   # after the freeze only, logged
python -m retrieval.run retrieve --retriever improved --split dev --confirm-frozen   # after the freeze only, logged
```

- `bm25`: BM25 (bm25s, Lucene variant, k1=1.5, b=0.75, English stopwords + Snowball stemmer).
- `improved`: BM25 + title-link following. In each of the top 3 BM25 paragraphs, text spans that match the title of another corpus paragraph (2+ words, longest match first) act as links; the 2 links with the highest BM25 score for the question are placed right after the paragraph that mentions them. Settings chosen with `tune` on train_dev only (`outputs/retrieval_tuning_improved_train_dev.json`).
- `expand` (ablation): first two-hop attempt, hop-2 query = question + whole hop-1 paragraph. Scored below BM25 on train_dev (`outputs/retrieval_tuning_expand_train_dev.json`; rows there are labelled `improved` because they were run before the rename).
- Outputs in `outputs/`: `passages_{retriever}_{split}.json` = `{question_id: [{title, sentences, rank, score}]}`, top 20, best first, sentences exactly as in HotpotQA, no answers. Also `config_*.json`, `recall_*.json` (both-gold / any-gold / paragraph recall / answer-in-context at K = 2, 5, 10, 20, split by bridge and comparison), `corpus_stats.json`.
- Dev passages are gzipped to keep the repo small: `gunzip -k outputs/passages_bm25_dev.json.gz` before using them. Each dev retrieval is logged in `outputs/dev_runs.log`.

## Fine-tuned reader

Mistral fine-tuning isn't available any more, so this is LoRA on Qwen2.5-3B-Instruct (4-bit), same setup as the
week 11 notebook. Zero-shot baseline = same model without the adapter.

Training data: 2000 train questions (not from train_dev), 10 versions:

| job | contexts | target |
|---|---|---|
| J1_main | 20% only gold paragraphs, 60% gold + 2/4/8 distractors, 20% one gold paragraph removed | evidence ids + answer |
| J2_answer_only | same as J1 | answer only |
| J3_clean | only gold paragraphs | evidence ids + answer |
| J4_no_missing | like J1 without the removed-paragraph ones | evidence ids + answer |
| J5_smart_abstain | same as J1 | like J1, but only abstains if the answer isn't in the paragraph that's left |
| J6_smart_abstain_cmp | same as J1 | like J5, but comparison questions always abstain when a paragraph is missing |
| J7_n500 / J7_n1000 | first 500 / 1000 of J1 | same as J1 |
| J8_no_distractors | like J1 but the noisy ones are clean (missing-hop kept) | same as J1 |
| J9_no_distractors_any | like J8 but the missing-hop ones have no distractors either | same as J1 |

```bash
python scripts/build_sft_data.py
python scripts/check_sft_data.py
python scripts/train_lora.py J1_main
```

On colab: `notebooks/person_c_lora_colab.ipynb`

Trained adapters (J6 is the one used everywhere): https://drive.google.com/drive/folders/18OY66mH06QV_PJfPvFmk6BXxEUQLdsqE
put the folder in `adapters/J6_smart_abstain_cmp/`.

## Running a reader

```bash
python scripts/run_reader.py --name mistral_zeroshot --limit 200
python scripts/run_reader.py --name qwen3b_zeroshot --backend local
python scripts/run_reader.py --name qwen3b_J1 --backend local --adapter adapters/J1_main
python scripts/run_reader.py --name qwen3b_J1_noisy8 --backend local --adapter adapters/J1_main --condition noisy --k 8
python scripts/check_reader.py
```

`--condition`: `hotpot` (the 10 given paragraphs), `clean`, `noisy`, `missing_hop`, `no_gold` or `passages`
(`{qid: [{"title": ..., "sentences": [...]}]}`, sentences as in hotpot so the evidence ids match). clean/noisy/missing_hop
use gold labels, so we only ran them on train_dev. `noisy --k 8` is the same 10 paragraphs as `hotpot` in a different order.
`missing_hop --k 9` / `no_gold --k 10` fill up to 10 paragraphs with paragraphs from other questions.

Output: `outputs/<name>/preds.json` (official format), `raw.jsonl`, `answers.csv`, `summary.json` (EM/F1 + abstain
scores). `scripts/rescore_runs.py` adds the abstain scores to older runs.

## Prompted reader and hybrid (Person B)

Untrained Qwen2.5-3B-Instruct (4-bit, pinned in `config.yaml`), the same base model as the fine-tuned reader. Needs a cuda gpu.

```bash
python -m src.prompt_reader --passages outputs/passages_bm25_train_dev.json --k 10        # zero-shot on BM25 top 10
python -m src.prompt_reader --strategy cot --passages outputs/passages_bm25_train_dev.json --k 10 --limit 200
python scripts/choose_k.py --runs qwen3b_zeroshot_k2_train_dev qwen3b_zeroshot_k5_train_dev ...   # best F1, smaller K if close
python scripts/run_verifier.py --passages outputs/passages_bm25_train_dev.json --k 10 --a-run <A> --b-run <B> --always
python scripts/complementarity.py --a-run <A> --b-run <B> --label bm25_k10 --out results/complementarity_bm25
python scripts/retrieval_split.py --run <A> --passages outputs/passages_bm25_train_dev.json --k 10
```

Strategies (`--strategy`, prompts in `prompts/`): `zeroshot`, `closedbook`, `fewshot` (4 fixed training examples, seed 42,
not from train_dev), `cot` (300 tokens), `sc` (5 cot samples at 0.7, majority vote, ties go to the greedy answer).
Output: `outputs/<run>/` with `config.json` (incl. the exact checkpoint), `preds.json`, `raw.jsonl`, `metrics.json`.
Dev needs `--split dev --final` (after the freeze, logged). On colab: `notebooks/person_b_colab.ipynb`.

## Whole system

`scripts/run_all.py` runs everything: retrieval -> J6 + B's CoT reader + Ministral -> router. The router is fitted
on train_dev only (`scripts/strategies.py` for the train_dev table, `scripts/final_dev.py` for dev). Needs a gpu and a
Mistral key (`--no-mistral` to skip it).

```bash
python scripts/run_all.py --split train_dev --limit 200        # quick test
python scripts/run_all.py --split train_dev                    # strategy table on all 2000
python scripts/run_all.py --split dev                          # final run (after the freeze)
```

Stage 1 (bm25 passages) is already in `results/`. To rebuild its dev predictions from the saved runs (no model
calls, dev is not run again):

```bash
gunzip -k outputs/passages_bm25_dev.json.gz
python scripts/final_dev.py --train full_J6_bm25_k10 qwen3b_cot_k10_train_dev ministral-3b-2512_zeroshot_bm25k10_train_dev \
    --train-passages outputs/passages_bm25_train_dev.json \
    --dev dev_J6_bm25_k10 qwen3b_cot_k10_dev ministral-3b-2512_zeroshot_bm25k10_dev \
    --dev-passages outputs/passages_bm25_dev.json --name final_dev_bm25_k10
```

Final dev predictions end up in `outputs/final_dev_improved_k10/preds.json` (official format, answer + sp).

## Results

Finished runs are in `results/<run>/` with `answers.csv` (one row per question), `summary.json` (scores) and
`preds.json` (official format). Run names say what was used:

- `qwen3b_<job>_<condition>`: 200 train_dev questions (fine-tuning ablations, noise conditions)
- `full_<reader>_<condition>`: all 2000 train_dev questions
- `..._bm25_k10` / `..._improved_k10`: top 10 passages from that retriever
- `dev_...` and `final_dev_...`: the official dev set. Dev is used in two stages, once each: bm25 passages
  (stage 1) and improved passages (stage 2), same readers and router. Dev runs are logged in `outputs/dev_runs.log`
  and `results/dev_log.csv`.
- `strategies_*.json`: the combination table (vote, cascade, router, ...) on train_dev

## Credits

- HotpotQA (Yang et al., 2018), CC BY-SA 4.0, and the official eval script (Apache 2.0)
- module materials: mistral client / `basic_prompt` from the week 7 skeleton, the rag prompt from the week 9 demo,
  the LoRA setup from the week 11 notebook
- models: Qwen2.5-3B-Instruct (4-bit, from unsloth on hugging face) and Ministral 3B through the Mistral API
- libraries: unsloth, trl, peft and transformers for LoRA, bm25s and PyStemmer for retrieval
