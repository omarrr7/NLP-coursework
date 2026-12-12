# Multi-hop QA on HotpotQA

6CCSANLP group project. We look at how a prompted and a fine-tuned reader cope with noisy retrieved paragraphs in
HotpotQA, whether they get different questions wrong, and whether combining them helps.

The system: a retriever finds the top 10 paragraphs for a question (A), three readers answer from them, and a small
router picks one answer per question.

- J6: Qwen2.5-3B-Instruct fine-tuned with LoRA (C)
- CoT: the same Qwen model, not trained, with a chain-of-thought prompt (B)
- Ministral 3B through the Mistral API (B)
- router: logistic regression per reader, fitted on train_dev only

Every choice was made on train_dev (2000 train questions we held out). Dev was only used at the end, in two
stages, each run once: stage 1 with BM25 passages, stage 2 with the improved retriever and the same frozen readers.

## Results on Dev

EM on all 7405 Dev questions, top 10 passages.

| | stage 1 (BM25) | stage 2 (improved) |
|---|---|---|
| J6 | .335 | .413 |
| CoT | .294 | .358 |
| Ministral | .337 | .407 |
| vote | .356 | .436 |
| **router (final)** | **.380** | **.461** |

Final predictions (official format, answer + supporting facts): `results/final_dev_improved_k10/preds.json`.
Both gold paragraphs in the top 10: 47% of Dev questions with BM25, 66% with the improved retriever.
Every Dev run is logged with its time in `outputs/dev_runs.log`.

## Folders

| folder | what's in it |
|---|---|
| `retrieval/` | corpus, BM25 and the improved (title-link) retriever |
| `src/` | data loading, eval, reader prompts, fine-tuning data, prompted reader |
| `scripts/` | running readers, training, combining readers |
| `prompts/` | prompt templates for the prompted reader |
| `notebooks/` | colab notebooks for the gpu parts |
| `outputs/` | retrieval outputs (passages, recall, configs) and the dev log |
| `results/` | finished runs: `preds.json`, `summary.json`, `answers.csv` |
| `splits/` | the ids of the 2000 train_dev questions |

## Setup

Python 3.12

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-gpu.txt   # only for the Qwen readers (needs a cuda gpu)
```

Mistral key: `export MISTRAL_API_KEY=...`, a colab secret, or a `.env` file (not committed).
HotpotQA is downloaded from Hugging Face the first time. `python scripts/check_setup.py` checks everything loads.

## Rebuild the Dev numbers

No gpu and no model calls, it only uses the saved runs in `results/`.

```bash
gunzip -k outputs/passages_improved_dev.json.gz
python scripts/final_dev.py --train full_J6_improved_k10 all_cot_improved_k10_train_dev all_mistral_improved_k10_train_dev \
    --train-passages outputs/passages_improved_train_dev.json \
    --dev all_finetuned_improved_k10_dev all_cot_improved_k10_dev all_mistral_improved_k10_dev \
    --dev-passages outputs/passages_improved_dev.json --name final_dev_improved_k10
```

Stage 1 is the same with the BM25 runs:

```bash
gunzip -k outputs/passages_bm25_dev.json.gz
python scripts/final_dev.py --train full_J6_bm25_k10 qwen3b_cot_k10_train_dev ministral-3b-2512_zeroshot_bm25k10_train_dev \
    --train-passages outputs/passages_bm25_train_dev.json \
    --dev dev_J6_bm25_k10 qwen3b_cot_k10_dev ministral-3b-2512_zeroshot_bm25k10_dev \
    --dev-passages outputs/passages_bm25_dev.json --name final_dev_bm25_k10
```

Output goes to `outputs/final_dev_*/` and should match `results/final_dev_*/preds.json`. It also adds a line to
`outputs/dev_runs.log`.

To score any predictions file:

```bash
python -m src.evaluate outputs/<run>/preds.json --split train_dev
python -m src.evaluate preds.json --split dev --write-gold gold.json   # writes the gold file
python third_party/hotpot_evaluate_v1.py preds.json gold.json          # official script
```

## Running from scratch

Whole system (retrieval, three readers, router). Needs a gpu and a Mistral key. Finished runs are skipped.

```bash
python scripts/run_all.py --split train_dev --limit 200   # quick test
python scripts/run_all.py --split train_dev               # strategy table on all 2000
```

### Retrieval (A)

The corpus is every context paragraph of the distractor train and dev splits, deduplicated (509,315 paragraphs).
Every query searches the whole corpus, not just the question's own 10 paragraphs.

```bash
python -m retrieval.run build                                    # corpus + BM25 index (once)
python -m retrieval.run retrieve --retriever bm25 --split train_dev
python -m retrieval.run tune                                     # link settings, train_dev only
python -m retrieval.run retrieve --retriever improved --split train_dev
```

- `bm25`: bm25s, Lucene variant, k1=1.5, b=0.75, stopwords + Snowball stemmer
- `improved`: BM25, then in each of the top 3 paragraphs any span that matches another paragraph's title is a link,
  and the 2 best linked paragraphs go right after it
- `expand`: our first two-hop try (question + whole hop-1 paragraph as the second query), worse than BM25, kept as an ablation
- output: `outputs/passages_{retriever}_{split}.json`, top 20 per question with `title`, `sentences`, `rank`, `score`.
  Recall is in `recall_*.json`. Dev files are gzipped.

### Fine-tuned reader (C)

LoRA on Qwen2.5-3B-Instruct (4-bit), same setup as the week 11 notebook. The zero-shot baseline is the same model
without the adapter. Training data is 2000 train questions (none from train_dev) in 10 versions:

| job | contexts | target |
|---|---|---|
| J1_main | 20% gold only, 60% gold + 2/4/8 distractors, 20% one gold paragraph removed | evidence + answer |
| J2_answer_only | as J1 | answer only |
| J3_clean | gold only | evidence + answer |
| J4_no_missing | J1 without the removed-paragraph cases | evidence + answer |
| J5_smart_abstain | as J1 | abstain only if the answer isn't in the paragraph left |
| J6_smart_abstain_cmp | as J1 | as J5, comparison questions always abstain when a paragraph is missing |
| J7_n500 / J7_n1000 | first 500 / 1000 of J1 | as J1 |
| J8_no_distractors | as J1 but no distractors (missing-hop kept) | as J1 |
| J9_no_distractors_any | as J8, missing-hop cases without distractors too | as J1 |

```bash
python scripts/build_sft_data.py
python scripts/check_sft_data.py
python scripts/train_lora.py J6_smart_abstain_cmp
python scripts/run_reader.py --name full_J6_bm25_k10 --backend local --adapter adapters/J6_smart_abstain_cmp \
    --condition passages --passages outputs/passages_bm25_train_dev.json --k 10
```

Other `--condition` values: `hotpot` (the 10 given paragraphs), `clean`, `noisy`, `missing_hop`, `no_gold`. On colab:
`notebooks/person_c_lora_colab.ipynb`.

Trained adapters (J6 is the one we use): https://drive.google.com/drive/folders/18OY66mH06QV_PJfPvFmk6BXxEUQLdsqE
Put the folder in `adapters/J6_smart_abstain_cmp/`.

### Prompted reader (B)

The untrained Qwen2.5-3B-Instruct (4-bit), same base model as J6. Strategies (prompts in `prompts/`): `zeroshot`,
`closedbook`, `fewshot` (4 fixed training examples, not from train_dev), `cot` (300 tokens), `sc` (5 CoT samples at
0.7, majority vote).

```bash
python -m src.prompt_reader --strategy cot --passages outputs/passages_bm25_train_dev.json --k 10
python scripts/run_verifier.py --passages outputs/passages_bm25_train_dev.json --k 10 --a-run <A> --b-run <B> --always
python scripts/complementarity.py --a-run <A> --b-run <B> --label bm25_k10 --out results/complementarity_bm25
```

On colab: `notebooks/person_b_colab.ipynb`.

## Run names in results/

- `qwen3b_<job>_<condition>`: 200 train_dev questions (fine-tuning ablations, noise conditions)
- `full_<reader>_...`: all 2000 train_dev questions
- `..._bm25_k10` / `..._improved_k10`: top 10 passages from that retriever
- `dev_...`, `..._dev`: the official Dev set. `final_dev_...`: the router on Dev
- `strategies_*.json`: the combination table (vote, cascade, router, ...) on train_dev

## Credits

- HotpotQA (Yang et al., 2018), CC BY-SA 4.0, and the official eval script (Apache 2.0)
- module materials: mistral client and `basic_prompt` from the week 7 skeleton, the RAG prompt from the week 9 demo,
  the LoRA setup from the week 11 notebook
- models: Qwen2.5-3B-Instruct (4-bit, unsloth on Hugging Face) and Ministral 3B through the Mistral API
- libraries: unsloth, trl, peft and transformers for LoRA, bm25s and PyStemmer for retrieval
