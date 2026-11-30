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
- `src/reader_format.py`: reader prompt (week 9 wording + sentence ids like `[P1:S0]`) and parsing the model output
  into an answer + supporting facts

```bash
python scripts/check_setup.py
python -m src.evaluate outputs/<run>/preds.json --split train_dev
python third_party/hotpot_evaluate_v1.py preds.json gold.json   # official script (gold file via --write-gold)
```

## Credits

- HotpotQA (Yang et al., 2018), CC BY-SA 4.0, and the official eval script (Apache 2.0)
- mistral client / `basic_prompt` from the week 7 coursework skeleton
