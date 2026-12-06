# results (200 train_dev questions)
answers.csv = per question answer, gold, em, abstained, answerable. summary.json = metrics + settings. train_logs = LoRA training logs.

B's runs on A's BM25 passages (untrained Qwen, T4): `qwen3b_<strategy>_k<K>_train_dev[_n200]` = config.json (settings, checkpoint, gpu), metrics.json, preds.json, raw.jsonl (per question response, answer, em, f1). k_choice.json = the K choice (K = 2). `qwen3b_zeroshot_bm25k2` = C's prompt on the same passages. K = 2/5/10 ran before max_seq_length_used was recorded: they used the default 4096.

B's Mistral baseline on the same passages: `ministral-3b-2512_zeroshot_bm25k2_train_dev` (all 2,000) and `ministral-3b-2512_zeroshot_bm25k2` (the 200) = Ministral 3B (`ministral-3b-2512`, Mistral API, greedy, 128 tokens), C's evidence prompt via `scripts/run_reader.py --backend mistral`, top 2 BM25 passages. Same format as C's runs (answers.csv, preds.json, raw.jsonl, summary.json), plus retrieval_split_k2.json for the 2,000. The 200 are the same answers as in the 2,000 run (cached).

K = 10 runs (the K in C's `run_all.py`, K = 2 kept as an extra): `qwen3b_cot_k10_train_dev` (all 2,000, B's main reader) and `qwen3b_cot_k10_train_dev_n200` (the 200, same answers), `ministral-3b-2512_zeroshot_bm25k10_train_dev` (all 2,000). Same settings as the K = 2 runs. retrieval_split_k10.json = EM with/without both gold paragraphs in the top 10.
