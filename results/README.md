# results (200 train_dev questions)
answers.csv = per question answer, gold, em, abstained, answerable. summary.json = metrics + settings. train_logs = LoRA training logs.

B's runs on A's BM25 passages (untrained Qwen, T4): `qwen3b_<strategy>_k<K>_train_dev[_n200]` = config.json (settings, checkpoint, gpu), metrics.json, preds.json, raw.jsonl (per question response, answer, em, f1). k_choice.json = the K choice (K = 2). `qwen3b_zeroshot_bm25k2` = C's prompt on the same passages. K = 2/5/10 ran before max_seq_length_used was recorded: they used the default 4096.
