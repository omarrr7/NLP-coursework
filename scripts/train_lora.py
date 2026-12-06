# lora fine-tuning, same setup as the week 11 notebook (unsloth + SFTTrainer)
#   python scripts/train_lora.py J1_main
# without a gpu it uses transformers + peft instead (just for small tests)
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

try:
    from unsloth import FastLanguageModel  # import before trl/transformers
    HAS_UNSLOTH = torch.cuda.is_available()
except Exception:
    HAS_UNSLOTH = False

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, resolve


# ============================================
# MODEL + LORA
# ============================================
def load_model_and_tokenizer(base, lc, seed):
    if HAS_UNSLOTH:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base,
            max_seq_length=lc["max_seq_length"],
            dtype=None,
            load_in_4bit=lc["load_in_4bit"],
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=lc["r"],
            target_modules=lc["target_modules"],
            lora_alpha=lc["lora_alpha"],
            lora_dropout=lc["lora_dropout"],
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=seed,
            use_rslora=False,
            loftq_config=None,
        )
        return model, tokenizer

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["lora_alpha"], lora_dropout=lc["lora_dropout"],
                                             target_modules=lc["target_modules"], bias="none", task_type="CAUSAL_LM"))
    return model, tokenizer


# ============================================
# DATA
# ============================================
def load_sft_dataset(path, tokenizer, max_len, limit=None):
    dataset = load_dataset("json", data_files=str(path), split="train")
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))

    # chat template instead of the alpaca prompt, it already adds the end token
    def formatting_prompts_func(examples):
        return {"text": [tokenizer.apply_chat_template(m, tokenize=False) for m in examples["messages"]]}

    dataset = dataset.map(formatting_prompts_func, batched=True)
    n = len(dataset)
    # drop examples that are too long
    dataset = dataset.filter(lambda ex: len(tokenizer(ex["text"])["input_ids"]) <= max_len)
    return dataset, n - len(dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--base")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()

    cfg = load_config()
    lc = cfg["lora"]
    seed = cfg["seed"]
    base = args.base or lc["base_model"]
    data_dir = resolve(cfg["sft"]["out_dir"]) / args.job
    out = Path(args.out) if args.out else resolve(lc["adapters_dir"]) / args.job

    print(f"base model: {base}, unsloth: {HAS_UNSLOTH}")
    model, tokenizer = load_model_and_tokenizer(base, lc, seed)

    train_ds, dropped = load_sft_dataset(data_dir / "train.jsonl", tokenizer, lc["max_seq_length"], args.limit)
    val_limit = max(2, args.limit // 4) if args.limit else None
    val_ds, _ = load_sft_dataset(data_dir / "val.jsonl", tokenizer, lc["max_seq_length"], val_limit)
    print(f"{len(train_ds)} train, {len(val_ds)} val, {dropped} too long")

    # ============================================
    # TRAIN
    # ============================================
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=lc["max_seq_length"],
            packing=False,
            per_device_train_batch_size=lc["per_device_train_batch_size"],
            gradient_accumulation_steps=lc["gradient_accumulation_steps"],
            warmup_steps=lc["warmup_steps"],
            num_train_epochs=lc["num_train_epochs"],
            max_steps=args.max_steps,
            learning_rate=lc["learning_rate"],
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="steps",
            save_steps=lc["save_steps"],
            save_total_limit=2,
            optim=lc["optim"] if cuda else "adamw_torch",
            weight_decay=lc["weight_decay"],
            lr_scheduler_type=lc["lr_scheduler_type"],
            fp16=cuda and not bf16,
            bf16=bf16,
            gradient_checkpointing=not HAS_UNSLOTH,
            seed=seed,
            output_dir=str(resolve("checkpoints") / args.job),
            report_to="none",
        ),
    )

    if HAS_UNSLOTH:
        # only train on the answer, not the question + context
        from unsloth.chat_templates import train_on_responses_only
        trainer = train_on_responses_only(trainer, instruction_part=lc["instruction_part"],
                                          response_part=lc["response_part"])

    if cuda:
        gpu_stats = torch.cuda.get_device_properties(0)
        max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
        print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")

    # resume after a colab disconnect (skip half saved checkpoints)
    ckpt_dir = resolve("checkpoints") / args.job
    done = [c for c in ckpt_dir.glob("checkpoint-*") if (c / "trainer_state.json").exists()]
    resume = max(done, key=lambda c: int(c.name.split("-")[1])) if done else None
    if resume:
        print("resuming from", resume.name)

    t0 = time.time()
    trainer_stats = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    runtime = trainer_stats.metrics["train_runtime"]
    print(f"{runtime / 60:.1f} minutes used for training.")
    if cuda:
        print(f"Peak reserved memory = {round(torch.cuda.max_memory_reserved() / 1024 ** 3, 3)} GB.")

    # ============================================
    # SAVE
    # ============================================
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    log = {"job": args.job, "base_model": base, "unsloth": HAS_UNSLOTH, "lora": lc, "seed": seed,
           "n_train": len(train_ds), "n_val": len(val_ds), "dropped_too_long": dropped,
           "train_runtime_s": round(runtime), "wall_time_s": round(time.time() - t0),
           "log_history": trainer.state.log_history}
    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    print("saved to", out)
    # don't need the checkpoints any more
    shutil.rmtree(ckpt_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
