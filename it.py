"""
Caracal SFT Trainer (FIXED FOR 9M+ DATASET)
────────────────────────────────────────────
Fixes:
- OOM kill from Dataset.from_list(9M rows)
- unsafe RAM usage
- slow preprocessing
- CPU overload
- unstable evaluation

Now uses:
- streaming dataset
- bounded sampling
- no full materialization
"""

import os
import sys
import csv
import math
import argparse
import random
import statistics

from datasets import load_dataset, Dataset
import torch
import wandb

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    set_seed,
)

from huggingface_hub import login

# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()

parser.add_argument("--hf_token", required=True)
parser.add_argument("--wandb_key", required=True)

parser.add_argument("--dataset_path", default="/dev/shm/instruct_data")
parser.add_argument("--output_dir", default="/dev/shm/caracal_out")

parser.add_argument("--base_model", default="theophilusowiti/Caracal_GPT")
parser.add_argument("--hub_repo", default="theophilusowiti/Caracal_instruct")

parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--grad_accum", type=int, default=8)

parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--max_length", type=int, default=2048)

args = parser.parse_args()

# ─────────────────────────────────────────────
# ENV (IMPORTANT FOR A100)
# ─────────────────────────────────────────────
CACHE = "/dev/shm/hf_cache"
os.makedirs(CACHE, exist_ok=True)

os.environ.update({
    "HF_HOME": CACHE,
    "HF_DATASETS_CACHE": CACHE,
    "TRANSFORMERS_CACHE": CACHE,
    "HUGGINGFACE_HUB_CACHE": CACHE,
    "TMPDIR": CACHE,
    "TOKENIZERS_PARALLELISM": "false",
})

# ─────────────────────────────────────────────
# AUTH
# ─────────────────────────────────────────────
set_seed(42)
login(token=args.hf_token)
wandb.login(key=args.wandb_key)
wandb.init(project="caracal-sft")

# ─────────────────────────────────────────────
# STREAMING DATASET (THIS FIXES YOUR OOM)
# ─────────────────────────────────────────────
print("Loading dataset in STREAMING mode...")

dataset = load_dataset(
    "csv",
    data_files={
        "train": f"{args.dataset_path}/train.csv",
        "validation": f"{args.dataset_path}/val.csv",
    },
    streaming=True,
)

# ─────────────────────────────────────────────
# SAMPLE CONTROL (CRITICAL FIX)
# ─────────────────────────────────────────────
#TRAIN_SIZE = 700_000
TRAIN_SIZE=180_000
VAL_SIZE = 2_500

def take_stream(ds, n):
    buffer = []
    for i, ex in enumerate(ds):
        if i >= n:
            break
        if ex.get("instruction") and ex.get("output"):
            buffer.append(ex)
    random.shuffle(buffer)
    return Dataset.from_list(buffer)

train_ds = take_stream(dataset["train"], TRAIN_SIZE)
val_ds   = take_stream(dataset["validation"], VAL_SIZE)

print(f"Train: {len(train_ds):,}")
print(f"Val:   {len(val_ds):,}")




# ─────────────────────────────────────────────
# TOKENIZER
# ─────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(
    args.base_model,
    trust_remote_code=True,
    token=args.hf_token,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

def profile_dataset_lengths(ds, name="Train"):
    print(f"\n📊 Analyzing token lengths for {name} Dataset...")
    lengths = []
    
    # Track a subset or full dataset (doing 20k-50k samples gives a perfect statistical picture fast)
    max_profile_samples = min(len(ds), 120_000) 
    
    for i in range(max_profile_samples):
        ex = ds[i]
        prompt = f"<Input>\n{ex['instruction']}\n</Input>\n<Answer>\n"
        answer = f"{ex['output']}</Answer>"
        
        # Tokenize without any truncation or max_length restrictions
        p_tokens = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        a_tokens = tokenizer(answer, add_special_tokens=False)["input_ids"]
        
        # Combined length calculation (+1 accounts for the EOS token)
        total_len = len(p_tokens) + len(a_tokens) + 1
        lengths.append(total_len)
        
    # Calculate statistics
    ds_mean = statistics.mean(lengths)
    ds_median = statistics.median(lengths)
    ds_min = min(lengths)
    ds_max = max(lengths)
    
    try:
        ds_mode = statistics.mode(lengths)
    except statistics.StatisticsError:
        ds_mode = "No unique mode found"
        
    # Count how many examples would actually be cut off by a 1024 limit
    cutoff_count = sum(1 for l in lengths if l > 1024)
    cutoff_percentage = (cutoff_count / max_profile_samples) * 100

    print(f"=== {name} Dataset Length Distribution ===")
    print(f"🔹 Min Length:    {ds_min} tokens")
    print(f"🔹 Max Length:    {ds_max} tokens")
    print(f"🔹 Mean (Avg):    {ds_mean:.2f} tokens")
    print(f"🔹 Median:        {ds_median} tokens")
    print(f"🔹 Mode:          {ds_mode} tokens")
    print(f"⚠️ Outliers > 1024: {cutoff_count} rows ({cutoff_percentage:.2f}%)")
    print("=========================================\n")

# Run it right after your datasets are materialized
profile_dataset_lengths(train_ds, "Train")

# ─────────────────────────────────────────────
# MODEL (SAFE FOR VULAVULA)
# ─────────────────────────────────────────────
model = AutoModelForCausalLM.from_pretrained(
    args.base_model,
    trust_remote_code=True,
    token=args.hf_token,
    torch_dtype=torch.bfloat16,
)

model.config.use_cache = False
model.gradient_checkpointing_enable()

# ─────────────────────────────────────────────
# TOKENIZATION
# ───────────────────────────────────────────
def tokenize(ex):
    prompt = f"<Input>\n{ex['instruction']}\n</Input>\n<Answer>\n"
    answer = f"{ex['output']}</Answer>"

    p = tokenizer(prompt, add_special_tokens=False)
    a = tokenizer(answer, add_special_tokens=False)

    # ── CRITICAL FIX: Calculate true total length before combining ──
    total_estimated_len = len(p["input_ids"]) + len(a["input_ids"]) + 1
    
    # If it exceeds 1024, return empty lists so we can filter it out
    if total_estimated_len > args.max_length:
        return {"input_ids": [], "labels": [], "attention_mask": []}

    # Otherwise, build the clean row
    input_ids = p["input_ids"] + a["input_ids"] + [tokenizer.eos_token_id]
    labels = [-100] * len(p["input_ids"]) + a["input_ids"] + [tokenizer.eos_token_id]

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
    }

print("Tokenizing...")

columns_to_remove = train_ds.column_names

# Map the tokenization function
train_ds = train_ds.map(tokenize, remove_columns=columns_to_remove)
val_ds   = val_ds.map(tokenize, remove_columns=columns_to_remove)

# Purge the empty outlier rows from the datasets
train_ds = train_ds.filter(lambda x: len(x["input_ids"]) > 0)
val_ds   = val_ds.filter(lambda x: len(x["input_ids"]) > 0)

print(f"Post-filter Train size: {len(train_ds):,}")
print(f"Post-filter Val size:   {len(val_ds):,}")
# ─────────────────────────────────────────────
# COLLATOR
# ─────────────────────────────────────────────
collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# ─────────────────────────────────────────────
# TRAINING ARGS (A100 OPTIMIZED)
# ─────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=args.output_dir,

    num_train_epochs=args.epochs,

    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    gradient_accumulation_steps=args.grad_accum,

    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,

    bf16=True,
    tf32=True,

    optim="adamw_torch_fused",
    max_grad_norm=1.0,

    logging_steps=10,

    eval_strategy="epoch",
    save_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",

    dataloader_num_workers=2,
    dataloader_pin_memory=True,

    report_to=["wandb"],

    push_to_hub=True,
    hub_model_id=args.hub_repo,
    hub_token=args.hf_token,
    save_safetensors=False,
)

# ─────────────────────────────────────────────
# TRAINER
# ─────────────────────────────────────────────
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=collator,
)

# ─────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────
print("🚀 Starting SFT training...")
trainer.train()

# ─────────────────────────────────────────────
# EVAL
# ─────────────────────────────────────────────
metrics = trainer.evaluate()
loss = metrics["eval_loss"]

ppl = math.exp(loss) if loss < 20 else float("inf")

print("Eval loss:", loss)
print("Perplexity:", ppl)

# ─────────────────────────────────────────────
# PUSH
# ─────────────────────────────────────────────
trainer.push_to_hub()
tokenizer.push_to_hub(args.hub_repo, token=args.hf_token)

wandb.finish()

print("✅ DONE")
