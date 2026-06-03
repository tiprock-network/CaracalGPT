"""
Caracal SFT Trainer — Fixed
────────────────────────────
Fixes applied:
1. [CRITICAL] Replace DataCollatorForLanguageModeling with a custom collator
   that preserves hand-crafted labels (the -100 prompt masking was silently
   overwritten by the stock collator, which re-derives labels from input_ids).
2. [CRITICAL] Removed save_safetensors=False — incompatible with
   load_best_model_at_end=True on modern transformers.
3. [HIGH] Moved gradient_checkpointing_enable() + use_cache=False to just
   before Trainer() construction so they're not stomped by internal setup.
4. [HIGH] Added explicit truncation=False in profile_dataset_lengths to
   prevent tokenizer from silently applying a default max_length.
5. [HIGH] Added pad_to_multiple_of=64 to the collator for A100 throughput.
6. [MEDIUM] Moved wandb.init() after dataset confirmation to avoid ghost runs.
7. [MEDIUM] Wrapped push_to_hub calls in try/finally so tokenizer push always
   runs even if the model push partially fails.
8. [MEDIUM] Added RAM guard comment on TRAIN_SIZE to warn about 700k usage.
9. [MINOR] profile_dataset_lengths now accepts and uses max_length arg so the
   outlier cutoff reflects the actual training max_length, not a hardcoded 1024.
"""

import os
import sys
import math
import argparse
import random
import statistics
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from torch.nn.utils.rnn import pad_sequence
import wandb

from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    set_seed,
)
from huggingface_hub import login

# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()

parser.add_argument("--hf_token",      required=True)
parser.add_argument("--wandb_key",     required=True)

parser.add_argument("--dataset_path",  default="/dev/shm/instruct_data")
parser.add_argument("--output_dir",    default="/dev/shm/caracal_out")

parser.add_argument("--base_model",    default="theophilusowiti/Caracal_GPT")
parser.add_argument("--hub_repo",      default="theophilusowiti/Caracal_instruct")

parser.add_argument("--epochs",        type=int,   default=3)
parser.add_argument("--batch_size",    type=int,   default=16)
parser.add_argument("--grad_accum",    type=int,   default=2)

parser.add_argument("--lr",            type=float, default=2e-5)
parser.add_argument("--max_length",    type=int,   default=2048)

args = parser.parse_args()

# ─────────────────────────────────────────────
# ENV
# ─────────────────────────────────────────────
CACHE = "/dev/shm/hf_cache"
os.makedirs(CACHE, exist_ok=True)

os.environ.update({
    "HF_HOME":                 CACHE,
    "HF_DATASETS_CACHE":       CACHE,
    "TRANSFORMERS_CACHE":      CACHE,
    "HUGGINGFACE_HUB_CACHE":   CACHE,
    "TMPDIR":                  CACHE,
    "TOKENIZERS_PARALLELISM":  "false",
})

# ─────────────────────────────────────────────
# AUTH (wandb deferred until after dataset loads)
# ─────────────────────────────────────────────
set_seed(42)
login(token=args.hf_token)

# ─────────────────────────────────────────────
# STREAMING DATASET
# ─────────────────────────────────────────────
print("Loading dataset in STREAMING mode...")

dataset = load_dataset(
    "csv",
    data_files={
        "train":      f"{args.dataset_path}/train.csv",
        "validation": f"{args.dataset_path}/val.csv",
    },
    streaming=True,
)

# ─────────────────────────────────────────────
# SAMPLE CONTROL
# NOTE: raising TRAIN_SIZE to 700_000 will buffer ~5 GB in RAM before the
# model loads. If you do that, run this script on a node with ≥80 GB RAM
# or switch to a proper IterableDataset pipeline.
# ─────────────────────────────────────────────
TRAIN_SIZE = 300_000
VAL_SIZE   = 2_500

def take_stream(ds, n):
    buffer = []
    for i, ex in enumerate(ds):
        if i >= n:
            break
        if ex.get("instruction") and ex.get("output"):
            buffer.append(ex)
    random.shuffle(buffer)
    return Dataset.from_list(buffer)

train_ds = take_stream(dataset["train"],      TRAIN_SIZE)
val_ds   = take_stream(dataset["validation"], VAL_SIZE)

print(f"Train: {len(train_ds):,}")
print(f"Val:   {len(val_ds):,}")

# ─────────────────────────────────────────────
# WANDB — initialised after dataset is confirmed
# ─────────────────────────────────────────────
wandb.login(key=args.wandb_key)
wandb.init(project="caracal-sft")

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

# ─────────────────────────────────────────────
# DATASET PROFILING
# FIX: pass truncation=False explicitly so the tokenizer never silently
# clips a sequence to its internal default max_length.
# FIX: cutoff threshold is now args.max_length, not a hardcoded 1024.
# ─────────────────────────────────────────────
def profile_dataset_lengths(ds, name="Train"):
    print(f"\n📊 Analysing token lengths for {name} dataset...")
    lengths = []
    max_profile_samples = min(len(ds), 120_000)

    for i in range(max_profile_samples):
        ex = ds[i]
        prompt = f"<Input>\n{ex['instruction']}\n</Input>\n<Answer>\n"
        answer = f"{ex['output']}</Answer>"

        # truncation=False is critical — without it some tokenizers silently
        # clamp to model_max_length and the length stats become meaningless.
        p_tokens = tokenizer(prompt, add_special_tokens=False, truncation=False)["input_ids"]
        a_tokens = tokenizer(answer, add_special_tokens=False, truncation=False)["input_ids"]

        total_len = len(p_tokens) + len(a_tokens) + 1  # +1 for EOS
        lengths.append(total_len)

    ds_mean   = statistics.mean(lengths)
    ds_median = statistics.median(lengths)
    ds_min    = min(lengths)
    ds_max    = max(lengths)

    try:
        ds_mode = statistics.mode(lengths)
    except statistics.StatisticsError:
        ds_mode = "no unique mode"

    cutoff_count      = sum(1 for l in lengths if l > args.max_length)
    cutoff_percentage = (cutoff_count / max_profile_samples) * 100

    print(f"=== {name} dataset length distribution ===")
    print(f"  Min:              {ds_min} tokens")
    print(f"  Max:              {ds_max} tokens")
    print(f"  Mean:             {ds_mean:.2f} tokens")
    print(f"  Median:           {ds_median} tokens")
    print(f"  Mode:             {ds_mode} tokens")
    print(f"  > {args.max_length} (filtered): {cutoff_count} rows ({cutoff_percentage:.2f}%)")
    print("=" * 44)

profile_dataset_lengths(train_ds, "Train")

# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
model = AutoModelForCausalLM.from_pretrained(
    args.base_model,
    trust_remote_code=True,
    token=args.hf_token,
    torch_dtype=torch.bfloat16,
)

# ─────────────────────────────────────────────
# TOKENIZATION
# ─────────────────────────────────────────────
def tokenize(ex):
    prompt = f"<Input>\n{ex['instruction']}\n</Input>\n<Answer>\n"
    answer = f"{ex['output']}</Answer>"

    p = tokenizer(prompt, add_special_tokens=False, truncation=False)
    a = tokenizer(answer, add_special_tokens=False, truncation=False)

    total_len = len(p["input_ids"]) + len(a["input_ids"]) + 1

    if total_len > args.max_length:
        return {"input_ids": [], "labels": [], "attention_mask": []}

    input_ids = p["input_ids"] + a["input_ids"] + [tokenizer.eos_token_id]
    labels    = [-100] * len(p["input_ids"]) + a["input_ids"] + [tokenizer.eos_token_id]

    return {
        "input_ids":      input_ids,
        "labels":         labels,
        "attention_mask": [1] * len(input_ids),
    }

print("Tokenising...")

columns_to_remove = train_ds.column_names

train_ds = train_ds.map(tokenize, remove_columns=columns_to_remove)
val_ds   = val_ds.map(tokenize,   remove_columns=columns_to_remove)

train_ds = train_ds.filter(lambda x: len(x["input_ids"]) > 0)
val_ds   = val_ds.filter(  lambda x: len(x["input_ids"]) > 0)

print(f"Post-filter train size: {len(train_ds):,}")
print(f"Post-filter val size:   {len(val_ds):,}")

# ─────────────────────────────────────────────
# CUSTOM COLLATOR
#
# FIX (critical): DataCollatorForLanguageModeling ignores the `labels` field
# and reconstructs it from `input_ids`, which destroys the -100 prompt masking
# built in tokenize(). This collator passes labels through untouched and only
# pads input_ids / attention_mask.
#
# pad_to_multiple_of=64 aligns tensor widths to A100 Tensor Core boundaries
# for a meaningful throughput gain with no correctness tradeoff.
# ─────────────────────────────────────────────
@dataclass
class SFTDataCollator:
    tokenizer: Any
    pad_to_multiple_of: int = 64

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        input_ids_list      = [torch.tensor(f["input_ids"],      dtype=torch.long) for f in features]
        labels_list         = [torch.tensor(f["labels"],         dtype=torch.long) for f in features]
        attention_mask_list = [torch.tensor(f["attention_mask"], dtype=torch.long) for f in features]

        input_ids      = pad_sequence(input_ids_list,      batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels         = pad_sequence(labels_list,         batch_first=True, padding_value=-100)
        attention_mask = pad_sequence(attention_mask_list, batch_first=True, padding_value=0)

        # Pad to next multiple of pad_to_multiple_of
        seq_len    = input_ids.shape[1]
        remainder  = seq_len % self.pad_to_multiple_of
        if remainder != 0:
            pad_len        = self.pad_to_multiple_of - remainder
            pad_ids        = torch.full((input_ids.shape[0], pad_len), self.tokenizer.pad_token_id, dtype=torch.long)
            pad_labels     = torch.full((labels.shape[0],    pad_len), -100,                        dtype=torch.long)
            pad_mask       = torch.zeros((attention_mask.shape[0], pad_len),                        dtype=torch.long)
            input_ids      = torch.cat([input_ids,      pad_ids],    dim=1)
            labels         = torch.cat([labels,         pad_labels], dim=1)
            attention_mask = torch.cat([attention_mask, pad_mask],   dim=1)

        return {
            "input_ids":      input_ids,
            "labels":         labels,
            "attention_mask": attention_mask,
        }

collator = SFTDataCollator(tokenizer=tokenizer, pad_to_multiple_of=64)

# ─────────────────────────────────────────────
# MODEL CONFIG — deferred to just before Trainer
#
# FIX: gradient_checkpointing_enable() and use_cache=False are set here,
# after the model is fully loaded, so they're not silently undone by
# Trainer's internal setup in some model architectures.
# ─────────────────────────────────────────────
model.config.use_cache = False
model.gradient_checkpointing_enable()

# ─────────────────────────────────────────────
# TRAINING ARGS
# FIX: removed save_safetensors=False — it conflicts with
# load_best_model_at_end=True on modern transformers (checkpoint reload
# expects safetensors by default and will warn or silently use a stale bin).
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

    #eval_strategy="steps",
    #save_strategy="steps",
    #eval_steps=25,
    #save_steps=25,

    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",

    dataloader_num_workers=2,
    dataloader_pin_memory=True,

    report_to=["wandb"],

    push_to_hub=True,
    hub_model_id=args.hub_repo,
    hub_token=args.hf_token,
   # save_safetensors=False,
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
ppl  = math.exp(loss) if loss < 20 else float("inf")

print(f"Eval loss:   {loss}")
print(f"Perplexity:  {ppl}")

# ─────────────────────────────────────────────
# PUSH TO HUB
# FIX: tokenizer push is in a finally block so it always runs even if the
# model push only partially succeeds mid-upload.
# ─────────────────────────────────────────────
try:
    trainer.push_to_hub()
finally:
    tokenizer.push_to_hub(args.hub_repo, token=args.hf_token)

wandb.finish()
print("✅ DONE")
