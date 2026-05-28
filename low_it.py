"""
finetune_caracal.py
────────────────────────────────────────────────────────────────────
Instruction fine-tuning of theophilusowiti/Caracal_GPT (0.7B)
Loads directly from train.csv / val.csv on /dev/shm.

Target runtime: ~10 hours on A100 80GB
  - Tokenising : ~15-30 min  (num_proc=1, fast Rust tokenizer)
  - Training   : ~8-9 hours  (1 epoch, ~280k steps capped dataset)

Usage:
    python finetune_caracal.py \
        --hf_token  hf_xxxx \
        --wandb_key xxxxxxxx \
        --dataset_path /dev/shm/instruct_data \
        --output_dir   /dev/shm/caracal_instruct_out
"""

import os
import sys
import csv
import argparse
import math
from pathlib import Path

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Instruction fine-tune Caracal_GPT")

parser.add_argument("--hf_token",      required=True)
parser.add_argument("--wandb_key",     required=True)
parser.add_argument("--dataset_path",  default="/dev/shm/instruct_data",
                    help="Folder containing train.csv and val.csv")
parser.add_argument("--output_dir",    default="/dev/shm/caracal_instruct_out",
                    help="Checkpoint dir — keep on /dev/shm to avoid filling /dev/sda1")
parser.add_argument("--hub_repo",      default="amidblue/Caracal_instruct")
parser.add_argument("--base_model",    default="theophilusowiti/Caracal_GPT")
parser.add_argument("--epochs",        type=int,   default=1,
                    help="1 epoch over a capped dataset ≈ 10 hrs on A100")
parser.add_argument("--max_train_samples", type=int, default=2_000_000,
                    help="Cap train rows to control runtime. 2M ≈ 8-9 hrs/epoch on A100")
parser.add_argument("--max_val_samples",   type=int, default=50_000,
                    help="Cap val rows to keep eval fast")
parser.add_argument("--batch_size",    type=int,   default=16,
                    help="Increased to 16 — 0.7B fits easily on 80GB")
parser.add_argument("--grad_accum",    type=int,   default=2,
                    help="Effective batch = 16 × 2 = 32")
parser.add_argument("--lr",            type=float, default=2e-5)
parser.add_argument("--max_length",    type=int,   default=512,
                    help="Reduced to 512 — doubles throughput vs 1024")
parser.add_argument("--warmup_ratio",  type=float, default=0.03)
parser.add_argument("--weight_decay",  type=float, default=0.01)
parser.add_argument("--use_lora",      action="store_true")
parser.add_argument("--lora_r",        type=int,   default=64)
parser.add_argument("--lora_alpha",    type=int,   default=128)
parser.add_argument("--lora_dropout",  type=float, default=0.05)

args = parser.parse_args()

# ── Redirect ALL HF cache to /dev/shm so nothing touches /dev/sda1 ────────────
_HF_CACHE = "/dev/shm/hf_cache"
os.makedirs(_HF_CACHE, exist_ok=True)
os.environ["HF_HOME"]                = _HF_CACHE
os.environ["HF_DATASETS_CACHE"]      = _HF_CACHE
os.environ["HUGGINGFACE_HUB_CACHE"]  = _HF_CACHE
os.environ["TRANSFORMERS_CACHE"]     = _HF_CACHE
os.environ["TMPDIR"]                 = _HF_CACHE
os.environ["HF_TOKEN"]               = args.hf_token
os.environ["HUGGING_FACE_HUB_TOKEN"] = args.hf_token
os.environ["WANDB_API_KEY"]          = args.wandb_key
os.environ["WANDB_PROJECT"]          = "caracal-instruct"
os.environ["WANDB_RUN_NAME"]         = "caracal_gpt_0.7b_sft"

# Disable tokenizer parallelism — we use num_proc=1 for map, this avoids
# the "deadlock" warning and the subprocess crash seen with num_proc > 1
os.environ["TOKENIZERS_PARALLELISM"]  = "false"

# ── Imports ────────────────────────────────────────────────────────────────────
import torch
import wandb
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    set_seed,
)
from huggingface_hub import login

if args.use_lora:
    from peft import LoraConfig, get_peft_model, TaskType

# ── Auth ───────────────────────────────────────────────────────────────────────
set_seed(42)
login(token=args.hf_token)
wandb.login(key=args.wandb_key)

print(f"\n{'='*60}")
print(f"  Base model       : {args.base_model}")
print(f"  Hub repo         : {args.hub_repo}")
print(f"  Dataset dir      : {args.dataset_path}")
print(f"  Output dir       : {args.output_dir}")
print(f"  Epochs           : {args.epochs}")
print(f"  Max train samples: {args.max_train_samples:,}")
print(f"  Max val samples  : {args.max_val_samples:,}")
print(f"  Batch size       : {args.batch_size} × {args.grad_accum} grad accum")
print(f"  Max length       : {args.max_length}")
print(f"  LR               : {args.lr}")
print(f"  LoRA             : {args.use_lora}")
print(f"  Device           : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"{'='*60}\n")

# ── Load CSVs directly → DatasetDict ──────────────────────────────────────────
def load_csv_as_dataset(csv_path: str, max_samples: int) -> Dataset:
    """Read up to max_samples rows from a CSV into a HF Dataset."""
    csv.field_size_limit(sys.maxsize)
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not (r.get("instruction") or r.get("output")):
                continue
            rows.append({"instruction": r["instruction"], "output": r["output"]})
            if len(rows) >= max_samples:
                break   # stop early — no need to read the full 9M rows
    print(f"  Loaded {len(rows):,} rows from {csv_path}")
    return Dataset.from_list(rows)

dataset_dir = Path(args.dataset_path)
train_csv   = dataset_dir / "train.csv"
val_csv     = dataset_dir / "val.csv"

for p in [train_csv, val_csv]:
    if not p.exists():
        sys.exit(f"ERROR: {p} not found. Check --dataset_path.")

print("Loading dataset from CSV …")
raw_dataset = DatasetDict({
    "train":      load_csv_as_dataset(str(train_csv), args.max_train_samples),
    "validation": load_csv_as_dataset(str(val_csv),   args.max_val_samples),
})
print(raw_dataset)

# ── Load tokenizer & model ─────────────────────────────────────────────────────
print("\nLoading tokenizer …")
tokenizer = AutoTokenizer.from_pretrained(
    args.base_model, token=args.hf_token, trust_remote_code=True,
)
if tokenizer.pad_token is None:
    tokenizer.pad_token    = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

print("Loading model …")
model = AutoModelForCausalLM.from_pretrained(
    args.base_model,
    token=args.hf_token,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model.resize_token_embeddings(len(tokenizer))

# Use the new gradient checkpointing API to silence the deprecation warning
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.config.use_cache = False

# ── Optional LoRA ──────────────────────────────────────────────────────────────
if args.use_lora:
    print("Applying LoRA …")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

# ── Tokenise ───────────────────────────────────────────────────────────────────
def tokenize(example, tokenizer, max_length=512):
    prompt     = f"<Input>\n{example['instruction']}\n</Input>\n<Answer> Response:\n"
    completion = f"{example['output']}</Answer>"

    prompt_enc     = tokenizer(prompt,     add_special_tokens=False)
    completion_enc = tokenizer(completion, add_special_tokens=False)

    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []

    input_ids      = bos + prompt_enc["input_ids"] + completion_enc["input_ids"] + eos
    attention_mask = [1] * len(input_ids)
    prompt_len     = len(bos) + len(prompt_enc["input_ids"])
    labels         = [-100] * prompt_len + completion_enc["input_ids"] + eos

    if len(input_ids) > max_length:
        input_ids      = input_ids[:max_length]
        attention_mask = attention_mask[:max_length]
        labels         = labels[:max_length]

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

print("\nTokenising …")
tokenised = raw_dataset.map(
    tokenize,
    fn_kwargs={"tokenizer": tokenizer, "max_length": args.max_length},
    remove_columns=["instruction", "output"],
    num_proc=1,         # num_proc=1 uses the fast Rust tokenizer internally —
                        # much faster than spawning 12 Python workers that fight each other
    desc="Tokenising",
)
print(f"  Train examples : {len(tokenised['train']):,}")
print(f"  Val examples   : {len(tokenised['validation']):,}")

# Estimate runtime
steps_per_epoch = math.ceil(len(tokenised["train"]) / (args.batch_size * args.grad_accum))
est_hrs = steps_per_epoch * args.epochs / 3600 * (1/4)  # ~4 steps/sec on A100 for 0.7B
print(f"  Steps/epoch    : ~{steps_per_epoch:,}")
print(f"  Estimated time : ~{est_hrs:.1f} hrs  (at 4 steps/sec on A100)")

# ── Data collator ──────────────────────────────────────────────────────────────
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,
    pad_to_multiple_of=8,
    label_pad_token_id=-100,
)

# ── Training args ──────────────────────────────────────────────────────────────
os.makedirs(args.output_dir, exist_ok=True)

training_args = TrainingArguments(
    output_dir=args.output_dir,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    gradient_accumulation_steps=args.grad_accum,
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_ratio=args.warmup_ratio,
    weight_decay=args.weight_decay,
    optim="adamw_torch_fused",
    bf16=True,
    fp16=False,
    tf32=True,

    # Epoch-based — eval, save, and log train+val loss every epoch
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    logging_dir=os.path.join(args.output_dir, "logs"),
    report_to=["wandb"],
    push_to_hub=True,
    hub_model_id=args.hub_repo,
    hub_token=args.hf_token,
    hub_strategy="every_save",
    dataloader_num_workers=4,
    dataloader_pin_memory=True,
    seed=42,
    data_seed=42,
)

# ── Trainer ────────────────────────────────────────────────────────────────────
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenised["train"],
    eval_dataset=tokenised["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# ── Train ──────────────────────────────────────────────────────────────────────
print("\n🚀 Starting training …\n")
train_result = trainer.train()

trainer.log_metrics("train", train_result.metrics)
trainer.save_metrics("train", train_result.metrics)
trainer.save_state()

# ── Final eval ─────────────────────────────────────────────────────────────────
print("\n📊 Running final evaluation …")
eval_metrics = trainer.evaluate()
trainer.log_metrics("eval", eval_metrics)
trainer.save_metrics("eval", eval_metrics)
print(f"  Final eval loss  : {eval_metrics['eval_loss']:.4f}")
print(f"  Final perplexity : {math.exp(eval_metrics['eval_loss']):.2f}")

# ── Merge LoRA & push ──────────────────────────────────────────────────────────
if args.use_lora:
    print("\nMerging LoRA weights …")
    model = model.merge_and_unload()

print(f"\n⬆️  Pushing to hub: {args.hub_repo} …")
trainer.push_to_hub(commit_message="Final instruction fine-tuned Caracal_GPT 0.7B", blocking=True)
tokenizer.push_to_hub(args.hub_repo, token=args.hf_token)

print(f"\n✅ Done! https://huggingface.co/{args.hub_repo}")
wandb.finish()
