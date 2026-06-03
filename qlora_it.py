"""
Caracal SFT Trainer — QLoRA + PEFT (OPTIMIZED)
Target Repo: Caracal_AfroLlama_int4
"""

import os
import math
import argparse
import random
import statistics

import torch
import wandb

from datasets import load_dataset, Dataset
from huggingface_hub import login

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    default_data_collator,
    set_seed,
    BitsAndBytesConfig,
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser()

parser.add_argument("--hf_token", required=True)
parser.add_argument("--wandb_key", required=True)

parser.add_argument("--dataset_path", default="/dev/shm/instruct_data")
parser.add_argument("--output_dir", default="/dev/shm/caracal_out")

parser.add_argument("--base_model", default="theophilusowiti/Caracal_GPT")

parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--grad_accum", type=int, default=8)
parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--max_length", type=int, default=2048)

args = parser.parse_args()

# ─────────────────────────────────────────────
# ENV
# ─────────────────────────────────────────────
CACHE = "/dev/shm/hf_cache"
os.makedirs(CACHE, exist_ok=True)

os.environ.update({
    "HF_HOME": CACHE,
    "HF_DATASETS_CACHE": CACHE,
    "TRANSFORMERS_CACHE": CACHE,
    "TOKENIZERS_PARALLELISM": "false",
})

# ─────────────────────────────────────────────
# AUTH
# ─────────────────────────────────────────────
set_seed(42)
login(token=args.hf_token)
wandb.login(key=args.wandb_key)
wandb.init(project="caracal-afrolama-int4")

# ─────────────────────────────────────────────
# DATASET (SAFE BOUNDING)
# ─────────────────────────────────────────────
print("Loading dataset...")

dataset = load_dataset(
    "csv",
    data_files={
        "train": f"{args.dataset_path}/train.csv",
        "validation": f"{args.dataset_path}/val.csv",
    },
)

TRAIN_SIZE = 600_000
VAL_SIZE = 8_000

train_ds = dataset["train"].select(range(min(TRAIN_SIZE, len(dataset["train"]))))
val_ds = dataset["validation"].select(range(min(VAL_SIZE, len(dataset["validation"]))))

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

# ─────────────────────────────────────────────
# TOKENIZATION
# ─────────────────────────────────────────────
def tokenize(ex):
    prompt = f"<Input>\n{ex['instruction']}\n</Input>\n<Answer>\n"
    answer = f"{ex['output']}</Answer>"

    p = tokenizer(prompt, add_special_tokens=False)
    a = tokenizer(answer, add_special_tokens=False)

    total_len = len(p["input_ids"]) + len(a["input_ids"]) + 1

    if total_len > args.max_length:
        return {"input_ids": [], "labels": []}

    input_ids = p["input_ids"] + a["input_ids"] + [tokenizer.eos_token_id]
    labels = [-100] * len(p["input_ids"]) + a["input_ids"] + [tokenizer.eos_token_id]

    return {
        "input_ids": input_ids,
        "labels": labels,
    }

print("Tokenizing...")

train_ds = train_ds.map(tokenize, remove_columns=train_ds.column_names)
val_ds = val_ds.map(tokenize, remove_columns=val_ds.column_names)

train_ds = train_ds.filter(lambda x: len(x["input_ids"]) > 0)
val_ds = val_ds.filter(lambda x: len(x["input_ids"]) > 0)

print(f"Post-filter Train: {len(train_ds):,}")
print(f"Post-filter Val:   {len(val_ds):,}")

# ─────────────────────────────────────────────
# MODEL (QLORA 4-bit)
# ─────────────────────────────────────────────
print("Loading 4-bit QLoRA model...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    args.base_model,
    trust_remote_code=True,
    token=args.hf_token,
    quantization_config=bnb_config,
    device_map="auto",
)

model.config.use_cache = False
model.gradient_checkpointing_enable()

# prepare for k-bit training
model = prepare_model_for_kbit_training(model)

print("Model loaded in QLoRA mode")

# ─────────────────────────────────────────────
# LoRA CONFIG
# ─────────────────────────────────────────────
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "up_proj",
        "down_proj",
        "gate_proj",
    ],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ─────────────────────────────────────────────
# COLLATOR
# ─────────────────────────────────────────────
def custom_pad_collator(features):
    batch = {
        "input_ids": torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(f["input_ids"]) for f in features],
            batch_first=True,
            padding_value=tokenizer.pad_token_id,
        ),
        "labels": torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(f["labels"]) for f in features],
            batch_first=True,
            padding_value=-100,
        ),
    }

    batch["attention_mask"] = (batch["input_ids"] != tokenizer.pad_token_id).long()
    return batch

collator = custom_pad_collator

# ─────────────────────────────────────────────
# TRAINING ARGS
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

    optim="paged_adamw_8bit",

    logging_steps=10,

    eval_strategy="epoch",
    save_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",

    dataloader_num_workers=4,
    dataloader_pin_memory=True,
    dataloader_prefetch_factor=4,

    report_to=["wandb"],

    push_to_hub=True,
    hub_model_id="Caracal_AfroLlama_int4",
    hub_token=args.hf_token,

#    save_safetensors=True,
    remove_unused_columns=False,
)

# ─────────────────────────────────────────────
# TRAINER
# ─────────────────────────────────────────────
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collator,
)

tokenizer.save_pretrained(args.output_dir)

# ─────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────
print("🚀 Starting QLoRA training...")
trainer.train()

# ─────────────────────────────────────────────
# PUSH
# ─────────────────────────────────────────────
trainer.push_to_hub()
tokenizer.push_to_hub("Caracal_AfroLlama_int4", token=args.hf_token)

wandb.finish()

print("✅ DONE — Caracal_AfroLlama_int4 trained with QLoRA + PEFT")
