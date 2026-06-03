import os
import math
import random
import argparse

import torch
import wandb

from datasets import load_dataset, Dataset
from huggingface_hub import login

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    set_seed,
)

# ============================================
# TORCHAO QAT
# ============================================

from torchao.quantization.qat import (
    Int8DynActInt4WeightQATQuantizer,
)

# ============================================
# CLI
# ============================================

parser = argparse.ArgumentParser()

parser.add_argument("--hf_token", required=True)
parser.add_argument("--wandb_key", required=True)

parser.add_argument(
    "--dataset_path",
    default="/dev/shm/instruct_data"
)

parser.add_argument(
    "--output_dir",
    default="/dev/shm/caracal_qat"
)

parser.add_argument(
    "--base_model",
    default="theophilusowiti/Caracal_GPT"
)

parser.add_argument(
    "--hub_repo",
    default="theophilusowiti/Caracal_AfroLlama_int4"
)

parser.add_argument(
    "--epochs",
    type=int,
    default=1
)

parser.add_argument(
    "--batch_size",
    type=int,
    default=1
)

parser.add_argument(
    "--grad_accum",
    type=int,
    default=16
)

parser.add_argument(
    "--lr",
    type=float,
    default=5e-6
)

parser.add_argument(
    "--max_length",
    type=int,
    default=1024
)

args = parser.parse_args()

# ============================================
# ENV
# ============================================

CACHE = "/dev/shm/hf_cache"
os.makedirs(CACHE, exist_ok=True)

os.environ["HF_HOME"] = CACHE
os.environ["HF_DATASETS_CACHE"] = CACHE
os.environ["TRANSFORMERS_CACHE"] = CACHE
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ============================================
# AUTH
# ============================================

set_seed(42)

login(token=args.hf_token)

wandb.login(key=args.wandb_key)

wandb.init(
    project="caracal-int4-qat"
)

# ============================================
# DATASET
# ============================================

print("Loading dataset...")

dataset = load_dataset(
    "csv",
    data_files={
        "train": f"{args.dataset_path}/train.csv",
        "validation": f"{args.dataset_path}/val.csv",
    },
    streaming=True,
)

TRAIN_SIZE = 50_000
VAL_SIZE = 2_000


def take_stream(ds, n):
    buf = []

    for i, ex in enumerate(ds):
        if i >= n:
            break

        if (
            ex.get("instruction")
            and ex.get("output")
        ):
            buf.append(ex)

    random.shuffle(buf)

    return Dataset.from_list(buf)


train_ds = take_stream(
    dataset["train"],
    TRAIN_SIZE
)

val_ds = take_stream(
    dataset["validation"],
    VAL_SIZE
)

print("Train:", len(train_ds))
print("Val:", len(val_ds))

# ============================================
# TOKENIZER
# ============================================

tokenizer = AutoTokenizer.from_pretrained(
    args.base_model,
    trust_remote_code=True,
    token=args.hf_token,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

# ============================================
# TOKENIZATION
# ============================================

def tokenize(ex):

    prompt = (
        f"<Input>\n"
        f"{ex['instruction']}\n"
        f"</Input>\n"
        f"<Answer>\n"
    )

    answer = (
        f"{ex['output']}"
        f"</Answer>"
    )

    p = tokenizer(
        prompt,
        add_special_tokens=False
    )

    a = tokenizer(
        answer,
        add_special_tokens=False
    )

    total_len = (
        len(p["input_ids"])
        + len(a["input_ids"])
        + 1
    )

    if total_len > args.max_length:
        return {
            "input_ids": [],
            "labels": [],
        }

    input_ids = (
        p["input_ids"]
        + a["input_ids"]
        + [tokenizer.eos_token_id]
    )

    labels = (
        [-100] * len(p["input_ids"])
        + a["input_ids"]
        + [tokenizer.eos_token_id]
    )

    return {
        "input_ids": input_ids,
        "labels": labels,
    }


print("Tokenizing...")

cols = train_ds.column_names

train_ds = train_ds.map(
    tokenize,
    remove_columns=cols
)

val_ds = val_ds.map(
    tokenize,
    remove_columns=cols
)

train_ds = train_ds.filter(
    lambda x: len(x["input_ids"]) > 0
)

val_ds = val_ds.filter(
    lambda x: len(x["input_ids"]) > 0
)

print("Post-filter Train:", len(train_ds))
print("Post-filter Val:", len(val_ds))

# ============================================
# COLLATOR
# ============================================

def collator(features):

    max_len = max(
        len(f["input_ids"])
        for f in features
    )

    input_ids = []
    labels = []

    for f in features:

        pad = max_len - len(f["input_ids"])

        input_ids.append(
            f["input_ids"]
            + [tokenizer.pad_token_id] * pad
        )

        labels.append(
            f["labels"]
            + [-100] * pad
        )

    input_ids = torch.tensor(
        input_ids,
        dtype=torch.long
    )

    labels = torch.tensor(
        labels,
        dtype=torch.long
    )

    attention_mask = (
        input_ids != tokenizer.pad_token_id
    ).long()

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }

# ============================================
# LOAD MODEL
# ============================================

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    args.base_model,
    trust_remote_code=True,
    token=args.hf_token,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
)

model.config.use_cache = False

model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    }
)

# ============================================
# TRUE QAT PREPARE
# ============================================

print("Preparing QAT...")

qat_quantizer = (
    Int8DynActInt4WeightQATQuantizer()
)

model = qat_quantizer.prepare(model)

print("QAT model prepared")

# ============================================
# TRAINING
# ============================================

training_args = TrainingArguments(
    output_dir=args.output_dir,

    num_train_epochs=args.epochs,

    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,

    gradient_accumulation_steps=args.grad_accum,

    learning_rate=args.lr,

    lr_scheduler_type="cosine",

    warmup_steps=100,

    bf16=True,
    tf32=True,

    optim="adamw_torch_fused",

    logging_steps=10,

    eval_strategy="epoch",
    save_strategy="epoch",

    save_total_limit=2,

    dataloader_num_workers=8,
    dataloader_pin_memory=True,

    report_to=["wandb"],

    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collator,
)

# ============================================
# TRAIN
# ============================================

print("Starting QAT training...")

trainer.train()

# ============================================
# EVAL
# ============================================

metrics = trainer.evaluate()

loss = metrics["eval_loss"]

ppl = (
    math.exp(loss)
    if loss < 20
    else float("inf")
)

print("Eval loss:", loss)
print("Perplexity:", ppl)

# ============================================
# CONVERT TO QUANTIZED MODEL
# ============================================

print("Converting QAT model...")

model = qat_quantizer.convert(model)

# ============================================
# SAVE
# ============================================

save_path = (
    f"{args.output_dir}/final_int4"
)

os.makedirs(
    save_path,
    exist_ok=True
)

model.save_pretrained(save_path)

tokenizer.save_pretrained(save_path)

print("Saved:", save_path)

wandb.finish()

print("DONE")
