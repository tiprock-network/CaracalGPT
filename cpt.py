import os
import math
import logging
import argparse
from datetime import datetime
from pathlib import Path

import torch
import wandb
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
from huggingface_hub import HfApi

# ─────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser(description="CPT for lelapa/Inkuba-LM on custom corpus.")
parser.add_argument("--hf_token",       type=str, required=True,  help="HuggingFace API token")
parser.add_argument("--wandb_token",    type=str, required=True,  help="Weights & Biases API token")
parser.add_argument("--data_file",      type=str, default="cptdata.txt")
parser.add_argument("--output_dir",     type=str, default="/dev/shm/Caracal_LM",
                    help="Checkpoint dir — /dev/shm is 42GB RAM-backed, fast writes")
parser.add_argument("--wandb_project",  type=str, default="afri_GemmaCPT")
parser.add_argument("--wandb_run_name", type=str, default=None)
parser.add_argument("--epochs",         type=int, default=3)
parser.add_argument("--context_length", type=int, default=1024)
parser.add_argument("--batch_size",     type=int, default=8)
parser.add_argument("--grad_accum",     type=int, default=4)
parser.add_argument("--lr",             type=float, default=2e-4)
#parser.add_argument("--save_steps",     type=int, default=500, help="Save and push checkpoint every N steps")
parser.add_argument("--hub_model_id",   type=str, default="theophilusowiti/Caracal_LM")
parser.add_argument("--use_lora",       action="store_true", default=False,
                    help="Use LoRA instead of full CPT")
parser.add_argument("--no_push_to_hub", action="store_true", default=False,
                    help="Disable pushing to HuggingFace Hub (push is ON by default)")
args = parser.parse_args()

# Resolve push_to_hub — ON by default, OFF only if --no_push_to_hub is passed
push_to_hub = not args.no_push_to_hub

# ─────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = log_dir / f"cpt_training_{timestamp}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger(__name__)
logger.info(f"Log file       : {log_file}")
logger.info(f"Checkpoint dir : {args.output_dir}  (/dev/shm = 42GB RAM-backed)")
logger.info(f"Push to Hub    : {push_to_hub}")
logger.info(f"Args           : {vars(args)}")

# ─────────────────────────────────────────────
# WandB login + init
# ─────────────────────────────────────────────
wandb.login(key=args.wandb_token)
run_name = args.wandb_run_name or f"Caracal_LM-{timestamp}"
wandb.init(
    project=args.wandb_project,
    name=run_name,
    config={
        "model":          "amidblue/Caracal_GPT",
        "epochs":         args.epochs,
        "context_length": args.context_length,
        "batch_size":     args.batch_size,
        "grad_accum":     args.grad_accum,
        "lr":             args.lr,
        "use_lora":       args.use_lora,
        "data_file":      args.data_file,
        "hub_model_id":   args.hub_model_id,
        "push_to_hub":    push_to_hub,
        "checkpoint_dir": args.output_dir,
        "save_strategy": "epoch",
    }
)
logger.info(f"WandB run: {run_name}")

# ─────────────────────────────────────────────
# HF API — ensure repo exists before training
# ─────────────────────────────────────────────
hf_api = HfApi(token=args.hf_token)

if push_to_hub:
    hf_api.create_repo(
        args.hub_model_id,
        repo_type="model",
        exist_ok=True,
        private=False,
    )
    logger.info(f"Hub repo ready: https://huggingface.co/{args.hub_model_id}")

# ─────────────────────────────────────────────
# Load and clean data
# ─────────────────────────────────────────────
logger.info(f"Loading data from: {args.data_file}")

def load_examples(file_path):
    """
    Read cptdata.txt line by line.
    <text> is the delimiter — strip it and collect
    multi-line examples into single strings.
    """
    examples = []
    current_lines = []

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\n")

            if line.startswith("<text>"):
                # Flush previous example
                if current_lines:
                    joined = "\n".join(current_lines).strip()
                    if joined:
                        examples.append(joined)
                    current_lines = []

                # Strip delimiter and start new example
                content = line[len("<text>"):].strip()
                if content:
                    current_lines.append(content)

            else:
                # Continuation of a multi-line example
                if current_lines:
                    stripped = line.strip()
                    if stripped:
                        current_lines.append(stripped)

        # Flush last example
        if current_lines:
            joined = "\n".join(current_lines).strip()
            if joined:
                examples.append(joined)

    return examples

raw_examples = load_examples(args.data_file)
logger.info(f"Total examples loaded: {len(raw_examples):,}")
wandb.log({"total_examples": len(raw_examples)})

# ─────────────────────────────────────────────
# Tokenizer
# ─────────────────────────────────────────────
#MODEL_ID = "lelapa/InkubaLM-0.4B"
#MODEL_ID = "google/gemma-2-2b"
#MODEL_ID = "google/gemma-3-270m" #Smallest 0.3B model 140 languages
MODEL_ID = "Qwen/Qwen3-0.6B"
logger.info(f"Loading tokenizer: {MODEL_ID}")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    token=args.hf_token,
    trust_remote_code=True,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    logger.info("Set pad_token to eos_token")

# ─────────────────────────────────────────────
# Tokenize
# ─────────────────────────────────────────────
logger.info("Tokenizing examples...")

def tokenize(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=args.context_length,
        padding=False,
    )

hf_dataset = Dataset.from_dict({"text": raw_examples})
tokenized  = hf_dataset.map(
    tokenize,
    batched=True,
    batch_size=1000,
    remove_columns=["text"],
    desc="Tokenizing",
)

logger.info(f"Tokenized dataset size: {len(tokenized):,} examples")

sample_lengths  = [len(tokenized[i]["input_ids"]) for i in range(min(1000, len(tokenized)))]
avg_len         = sum(sample_lengths) / len(sample_lengths)
est_total_tokens = int(avg_len * len(tokenized))
logger.info(f"Estimated total tokens: {est_total_tokens:,}")
wandb.log({"estimated_total_tokens": est_total_tokens, "avg_sequence_length": avg_len})

# ─────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────
logger.info(f"Loading model: {MODEL_ID}")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    token=args.hf_token,
    trust_remote_code=False,
    torch_dtype=torch.bfloat16,   # A100 native bfloat16
    device_map="auto",
)

if args.use_lora:
    logger.info("Applying LoRA config...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=64,
        lora_alpha=128,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable parameters (LoRA): {trainable_params:,}")
else:
    logger.info("Full CPT — all parameters trainable")
    trainable_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Total parameters: {trainable_params:,}")

wandb.log({"trainable_parameters": trainable_params, "use_lora": args.use_lora})

# ─────────────────────────────────────────────
# Checkpoint push callback
# Saves checkpoint to Hub after every save_steps
# so training progress is never lost
# ─────────────────────────────────────────────
class CheckpointPushCallback(TrainerCallback):
    def __init__(self, hub_model_id, hf_token, log_file, push):
        self.hub_model_id = hub_model_id
        self.log_file     = log_file
        self.push         = push
        self.api          = HfApi(token=hf_token)

    def on_save(self, args, state, control, **kwargs):
        if not self.push:
            return

        checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if not checkpoint_dir.exists():
            logger.warning(f"Checkpoint dir not found: {checkpoint_dir}")
            return

        last_loss = state.log_history[-1].get("loss", "N/A") if state.log_history else "N/A"
        commit_msg = (
            f"Checkpoint step {state.global_step} | "
            f"epoch {state.epoch:.2f} | "
            f"loss {last_loss}"
        )

        logger.info(f"Pushing checkpoint {state.global_step} to Hub...")
        try:
            # Push checkpoint folder
            self.api.upload_folder(
                folder_path=str(checkpoint_dir),
                repo_id=self.hub_model_id,
                repo_type="model",
                path_in_repo=f"checkpoints/checkpoint-{state.global_step}",
                commit_message=commit_msg,
            )

            # Push latest log
            self.api.upload_file(
                path_or_fileobj=str(self.log_file),
                path_in_repo=f"training_logs/cpt_log_{timestamp}.txt",
                repo_id=self.hub_model_id,
                repo_type="model",
                commit_message=f"Update training log at step {state.global_step}",
            )

            logger.info(
                f"Checkpoint {state.global_step} pushed → "
                f"https://huggingface.co/{self.hub_model_id}"
            )
            wandb.log({
                "checkpoint_step":   state.global_step,
                "checkpoint_pushed": True,
            })

        except Exception as e:
            logger.error(f"Checkpoint push failed at step {state.global_step}: {e}")
            wandb.log({"checkpoint_push_error": str(e)})

# ─────────────────────────────────────────────
# Data collator
# ─────────────────────────────────────────────
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# ─────────────────────────────────────────────
# Training arguments
# ─────────────────────────────────────────────
steps_per_epoch = math.ceil(len(tokenized) / (args.batch_size * args.grad_accum))
total_steps     = steps_per_epoch * args.epochs
warmup_steps    = min(1000, int(total_steps * 0.10))

# Each 0.4B bfloat16 checkpoint ≈ ~800MB
# /dev/shm = 42GB → keep up to 10 checkpoints safely (~8GB)
LOCAL_CHECKPOINT_LIMIT = 10

logger.info(f"Steps per epoch : {steps_per_epoch:,}")
logger.info(f"Total steps     : {total_steps:,}")
logger.info(f"Warmup steps    : {warmup_steps:,}")
logger.info("Save strategy   : every epoch")

wandb.log({
    "steps_per_epoch": steps_per_epoch,
    "total_steps":     total_steps,
    "warmup_steps":    warmup_steps,
})

output_dir = Path(args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)

training_args = TrainingArguments(
    output_dir=str(output_dir),

    # Epochs
    num_train_epochs=args.epochs,
    warmup_steps=warmup_steps,

    # Batch
    per_device_train_batch_size=args.batch_size,
    gradient_accumulation_steps=args.grad_accum,

    # LR
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    weight_decay=0.01,

    # Precision — bfloat16 on A100
    bf16=True,
    fp16=False,

    # Logging
    logging_dir=str(log_dir),
    logging_steps=50,
    report_to="wandb",

    # Checkpointing — save every save_steps, keep last 10 in /dev/shm
    save_strategy="epoch",
    
    save_total_limit=LOCAL_CHECKPOINT_LIMIT,

    
    

    # No eval split for CPT
    eval_strategy="no",

    # Performance
    dataloader_num_workers=4,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    optim="adamw_torch_fused",
    group_by_length=True,

    # Hub — final push at end of training
    push_to_hub=push_to_hub,
    hub_model_id=args.hub_model_id if push_to_hub else None,
    hub_token=args.hf_token if push_to_hub else None,
    hub_strategy="end",

    seed=42,
)

# ─────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    data_collator=data_collator,
    tokenizer=tokenizer,
    callbacks=[
        CheckpointPushCallback(
            hub_model_id=args.hub_model_id,
            hf_token=args.hf_token,
            log_file=log_file,
            push=push_to_hub,
        )
    ],
)

# ─────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────
logger.info("=" * 60)
logger.info("STARTING CPT TRAINING")
logger.info(f"  Model          : {MODEL_ID}")
logger.info(f"  Data file      : {args.data_file}")
logger.info(f"  Examples       : {len(tokenized):,}")
logger.info(f"  Epochs         : {args.epochs}")
logger.info(f"  Context len    : {args.context_length}")
logger.info(f"  Effective batch: {args.batch_size} x {args.grad_accum} = {args.batch_size * args.grad_accum}")
logger.info(f"  LR             : {args.lr}")
logger.info(f"  LoRA           : {args.use_lora}")
logger.info("  Save strategy  : every epoch → /dev/shm (RAM-backed)")
logger.info(f"  Local ckpt max : {LOCAL_CHECKPOINT_LIMIT} (~{LOCAL_CHECKPOINT_LIMIT * 0.8:.0f}GB in /dev/shm)")
logger.info(f"  Push to Hub    : {push_to_hub}")
logger.info(f"  Hub model ID   : {args.hub_model_id}")
logger.info("=" * 60)

try:
    train_result = trainer.train()

    # Save final model locally in /dev/shm
    logger.info("Saving final model...")
    final_model_path = output_dir / "final_model"
    trainer.save_model(str(final_model_path))
    tokenizer.save_pretrained(str(final_model_path))
    logger.info(f"Final model saved to: {final_model_path}")

    # Log metrics
    metrics = train_result.metrics
    logger.info(f"Training complete. Metrics: {metrics}")
    wandb.log(metrics)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    # Push final model to Hub
    if push_to_hub:
        logger.info(f"Pushing final model to: {args.hub_model_id}")
        try:
            trainer.push_to_hub(
                commit_message=(
                    f"Caracal_LM — Final model | "
                    f"CPT on 2.61B tokens | "
                    f"115 African languages | "
                    f"{args.epochs} epochs | "
                    f"base: lelapa/Inkuba-Mono"
                )
            )
            logger.info(
                f"Final model pushed → "
                f"https://huggingface.co/{args.hub_model_id}"
            )

            # Upload final training log
            hf_api.upload_file(
                path_or_fileobj=str(log_file),
                path_in_repo=f"training_logs/cpt_log_{timestamp}.txt",
                repo_id=args.hub_model_id,
                repo_type="model",
                commit_message="Upload final training log",
            )
            logger.info("Final training log uploaded to Hub.")
            wandb.log({"hub_url": f"https://huggingface.co/{args.hub_model_id}"})

        except Exception as e:
            logger.error(f"Final push to hub failed: {e}")
            raise

except Exception as e:
    logger.error(f"Training failed: {e}")
    wandb.log({"error": str(e)})
    raise

finally:
    wandb.finish()
    logger.info(f"Log saved to: {log_file}")
