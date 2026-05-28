"""
prepare_dataset.py
──────────────────
1. Downloads AfriInstruct-Data + muri-it-language-split (15 languages)
2. Merges instruction/output pairs into shuffled train & val CSVs on /dev/shm
3. Saves a HuggingFace DatasetDict (train + validation) to ~/african_instruct_dataset

ROOT CAUSE FIX: HuggingFace datasets caches arrow files to ~/.cache/huggingface
by default, which fills /dev/sda1. We redirect ALL cache dirs to /dev/shm BEFORE
importing datasets so nothing ever touches the small disk.

Usage:
    python prepare_dataset.py [--seed 42] [--out ~/african_instruct_dataset]
"""

import os
import sys

# ── CRITICAL: redirect ALL HF/tmp cache to /dev/shm BEFORE importing datasets ─
# This must happen before `from datasets import ...`
SHM_ROOT = "/dev/shm/hf_workspace"
os.makedirs(SHM_ROOT, exist_ok=True)

HF_CACHE    = os.path.join(SHM_ROOT, "hf_cache")
HF_DATASETS = os.path.join(SHM_ROOT, "hf_datasets")
HF_MODULES  = os.path.join(SHM_ROOT, "hf_modules")
TMP_DIR     = os.path.join(SHM_ROOT, "tmp")

for d in [HF_CACHE, HF_DATASETS, HF_MODULES, TMP_DIR]:
    os.makedirs(d, exist_ok=True)

os.environ["HF_HOME"]                   = HF_CACHE
os.environ["HF_DATASETS_CACHE"]         = HF_DATASETS
os.environ["HUGGINGFACE_HUB_CACHE"]     = HF_CACHE
os.environ["TRANSFORMERS_CACHE"]        = HF_CACHE
os.environ["HF_MODULES_CACHE"]          = HF_MODULES
os.environ["TMPDIR"]                    = TMP_DIR
os.environ["TEMP"]                      = TMP_DIR
os.environ["TMP"]                       = TMP_DIR

print(f"[cache] HF_HOME          → {HF_CACHE}")
print(f"[cache] HF_DATASETS_CACHE→ {HF_DATASETS}")
print(f"[cache] TMPDIR           → {TMP_DIR}")

# ── Now safe to import datasets ───────────────────────────────────────────────
import csv
import argparse
import random
import shutil
from pathlib import Path
from datasets import load_dataset, Dataset, DatasetDict

# ── CLI args ───────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--out",
    type=str,
    default=os.path.expanduser("~/african_instruct_dataset"),
    help="Persistent output path for the final DatasetDict (goes to /dev/sda1)",
)
parser.add_argument(
    "--cleanup_cache",
    action="store_true",
    default=True,
    help="Delete /dev/shm HF cache after saving DatasetDict (frees RAM disk)",
)
args = parser.parse_args()

SEED       = args.seed
OUTPUT_DIR = Path(args.out)

# CSV scratch space (also on /dev/shm)
SHM_DATA  = Path("/dev/shm/instruct_data")
TRAIN_CSV = SHM_DATA / "train.csv"
VAL_CSV   = SHM_DATA / "val.csv"
SHM_DATA.mkdir(parents=True, exist_ok=True)

FIELDNAMES = ["instruction", "output"]


# ── Helpers ────────────────────────────────────────────────────────────────────

def shm_free_gb() -> float:
    st = os.statvfs("/dev/shm")
    return st.f_bavail * st.f_frsize / 1e9


def extract_row(r: dict) -> dict | None:
    instruction = (
        r.get("instruction") or r.get("input") or
        r.get("prompt")      or r.get("question") or ""
    )
    output = (
        r.get("output")   or r.get("response") or
        r.get("answer")   or r.get("completion") or ""
    )
    instruction = str(instruction).strip()
    output      = str(output).strip()
    if not instruction and not output:
        return None
    return {"instruction": instruction, "output": output}


def append_to_csv(filepath: Path, rows: list[dict]) -> None:
    write_header = not filepath.exists() or filepath.stat().st_size == 0
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def load_csv_rows(filepath: Path) -> list[dict]:
    # Some instruction/output fields exceed Python's default 128 KB CSV limit.
    # Set it to the largest possible value so no row is ever truncated.
    csv.field_size_limit(sys.maxsize)
    with open(filepath, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def shuffle_csv(filepath: Path, seed: int) -> None:
    rows = load_csv_rows(filepath)
    random.seed(seed)
    random.shuffle(rows)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  ✓ Shuffled {len(rows):,} rows  [{filepath.name}]")


def process_split(ds_split, csv_path: Path, label: str) -> int:
    """Extract rows from a dataset split and append to CSV."""
    rows = [r for ex in ds_split if (r := extract_row(ex)) is not None]
    append_to_csv(csv_path, rows)
    print(f"    [{label}] appended {len(rows):,} rows  (shm free: {shm_free_gb():.1f} GB)")
    return len(rows)


# ── Dataset 1: AfriInstruct-Data ───────────────────────────────────────────────
print("\n" + "="*60)
print("DATASET 1 — llama-lang-adapt/AfriInstruct-Data")
print(f"  /dev/shm free: {shm_free_gb():.1f} GB")
print("="*60)

ds1 = load_dataset("llama-lang-adapt/AfriInstruct-Data")

for split_name, csv_path in [("train", TRAIN_CSV), ("validation", VAL_CSV)]:
    split = ds1.get(split_name)
    if split is None:
        print(f"  [{split_name}] not found — skipping")
        continue
    process_split(split, csv_path, split_name)

# Free arrow cache after extraction — we already have the CSV rows
del ds1

# Wipe the downloaded arrow files to reclaim /dev/shm space immediately
shutil.rmtree(HF_DATASETS, ignore_errors=True)
os.makedirs(HF_DATASETS, exist_ok=True)
print(f"  Cache wiped. /dev/shm free: {shm_free_gb():.1f} GB")


# ── Dataset 2: muri-it-language-split ─────────────────────────────────────────
LANG_LIST = [
    "swa", "amh", "eng", "fra", "ibo",
    "kik", "kin", "lin", "orm", "run",
    "som", "sot", "sun", "xho", "yor",
]

print("\n" + "="*60)
print("DATASET 2 — akoksal/muri-it-language-split")
print("="*60)

for lang in LANG_LIST:
    print(f"\n  Language: {lang}  (shm free: {shm_free_gb():.1f} GB)")
    try:
        ds_lang = load_dataset("akoksal/muri-it-language-split", lang)

        for split_name, csv_path in [("train", TRAIN_CSV), ("validation", VAL_CSV)]:
            split = ds_lang.get(split_name)
            if split is None:
                print(f"    [{split_name}] not found — skipping")
                continue
            process_split(split, csv_path, split_name)

        del ds_lang

        # Wipe arrow cache after each language to keep /dev/shm lean
        shutil.rmtree(HF_DATASETS, ignore_errors=True)
        os.makedirs(HF_DATASETS, exist_ok=True)

    except Exception as e:
        print(f"    ERROR loading [{lang}]: {e}")


# ── Shuffle both CSVs in-place ─────────────────────────────────────────────────
print("\n" + "="*60)
print("SHUFFLING")
print("="*60)
shuffle_csv(TRAIN_CSV, seed=SEED)
shuffle_csv(VAL_CSV,   seed=SEED + 1)


# ── Build HuggingFace DatasetDict and save to ~/  (persistent disk) ────────────
print("\n" + "="*60)
print("BUILDING HuggingFace DatasetDict")
print("="*60)

train_rows = load_csv_rows(TRAIN_CSV)
val_rows   = load_csv_rows(VAL_CSV)

print(f"  Train rows : {len(train_rows):,}")
print(f"  Val rows   : {len(val_rows):,}")

dataset_dict = DatasetDict({
    "train":      Dataset.from_list(train_rows),
    "validation": Dataset.from_list(val_rows),
})
print(dataset_dict)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
dataset_dict.save_to_disk(str(OUTPUT_DIR))

train_mb = TRAIN_CSV.stat().st_size / 1e6
val_mb   = VAL_CSV.stat().st_size / 1e6
print(f"\n✅ DatasetDict saved to  : {OUTPUT_DIR}")
print(f"   Train CSV (shm)       : {TRAIN_CSV}  ({train_mb:.1f} MB)")
print(f"   Val CSV   (shm)       : {VAL_CSV}  ({val_mb:.1f} MB)")

# ── Optional: wipe the full HF workspace from /dev/shm ────────────────────────
if args.cleanup_cache:
    shutil.rmtree(SHM_ROOT, ignore_errors=True)
    print(f"  /dev/shm cache cleaned. Free: {shm_free_gb():.1f} GB")

print("\n── How to reload ─────────────────────────────────────────────")
print("from datasets import load_from_disk")
print(f'ds = load_from_disk("{OUTPUT_DIR}")')
print("train = ds['train']")
print("val   = ds['validation']")
print("──────────────────────────────────────────────────────────────")
