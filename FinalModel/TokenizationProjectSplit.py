import os
import glob
import json
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-1.7B-Base"
DATA_DIR = "prompts_project_split"
TOKENIZED_DIR = "tokenized_project_split"
MAX_LENGTH = 4096

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# Helper: load split by prefix
def load_split(prefix):
    records = []

    files = sorted(glob.glob(os.path.join(DATA_DIR, f"{prefix}_part_*.json")))
    print(f"📂 Loading {len(files)} {prefix} files")

    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            records.extend(json.load(f))

    print(f"✅ Loaded {len(records)} {prefix} examples\n")
    return Dataset.from_list(records)

train_dataset = load_split("train")
test_dataset = load_split("test")

#Tokenization (response-only loss)
def tokenize(example):
    prompt_text = example["prompt"] + "\n"
    response_text = example["response"]

    full = tokenizer(
        prompt_text + response_text,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False
    )

    prompt_ids = tokenizer(
        prompt_text,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False
    )["input_ids"]

    input_ids = full["input_ids"]
    attention_mask = full["attention_mask"]

    labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

print("🔧 Tokenizing TRAIN...")
tokenized_train = train_dataset.map(
    tokenize,
    remove_columns=train_dataset.column_names,
    batched=False
)

print("🔧 Tokenizing TEST...")
tokenized_test = test_dataset.map(
    tokenize,
    remove_columns=test_dataset.column_names,
    batched=False
)

dataset_dict = DatasetDict({
    "train": tokenized_train,
    "eval": tokenized_test
})

os.makedirs(TOKENIZED_DIR, exist_ok=True)
dataset_dict.save_to_disk(TOKENIZED_DIR)

print(f"\n✅ Tokenized dataset saved to: {TOKENIZED_DIR}")