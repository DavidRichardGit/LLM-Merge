import os
import glob
import json
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-1.7B-Base"
DATA_DIR = "prompts_large_context"
TOKENIZED_DIR = "tokenized_large_context"
MAX_LENGTH = 4096

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

#Load JSON dataset
records = []
for file in sorted(glob.glob(os.path.join(DATA_DIR, "*.json"))):
    with open(file, "r", encoding="utf-8") as f:
        records.extend(json.load(f))

dataset = Dataset.from_list(records)
print("Loaded examples:", len(dataset))

#Tokenization with response-only loss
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


print("Tokenizing dataset...")
tokenized_dataset = dataset.map(tokenize, remove_columns=dataset.column_names, batched=False)

split_dataset = tokenized_dataset.train_test_split(test_size=0.05, seed=42)
split_dataset = DatasetDict({
    "train": split_dataset["train"],
    "eval": split_dataset["test"]
})

os.makedirs(TOKENIZED_DIR, exist_ok=True)
split_dataset.save_to_disk(TOKENIZED_DIR)
print(f"Tokenized dataset saved to: {TOKENIZED_DIR}")
