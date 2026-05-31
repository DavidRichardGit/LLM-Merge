import re
import os
import json
import csv
import logging
from datetime import datetime
from collections import defaultdict
from itertools import combinations

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from datasets import load_from_disk

NUM_SAMPLES = 42689
MAX_NEW_TOKENS = 256

BASE_MODEL = "Qwen/Qwen3-1.7B-Base"
LORA_DIR = "lora_project_split"
DATASET_PATH = "tokenized_project_split"

CLASSES = ["ours", "base", "theirs", "mixed", "other"]

CHECKPOINT_INTERVAL = 500

LOG_DIR = "evaluation_logs_project_split"
os.makedirs(LOG_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

LOG_FILE = f"{LOG_DIR}/eval_{timestamp}.log"
CKPT_FILE = f"{LOG_DIR}/checkpoint.json"
CSV_FILE = f"{LOG_DIR}/predictions.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ],
)

logger = logging.getLogger(__name__)

#CHECKPOINT HELPERS

def save_checkpoint(state):
    with open(CKPT_FILE, "w") as f:
        json.dump(state, f)


def load_checkpoint():
    if os.path.exists(CKPT_FILE):
        with open(CKPT_FILE) as f:
            return json.load(f)
    return None

logger.info("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

logger.info("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)

logger.info("Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, LORA_DIR)
model.eval()

logger.info("Loading dataset...")
dataset = load_from_disk(DATASET_PATH)
test_set = dataset["eval"]

logger.info(f"Dataset loaded: {len(test_set)} eval samples")

BEGIN_RESPONSE = "<|BEGIN_RESPONSE|>"
END_RESPONSE = "<|END_RESPONSE|>"

def normalize_text(s: str):
    if s is None:
        return ""

    s = s.replace("\r\n", "\n").replace("\r", "\n")
    lines = s.split("\n")

    cleaned = []
    for line in lines:
        stripped = re.sub(r"\s+", " ", line.strip())
        if stripped:
            cleaned.append(stripped)

    return "\n".join(cleaned)


def advance_past_whitespace(input_ids, start_pos):
    while start_pos < len(input_ids):
        token_str = tokenizer.decode([input_ids[start_pos]])
        if token_str.strip() != "":
            break
        start_pos += 1
    return start_pos


def extract_conflict_chunk(prompt_text):
    m = re.search(r"<CONFLICT_CHUNK>(.*?)</CONFLICT_CHUNK>", prompt_text, re.DOTALL)
    return m.group(1) if m else ""


def extract_response_text(text):
    if text is None:
        return ""

    text = text.replace(BEGIN_RESPONSE, "").replace(END_RESPONSE, "")
    return text.strip()


def extract_versions_from_chunk(chunk):
    ours = base = theirs = None

    m_ours = re.search(r"<<<<<<<[^\n]*\n(.*?)(?=\n\|\|\|\|\|\|\|)", chunk, re.DOTALL)
    if m_ours:
        ours = m_ours.group(1).strip()

    m_base = re.search(r"\|\|\|\|\|\|\|[^\n]*\n(.*?)(?=\n=======)", chunk, re.DOTALL)
    if m_base:
        base = m_base.group(1).strip()

    m_theirs = re.search(r"=======[^\n]*\n(.*?)(?=\n>>>>>>>)", chunk, re.DOTALL)
    if m_theirs:
        theirs = m_theirs.group(1).strip()

    return {"ours": ours, "base": base, "theirs": theirs}


def classify_output(output_text, versions):
    norm_output = normalize_text(output_text)
    norm_versions = {k: normalize_text(v or "") for k, v in versions.items()}

    for key, val in norm_versions.items():
        if norm_output == val:
            return key

    if norm_versions.get("ours") == "" and norm_output == "":
        return "ours"

    version_keys = [k for k, v in norm_versions.items() if v]

    for r in range(2, len(version_keys) + 1):
        for combo_keys in combinations(version_keys, r):
            combined_text = "\n".join(norm_versions[k] for k in combo_keys)

            if norm_output == combined_text:
                return "mixed"

    return "other"

samples_processed = 0
exact_match_count = 0
sum_token_accuracy = 0.0
class_correct_count = 0
mixed_exact_match_count = 0

confusion = defaultdict(lambda: defaultdict(int))

start_idx = 0

ckpt = load_checkpoint()

if ckpt:
    logger.info("Checkpoint found. Resuming evaluation.")

    start_idx = ckpt["samples_processed"]
    samples_processed = ckpt["samples_processed"]
    exact_match_count = ckpt["exact_match_count"]
    sum_token_accuracy = ckpt["sum_token_accuracy"]
    class_correct_count = ckpt["class_correct_count"]
    mixed_exact_match_count = ckpt["mixed_exact_match_count"]

    confusion = defaultdict(lambda: defaultdict(int))

    for true_c, row in ckpt["confusion"].items():
        for pred_c, value in row.items():
            confusion[true_c][pred_c] = value

    logger.info(f"Resuming from sample {start_idx}")

else:
    logger.info("Starting fresh evaluation.")

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample",
            "token_accuracy",
            "exact_match",
            "true_class",
            "pred_class"
        ])


logger.info(f"Evaluating up to {NUM_SAMPLES} samples")

for idx, example in enumerate(test_set):

    if idx < start_idx:
        continue

    if samples_processed >= NUM_SAMPLES:
        break

    input_ids = torch.tensor(example["input_ids"], dtype=torch.long)
    labels = example["labels"]

    start_pos = next(i for i, x in enumerate(labels) if x != -100)
    start_pos = advance_past_whitespace(input_ids, start_pos)

    prompt_ids = input_ids[:start_pos].unsqueeze(0).to(model.device)
    attention_mask = torch.ones_like(prompt_ids)
    true_ids = labels[start_pos:]

    if tokenizer.eos_token_id in true_ids:
        true_ids = true_ids[:true_ids.index(tokenizer.eos_token_id)]

    if len(true_ids) == 0:
        continue

    with torch.no_grad():
        generated = model.generate(
            input_ids=prompt_ids,
            attention_mask=attention_mask,
            max_new_tokens=min(MAX_NEW_TOKENS, len(true_ids)),
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    pred_ids = generated[0][prompt_ids.shape[1]:]

    #TOKEN ACCURACY
    min_len = min(len(true_ids), len(pred_ids))
    correct = sum(int(true_ids[i] == pred_ids[i]) for i in range(min_len))

    token_accuracy = correct / len(true_ids)
    sum_token_accuracy += token_accuracy

    #TEXT
    raw_true = tokenizer.decode(true_ids, skip_special_tokens=True)
    raw_pred = tokenizer.decode(pred_ids, skip_special_tokens=True)
    prompt_text = tokenizer.decode(prompt_ids[0], skip_special_tokens=True)

    true_text = extract_response_text(raw_true)
    pred_text = extract_response_text(raw_pred)

    norm_true = normalize_text(true_text)
    norm_pred = normalize_text(pred_text)

    is_exact_match = norm_true == norm_pred

    if is_exact_match:
        exact_match_count += 1

    #CLASSIFICATION
    chunk = extract_conflict_chunk(prompt_text)
    versions = extract_versions_from_chunk(chunk)

    true_class = classify_output(true_text, versions)
    pred_class = classify_output(pred_text, versions)

    if true_class == pred_class:
        class_correct_count += 1

    confusion[true_class][pred_class] += 1

    if is_exact_match and pred_class == "mixed":
        mixed_exact_match_count += 1

    #CSV LOG
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            samples_processed + 1,
            token_accuracy,
            is_exact_match,
            true_class,
            pred_class
        ])

    #LOG
    logger.info("=" * 80)
    logger.info(f"Sample #{samples_processed + 1}")
    logger.info(f"Token accuracy : {token_accuracy:.4f}")
    logger.info(f"Exact match    : {'YES' if is_exact_match else 'NO'}")
    logger.info(f"True class     : {true_class}")
    logger.info(f"Pred class     : {pred_class}")

    samples_processed += 1

    #CHECKPOINT
    if samples_processed % CHECKPOINT_INTERVAL == 0:

        logger.info(f"Saving checkpoint at sample {samples_processed}")

        save_checkpoint({
            "samples_processed": samples_processed,
            "exact_match_count": exact_match_count,
            "sum_token_accuracy": sum_token_accuracy,
            "class_correct_count": class_correct_count,
            "mixed_exact_match_count": mixed_exact_match_count,
            "confusion": {k: dict(v) for k, v in confusion.items()}
        })

mean_token_accuracy = sum_token_accuracy / samples_processed
exact_match_rate = exact_match_count / samples_processed
class_accuracy = class_correct_count / samples_processed
mixed_exact_match_rate = mixed_exact_match_count / samples_processed

logger.info("\n" + "=" * 100)
logger.info("FINAL METRICS")
logger.info("=" * 100)

logger.info(f"Samples evaluated   : {samples_processed}")
logger.info(f"Exact match rate    : {exact_match_rate:.4f}")
logger.info(f"Class accuracy      : {class_accuracy:.4f}")
logger.info(f"Mean token accuracy : {mean_token_accuracy:.4f}")
logger.info(f"Exact matches predicted as mixed: {mixed_exact_match_count}")
logger.info(f"Mixed exact match rate: {mixed_exact_match_rate:.4f}")

logger.info("\nCONFUSION MATRIX (rows=true, cols=pred)\n")

header = "        " + " ".join(f"{c:>8}" for c in CLASSES)
logger.info(header)

for true_c in CLASSES:
    row = f"{true_c:>8} "
    for pred_c in CLASSES:
        row += f"{confusion[true_c][pred_c]:>8}"
    logger.info(row)

logger.info("Done.")