import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_from_disk, Dataset, DatasetDict
import re
from collections import defaultdict
from itertools import combinations

import os
import json
import csv
import logging
from datetime import datetime

NUM_SAMPLES = 42689
MAX_NEW_TOKENS = 256

BASE_MODEL = "Qwen/Qwen3-1.7B-Base"
DATASET_PATH = "baseline_dataset_project_split"

# -----------------------------------------------------
# LOAD DATASET (TOKENIZED DATA -> DATASET)
# -----------------------------------------------------
#records = []

#for file in sorted(os.listdir("prompts_tokenized_baseline")):
#    if file.endswith(".json"):
#        with open(os.path.join("prompts_tokenized_baseline", file)) as f:
#            records.extend(json.load(f))

#ds = Dataset.from_list(records)
#ds.save_to_disk("baseline_dataset_project_split")

RESPONSE_MARKER = "### OUTPUT"

CLASSES = ["ours", "base", "theirs", "mixed", "other"]

CHECKPOINT_INTERVAL = 500

LOG_DIR = "evaluation_logs_baseline_1.7B"
os.makedirs(LOG_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

LOG_FILE = f"{LOG_DIR}/eval_{timestamp}.log"
CKPT_FILE = f"{LOG_DIR}/checkpoint.json"
CSV_FILE = f"{LOG_DIR}/predictions_{timestamp}.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ],
)

logger = logging.getLogger(__name__)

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

model.eval()

logger.info("Loading dataset...")
test_set = load_from_disk(DATASET_PATH)
logger.info(f"Dataset loaded: {len(test_set)} samples")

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

# MARKER UTILS

def find_marker_position(input_ids, marker_text=RESPONSE_MARKER):
    marker_ids = tokenizer(marker_text, add_special_tokens=False)["input_ids"]
    L = len(marker_ids)

    for i in range(len(input_ids) - L):
        if input_ids[i:i+L].tolist() == marker_ids:
            return i + L

    return -1


def advance_past_whitespace(input_ids, pos):
    while pos < len(input_ids):
        txt = tokenizer.decode([input_ids[pos]], skip_special_tokens=True)
        if txt.strip() == "":
            pos += 1
        else:
            break
    return pos

# CONFLICT PARSING

def extract_conflict_chunk(prompt_text):
    m = re.search(r"<CONFLICT_CHUNK>(.*?)</CONFLICT_CHUNK>", prompt_text, re.DOTALL)
    return m.group(1) if m else ""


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

# CLASSIFICATION

def classify_output(output_text, versions):

    norm_output = normalize_text(output_text)
    norm_versions = {k: normalize_text(v or "") for k,v in versions.items()}

    # direct match
    for key, val in norm_versions.items():
        if norm_output == val:
            return key

    # empty ours
    if norm_versions.get("ours") == "" and norm_output == "":
        return "ours"

    # mixed detection
    version_keys = [k for k,v in norm_versions.items() if v]

    for r in range(2, len(version_keys)+1):
        for combo in combinations(version_keys, r):

            combined = "\n".join(norm_versions[k] for k in combo)

            if norm_output == combined:
                return "mixed"

    return "other"

samples_processed = 0
exact_match_count = 0
sum_token_accuracy = 0.0
class_correct_count = 0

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

    confusion = defaultdict(lambda: defaultdict(int))

    for k,v in ckpt["confusion"].items():
        confusion[k] = defaultdict(int, v)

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

for idx in range(start_idx, len(test_set)):

    if samples_processed >= NUM_SAMPLES:
        break

    try:

        example = test_set[idx]

        input_ids = torch.tensor(example["input_ids"], dtype=torch.long)
        labels = example["labels"]

        start_pos = find_marker_position(input_ids)

        if start_pos == -1:
            continue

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

        # token accuracy
        min_len = min(len(true_ids), len(pred_ids))
        correct = sum(int(true_ids[i] == pred_ids[i]) for i in range(min_len))
        token_accuracy = correct / len(true_ids)

        sum_token_accuracy += token_accuracy

        true_text = tokenizer.decode(true_ids, skip_special_tokens=True)
        pred_text = tokenizer.decode(pred_ids, skip_special_tokens=True)

        norm_true = normalize_text(true_text)
        norm_pred = normalize_text(pred_text)

        is_exact_match = norm_true == norm_pred

        if is_exact_match:
            exact_match_count += 1

        prompt_text = tokenizer.decode(prompt_ids[0], skip_special_tokens=True)

        chunk = extract_conflict_chunk(prompt_text)
        versions = extract_versions_from_chunk(chunk)

        true_class = classify_output(true_text, versions)
        pred_class = classify_output(pred_text, versions)

        if true_class == pred_class:
            class_correct_count += 1

        confusion[true_class][pred_class] += 1

        # CSV log
        with open(CSV_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                samples_processed + 1,
                token_accuracy,
                is_exact_match,
                true_class,
                pred_class
            ])

        logger.info("="*80)
        logger.info(f"Sample #{samples_processed+1}")
        logger.info(f"Token accuracy : {token_accuracy:.4f}")
        logger.info(f"Exact match    : {'YES' if is_exact_match else 'NO'}")
        logger.info(f"True class     : {true_class}")
        logger.info(f"Pred class     : {pred_class}")

        samples_processed += 1

        # checkpoint
        if samples_processed % CHECKPOINT_INTERVAL == 0:

            logger.info(f"Saving checkpoint at sample {samples_processed}")

            save_checkpoint({
                "samples_processed": samples_processed,
                "exact_match_count": exact_match_count,
                "sum_token_accuracy": sum_token_accuracy,
                "class_correct_count": class_correct_count,
                "confusion": {k: dict(v) for k,v in confusion.items()}
            })

    except Exception as e:

        logger.error(f"Error at sample {idx}: {e}")
        continue

mean_token_accuracy = sum_token_accuracy / samples_processed
exact_match_rate = exact_match_count / samples_processed
class_accuracy = class_correct_count / samples_processed

logger.info("\n" + "="*100)
logger.info("FINAL METRICS")
logger.info("="*100)

logger.info(f"Samples evaluated   : {samples_processed}")
logger.info(f"Exact match rate    : {exact_match_rate:.4f}")
logger.info(f"Class accuracy      : {class_accuracy:.4f}")
logger.info(f"Mean token accuracy : {mean_token_accuracy:.4f}")

logger.info("\nCONFUSION MATRIX\n")

header = "        " + " ".join(f"{c:>8}" for c in CLASSES)
logger.info(header)

for true_c in CLASSES:
    row = f"{true_c:>8} "
    for pred_c in CLASSES:
        row += f"{confusion[true_c][pred_c]:>8}"
    logger.info(row)

logger.info("Done.")