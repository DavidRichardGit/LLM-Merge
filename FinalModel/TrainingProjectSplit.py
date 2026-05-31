from datasets import load_from_disk
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model
from transformers import DataCollatorForLanguageModeling
from transformers import BitsAndBytesConfig

MODEL_NAME = "Qwen/Qwen3-1.7B-Base"
TOKENIZED_DIR = "tokenized_project_split"
OUTPUT_DIR = "lora_project_split"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

dataset = load_from_disk(TOKENIZED_DIR)
print("Loaded tokenized dataset:", dataset)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    attn_implementation="flash_attention_2"
)
model.config.use_cache = False

lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# Data collator
class DataCollatorForCausalLMWithLabels:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        labels = [f["labels"] for f in features]

        # Remove labels before padding inputs
        inputs = [{k: v for k, v in f.items() if k != "labels"} for f in features]

        batch = self.tokenizer.pad(
            inputs,
            padding=True,
            return_tensors="pt"
        )

        max_len = batch["input_ids"].shape[1]

        padded_labels = []
        for l in labels:
            padded = l + [-100] * (max_len - len(l))
            padded_labels.append(padded)

        batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)

        return batch

# -------------------------
# Training args
# -------------------------
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    bf16=True,
    fp16=False,
    logging_steps=10,
    save_steps=500,
    num_train_epochs=2,
    #learning_rate=2e-4,
    warmup_steps=100,
    report_to="none",
    eval_strategy="no",
    remove_unused_columns=False,
    save_total_limit=3,
    load_best_model_at_end=False,
    group_by_length = True
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["eval"],
    data_collator=DataCollatorForCausalLMWithLabels(tokenizer)
)

print("Starting training...")
trainer.train(resume_from_checkpoint="qwen_conflict_lora_project_split/checkpoint-39000")

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"✅ Training complete! Model saved to {OUTPUT_DIR}")
