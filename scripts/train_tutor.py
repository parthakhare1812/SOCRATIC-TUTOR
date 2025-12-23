from unsloth import FastLanguageModel
import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# 1. Load Model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3-8b-bnb-4bit",
    max_seq_length = 2048,
    load_in_4bit = True,
)

# 2. Add LoRA Adapters
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, 
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_alpha = 16,
    bias = "none",
)

# 3. Socratic Prompt Template
# We include a 'thought' section to force the model to plan its question
prompt_style = """System: You are a Socratic Tutor. Your goal is to lead the student to the answer without ever giving it to them directly.

### Student's Question/Statement:
{}

### Tutor's Hidden Pedagogical Thought:
{}

### Tutor's Socratic Question:
{}"""

def formatting_prompts_func(examples):
    student_in = examples["student"]
    thought_in = examples["thought"]
    tutor_out  = examples["question"]
    texts = []
    for s, t, q in zip(student_in, thought_in, tutor_out):
        text = prompt_style.format(s, t, q)
        texts.append(text)
    return { "text" : texts, }

dataset = load_dataset("json", data_files="data/dialogues/socratic_pairs.jsonl", split="train")
dataset = dataset.map(formatting_prompts_func, batched = True)

# 4. Training
trainer = SFTTrainer(
    model = model,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = 2048,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        max_steps = 200,
        learning_rate = 5e-5, # Slower learning for delicate behavioral changes
        fp16 = not torch.cuda.is_is_bf16_supported(),
        output_dir = "models/socratic-tutor-v1",
    ),
)

trainer.train()