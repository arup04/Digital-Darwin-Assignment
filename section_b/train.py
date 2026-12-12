import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)

from common import build_prompt, target_text


BASE_MODEL = "Qwen/Qwen3-1.7B"
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
]


def make_example(row, tokenizer):
    prompt = tokenizer.encode(build_prompt(row["input"]), add_special_tokens=False)
    target = tokenizer.encode(target_text(row["output"]), add_special_tokens=False)
    target.append(tokenizer.eos_token_id)
    return {"input_ids": prompt + target, "labels": [-100] * len(prompt) + target}


def load_examples(path, tokenizer):
    with path.open(encoding="utf-8") as source:
        examples = [make_example(json.loads(line), tokenizer) for line in source if line.strip()]
    return Dataset.from_list(examples)


def save_curve(history, destination):
    figure = Figure()
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    for field, label in (("loss", "Training"), ("eval_loss", "Validation")):
        points = [(entry["step"], float(entry[field])) for entry in history if field in entry]
        if points:
            steps, losses = zip(*points)
            axes.plot(steps, losses, label=label)
    axes.set(xlabel="Optimizer step", ylabel="Loss")
    axes.legend()
    figure.savefig(destination, dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-1.7B for job-post extraction.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA GPU. Select a T4 runtime in Colab or Kaggle.")
    if args.output_dir.exists():
        parser.error("Choose a new output directory for this run.")

    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_data = load_examples(args.data_dir / "train.jsonl", tokenizer)
    validation_data = load_examples(args.data_dir / "val.jsonl", tokenizer)

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=TARGET_MODULES,
        ),
    )
    arguments = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=3,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        fp16=True,
        activation_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="epoch",
        prediction_loss_only=True,
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_data,
        eval_dataset=validation_data,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    )
    trainer.train()
    trainer.save_model(str(args.output_dir / "adapter"))
    tokenizer.save_pretrained(args.output_dir / "adapter")
    save_curve(trainer.state.log_history, args.output_dir / "loss_curve.png")


if __name__ == "__main__":
    main()
