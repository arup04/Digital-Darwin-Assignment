import argparse
import json

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

from common import generate_outputs, normalize_prediction, parse_json

DEFAULT_BASE = "Qwen/Qwen3-1.7B"

def load(model_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    try:
        adapter = PeftConfig.from_pretrained(model_dir)
    except ValueError:
        adapter = None

    base_dir = (adapter.base_model_name_or_path or DEFAULT_BASE) if adapter else model_dir
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=dtype).to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, model_dir).merge_and_unload()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
    except OSError:
        if not adapter:
            raise
        tokenizer = AutoTokenizer.from_pretrained(base_dir)
    return model.eval(), tokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    with open(args.input, encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    model, tokenizer = load(args.model_dir)
    raw = generate_outputs(
        model, tokenizer, [row["input"] for row in rows], bs=args.batch_size
    )
    with open(args.output, "w", encoding="utf-8") as destination:
        for row, response in zip(rows, raw, strict=True):
            output = normalize_prediction(parse_json(response))
            result = {"id": row["id"], "output": output}
            destination.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
