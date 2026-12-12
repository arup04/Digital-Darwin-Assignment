import argparse
import json
from pathlib import Path

from common import generate_outputs, parse_json, score
from predict import load

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    with args.data.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    model, tokenizer = load(args.model_dir)
    raw = generate_outputs(
        model, tokenizer, [row["input"] for row in rows], bs=args.batch_size
    )
    metrics = score([parse_json(response) for response in raw], [row["output"] for row in rows])
    args.out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    raw_path = args.out.with_name(args.out.name + ".raw.json")
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
