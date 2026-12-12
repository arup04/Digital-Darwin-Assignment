---
base_model: Qwen/Qwen3-1.7B
library_name: peft
license: apache-2.0
language: [en, hi]
tags: [lora, job-posts, information-extraction]
---
# qwen3-1.7b-jobpost-lora

LoRA adapter on Qwen/Qwen3-1.7B that turns an Indian job post (English / Hinglish, salaries in LPA) into JSON with
role_category, work_mode, company, location, min_experience_years, salary_lpa_max (null when missing).

- Training data: 1,600 synthetic template-generated posts (validation 200, test 200).
- Setup: LoRA r=16, alpha=32, all 7 projections, fp16, 3 epochs, on a Colab T4.
- Template test set (200 rows): exact match 1.000, field F1 1.000.
- Harder held-out set (200 rows, unseen phrasings): exact match 0.675, field F1 0.934 (base model: 0.025 / 0.661).
- Known weaknesses: work_mode for unusual phrasings (e.g. "remote-first, 2 days in office") and salary formats like "7-12 lakh per annum".

## Usage
```
python predict.py --model-dir Arup4/qwen3-1.7b-jobpost-lora --input test.jsonl --output preds.jsonl
```
