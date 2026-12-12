import json
import math

import torch

FIELDS = ["role_category","work_mode","company","location","min_experience_years","salary_lpa_max"]
ROLE_CATS = ["software_engineering","data_ai","product","design","sales","marketing","operations","finance_hr"]
MODES = ["onsite","hybrid","remote"]

INSTR = """You extract structured data from an Indian job post.
Return ONLY one JSON object with exactly these keys:
role_category: one of software_engineering, data_ai, product, design, sales, marketing, operations, finance_hr
work_mode: one of onsite, hybrid, remote
company: company name
location: city
min_experience_years: number (0 for freshers)
salary_lpa_max: highest salary in LPA, number
Use null for any field that is not stated in the post."""

def build_prompt(text): return f"{INSTR}\n\nJob post:\n{text}\n\nJSON:\n"
def target_text(out):   return json.dumps({k: out.get(k) for k in FIELDS}, ensure_ascii=False)

def parse_json(s):
    i = s.find("{")
    if i < 0: return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(s[i:])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None

def _num(value):
    return type(value) is int or type(value) is float and math.isfinite(value)


def valid_field(key, value):
    if value is None:
        return True
    if key == "role_category":
        return value in ROLE_CATS
    if key == "work_mode":
        return value in MODES
    if key in ("company", "location"):
        return isinstance(value, str)
    return _num(value)

def schema_valid(d):
    return d is not None and set(d) == set(FIELDS) and all(
        valid_field(key, value) for key, value in d.items()
    )

def clean(d): return {k: (d.get(k) if d else None) for k in FIELDS}


def normalize_prediction(parsed):
    return {
        key: value if valid_field(key, value) else None
        for key, value in clean(parsed).items()
    }

def eq(a, b):
    if a is None or b is None: return a is None and b is None
    if _num(a) and _num(b): return abs(a - b) < 1e-6
    return str(a).strip().casefold() == str(b).strip().casefold()

def score(parsed_preds, golds):
    """parsed_preds: list of dict|None (raw parsed model output); golds: list of dict."""
    n = len(golds); tp = fp = fn = 0; exact = valid = schema = 0
    per = {k: 0 for k in FIELDS}
    for p, g in zip(parsed_preds, golds):
        valid += p is not None; schema += schema_valid(p)
        pc, all_ok = clean(p), True
        for k in FIELDS:
            ok = eq(pc[k], g[k]); per[k] += ok; all_ok &= ok
            if pc[k] is not None and ok: tp += 1
            else:
                fp += pc[k] is not None
                fn += g[k] is not None
        exact += all_ok and p is not None
    prec = tp / (tp + fp) if tp + fp else 0; rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    return {"n": n, "valid_json": valid / n, "schema_valid": schema / n, "field_f1": f1,
            "precision": prec, "recall": rec, "exact_match": exact / n,
            "per_field_acc": {k: v / n for k, v in per.items()}}

@torch.no_grad()
def generate_outputs(model, tok, texts, bs=16, max_new_tokens=100):
    tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = [None] * len(texts)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([build_prompt(texts[i]) for i in idx], return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, d in zip(idx, dec): res[i] = d
    return res
