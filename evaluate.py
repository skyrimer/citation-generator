"""
Evaluation script for the BibTeX citation generator.

Loads a trained LoRA adapter (or any causal LM), generates BibTeX for a
held-out test set, then computes structured metrics:

  1. **Syntax**   - parse rate (% of outputs that are valid BibTeX)
  2. **Fields**   - per-field presence, exact-match, and fuzzy-match scores
  3. **Aggregate** - macro-averaged field accuracy and an overall score

Datasets:
By default the same HuggingFace arXiv snapshot used for training is loaded
and a disjoint slice (controlled by --eval_offset / --max_eval_samples) is
used as the test set. You can also point to a local JSONL file with
`url`, `content`, `bibtex` columns via `--dataset_path`.
"""

import argparse
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import torch
from datasets import load_dataset
from peft import AutoPeftModelForCausalLM
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Re-use preprocessing from the training script
from train import (
    DEFAULT_HF_DATASET,
    SYSTEM_PROMPT,
    preprocess_arxiv,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COMPARED_FIELDS = ("author", "title", "year", "url", "doi", "journal")
DEFAULT_MODEL_DIR = "./bibtex-model-lora"

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a BibTeX citation model.")

    # Data
    p.add_argument(
        "--dataset_name",
        type=str,
        default=DEFAULT_HF_DATASET,
        help="HuggingFace dataset id (default: %(default)s)",
    )
    p.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Local JSONL with url/content/bibtex columns (overrides --dataset_name)",
    )
    p.add_argument(
        "--eval_offset",
        type=int,
        default=50_000,
        help="Start index in the HF dataset — should be beyond training data "
        "(default: %(default)s)",
    )
    p.add_argument(
        "--max_eval_samples",
        type=int,
        default=200,
        help="Number of test examples (default: %(default)s)",
    )

    # Model
    p.add_argument(
        "--model_dir",
        type=str,
        default=DEFAULT_MODEL_DIR,
        help="Path to saved LoRA adapters or a full model (default: %(default)s)",
    )
    p.add_argument(
        "--base_model",
        type=str,
        default=None,
        help="Evaluate a base model without LoRA (ignores --model_dir)",
    )
    p.add_argument("--max_new_tokens", type=int, default=512)

    # Output
    p.add_argument(
        "--output",
        type=str,
        default="eval_results.json",
        help="Where to write the results JSON (default: %(default)s)",
    )

    return p.parse_args()


# ---------------------------------------------------------------------------
# BibTeX parsing
# ---------------------------------------------------------------------------


def parse_bibtex_entry(text: str) -> dict | None:
    """Best-effort parser: returns a dict of field→value, or None."""
    # Try bibtexparser first (works with both v1 and v2)
    try:
        import bibtexparser

        if hasattr(bibtexparser, "parse"):
            lib = bibtexparser.parse(text)
            if lib.entries:
                entry = lib.entries[0]
                fields = {f.key.lower(): f.value for f in entry.fields}
                fields["_type"] = entry.entry_type
                fields["_key"] = entry.key
                return fields
        else:
            lib = bibtexparser.loads(text)
            if lib.entries:
                return {k.lower(): v for k, v in lib.entries[0].items()}
    except Exception:
        pass

    # Fallback: regex
    m = re.match(r"@(\w+)\{([^,]*),\s*(.*)\}", text, re.DOTALL)
    if not m:
        return None
    entry_type, key, body = m.groups()
    result = {"_type": entry_type.lower(), "_key": key.strip()}
    for fm in re.finditer(
        r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", body
    ):
        result[fm.group(1).lower()] = fm.group(2).strip()
    return result if len(result) > 2 else None


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def fuzzy_score(a: str, b: str) -> float:
    return SequenceMatcher(None, _normalise(a), _normalise(b)).ratio()


def compute_field_metrics(
    pred: dict, gold: dict
) -> dict[str, dict[str, float | bool]]:
    """Compare two parsed BibTeX entries field by field."""
    metrics: dict[str, dict[str, float | bool]] = {}
    for field in COMPARED_FIELDS:
        g = gold.get(field)
        p = pred.get(field)
        present = p is not None
        exact = _normalise(p) == _normalise(g) if (p and g) else False
        fuzzy = fuzzy_score(p, g) if (p and g) else 0.0
        metrics[field] = {"present": present, "exact": exact, "fuzzy": fuzzy}
    return metrics


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def generate_bibtex(
    model,
    tokenizer,
    url: str,
    content: str,
    max_new_tokens: int = 512,
) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"URL: {url}\n\nContent: {content}"},
    ]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated_ids = out[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()

    # ---- Load model -------------------------------------------------------
    if args.base_model:
        print(f"Loading base model: {args.base_model}")
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model, device_map="auto", torch_dtype=torch.bfloat16
        )
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    else:
        print(f"Loading LoRA model: {args.model_dir}")
        model = AutoPeftModelForCausalLM.from_pretrained(
            args.model_dir, device_map="auto", torch_dtype=torch.bfloat16
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model.eval()

    # ---- Load test data ---------------------------------------------------
    if args.dataset_path:
        print(f"Loading local test set: {args.dataset_path}")
        test_ds = load_dataset("json", data_files=args.dataset_path, split="train")
    else:
        print(f"Loading HF dataset: {args.dataset_name}")
        ds = load_dataset(args.dataset_name, split="train")
        end = min(args.eval_offset + args.max_eval_samples, len(ds))
        test_ds = ds.select(range(args.eval_offset, end))
        test_ds = test_ds.map(
            preprocess_arxiv,
            remove_columns=test_ds.column_names,
            num_proc=4,
            desc="Building BibTeX (test)",
        )
        test_ds = test_ds.filter(lambda x: x["bibtex"] is not None)

    print(f"Evaluating on {len(test_ds)} examples\n")

    # ---- Run inference & evaluate -----------------------------------------
    total_valid = 0
    field_accum: dict[str, dict[str, list]] = defaultdict(
        lambda: defaultdict(list)
    )
    per_example: list[dict] = []

    for row in tqdm(test_ds, desc="Generating"):
        gold_text = row["bibtex"]
        pred_text = generate_bibtex(
            model, tokenizer, row["url"], row["content"], args.max_new_tokens
        )

        gold_parsed = parse_bibtex_entry(gold_text)
        pred_parsed = parse_bibtex_entry(pred_text)

        valid = pred_parsed is not None
        total_valid += int(valid)

        example_result = {
            "url": row["url"],
            "gold": gold_text,
            "pred": pred_text,
            "valid_bibtex": valid,
            "fields": {},
        }

        if valid and gold_parsed:
            fm = compute_field_metrics(pred_parsed, gold_parsed)
            example_result["fields"] = {
                k: {mk: mv for mk, mv in v.items()}
                for k, v in fm.items()
            }
            for field, scores in fm.items():
                for metric_name, val in scores.items():
                    field_accum[field][metric_name].append(
                        float(val) if isinstance(val, (bool, int)) else val
                    )

        per_example.append(example_result)

    # ---- Aggregate --------------------------------------------------------
    n = len(test_ds)
    parse_rate = total_valid / n if n else 0.0

    agg: dict[str, dict[str, float]] = {}
    for field in COMPARED_FIELDS:
        agg[field] = {}
        for metric_name in ("present", "exact", "fuzzy"):
            vals = field_accum[field][metric_name]
            agg[field][metric_name] = sum(vals) / len(vals) if vals else 0.0

    exact_scores = [agg[f]["exact"] for f in COMPARED_FIELDS if agg[f]["exact"] > 0]
    fuzzy_scores = [agg[f]["fuzzy"] for f in COMPARED_FIELDS if agg[f]["fuzzy"] > 0]
    macro_exact = sum(exact_scores) / len(exact_scores) if exact_scores else 0.0
    macro_fuzzy = sum(fuzzy_scores) / len(fuzzy_scores) if fuzzy_scores else 0.0

    # ---- Report -----------------------------------------------------------
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Samples evaluated : {n}")
    print(f"  Valid BibTeX rate : {parse_rate:.1%}")
    print()
    print(f"  {'Field':<12} {'Present':>8} {'Exact':>8} {'Fuzzy':>8}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*8}")
    for field in COMPARED_FIELDS:
        p = agg[field]["present"]
        e = agg[field]["exact"]
        f = agg[field]["fuzzy"]
        print(f"  {field:<12} {p:>7.1%} {e:>7.1%} {f:>7.1%}")
    print()
    print(f"  Macro-avg exact   : {macro_exact:.1%}")
    print(f"  Macro-avg fuzzy   : {macro_fuzzy:.1%}")
    print("=" * 60)

    # ---- Save -------------------------------------------------------------
    results = {
        "n_samples": n,
        "parse_rate": parse_rate,
        "field_metrics": agg,
        "macro_exact": macro_exact,
        "macro_fuzzy": macro_fuzzy,
        "examples": per_example,
    }
    out_path = Path(args.output)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nFull results saved to {out_path}")


if __name__ == "__main__":
    main()
