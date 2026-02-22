"""
Supervised Fine-Tuning script for BibTeX citation generation.

Fine-tunes an instruction-tuned LLM with LoRA (QLoRA) to convert
a URL + raw webpage content into a well-formatted BibTeX entry.

Default training data: librarian-bots/arxiv-metadata-snapshot on HuggingFace
(~3 M arXiv papers with structured metadata).  The script synthesises
ground-truth BibTeX entries from the metadata and simulates webpage-like
text from the abstract + header fields so the model learns to extract
citation info from unstructured text.
"""

import argparse
import json
import re

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an expert academic librarian. Your task is to generate a valid "
    "BibTeX citation based on the provided URL and webpage content. Extract "
    "the author, title, publication date, and website name from the text. "
    "Return ONLY the BibTeX code block."
)

DEFAULT_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
DEFAULT_HF_DATASET = "librarian-bots/arxiv-metadata-snapshot"
DEFAULT_OUTPUT_DIR = "./bibtex-model-lora"
DEFAULT_MAX_SEQ_LENGTH = 2048

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fine-tune an LLM to generate BibTeX citations."
    )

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
        help="Path to a local JSONL file with url/content/bibtex columns. "
        "When set, --dataset_name is ignored.",
    )
    p.add_argument(
        "--max_train_samples",
        type=int,
        default=50_000,
        help="Max rows to sample from the HF dataset (default: %(default)s)",
    )
    p.add_argument(
        "--eval_split_ratio",
        type=float,
        default=0.05,
        help="Fraction held out for validation (default: %(default)s)",
    )

    # Model
    p.add_argument(
        "--model_name",
        type=str,
        default=DEFAULT_MODEL,
        help="HuggingFace model id (default: %(default)s)",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save LoRA adapters (default: %(default)s)",
    )
    p.add_argument(
        "--max_seq_length",
        type=int,
        default=DEFAULT_MAX_SEQ_LENGTH,
        help="Maximum sequence length (default: %(default)s)",
    )

    # Training hyper-parameters
    p.add_argument("--num_train_epochs", type=int, default=3)
    p.add_argument("--per_device_train_batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--learning_rate", type=float, default=2e-4)

    # LoRA hyper-parameters
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)

    return p.parse_args()


# ---------------------------------------------------------------------------
# arXiv → BibTeX synthesis
# ---------------------------------------------------------------------------

_STOP_WORDS = frozenset(
    "a an the of on in for to and with by from at is are was were".split()
)


def _ensure_parsed(val):
    """Handle fields stored as JSON strings in some dataset versions."""
    if isinstance(val, str):
        try:
            return json.loads(val)
        except (json.JSONDecodeError, TypeError):
            return val
    return val


def _extract_year(versions) -> str | None:
    versions = _ensure_parsed(versions)
    if not versions:
        return None
    created = versions[0].get("created", "") if isinstance(versions[0], dict) else ""
    m = re.search(r"\b(19|20)\d{2}\b", created)
    return m.group() if m else None


def _ascii_key(text: str) -> str:
    """Lower-case, ASCII-only slug for citation keys."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _make_citation_key(authors_parsed, year: str, title: str) -> str:
    last = _ascii_key(authors_parsed[0][0]) if authors_parsed else "unknown"
    words = re.sub(r"[^a-zA-Z\s]", "", title).split()
    keyword = next(
        (_ascii_key(w) for w in words if w.lower() not in _STOP_WORDS),
        _ascii_key(words[0]) if words else "untitled",
    )
    return f"{last}_{year}_{keyword}"


def _format_authors_bibtex(authors_parsed) -> str:
    """'Last, First and Last2, First2' — standard BibTeX author format."""
    parts = []
    for author in authors_parsed:
        last, first = author[0], author[1] if len(author) > 1 else ""
        suffix = author[2] if len(author) > 2 and author[2] else ""
        name = f"{last}, {first}" if first else last
        if suffix:
            name += f", {suffix}"
        parts.append(name)
    return " and ".join(parts)


def _format_authors_display(authors_parsed) -> str:
    """'First Last, First2 Last2' — natural reading order for page text."""
    parts = []
    for author in authors_parsed:
        last, first = author[0], author[1] if len(author) > 1 else ""
        parts.append(f"{first} {last}".strip())
    return ", ".join(parts)


def preprocess_arxiv(row: dict) -> dict:
    """Transform an arXiv metadata row into {url, content, bibtex}.

    Returns bibtex=None for rows that cannot be cleanly converted so they
    can be filtered out afterwards.
    """
    authors_parsed = _ensure_parsed(row.get("authors_parsed"))
    versions = row.get("versions")
    title = (row.get("title") or "").strip().replace("\n", " ")
    abstract = (row.get("abstract") or "").strip()
    arxiv_id = row.get("id", "")

    if not authors_parsed or not title or not abstract:
        return {"url": None, "content": None, "bibtex": None}

    year = _extract_year(versions)
    if not year:
        return {"url": None, "content": None, "bibtex": None}

    url = f"https://arxiv.org/abs/{arxiv_id}"
    journal_ref = (row.get("journal-ref") or "").strip()
    doi = (row.get("doi") or "").strip()

    # -- Simulated webpage content (what a scraper would see) --
    content_parts = [title, "", f"Authors: {_format_authors_display(authors_parsed)}"]
    if journal_ref:
        content_parts.append(f"Journal: {journal_ref}")
    if doi:
        content_parts.append(f"DOI: {doi}")
    content_parts += ["", abstract]
    content = "\n".join(content_parts)

    # -- Ground-truth BibTeX --
    entry_type = "article" if journal_ref else "misc"
    key = _make_citation_key(authors_parsed, year, title)
    authors_bib = _format_authors_bibtex(authors_parsed)

    fields = [
        f"  author = {{{authors_bib}}}",
        f"  title = {{{title}}}",
        f"  year = {{{year}}}",
        f"  url = {{{url}}}",
    ]
    if doi:
        fields.append(f"  doi = {{{doi}}}")
    if journal_ref:
        fields.append(f"  journal = {{{journal_ref}}}")
    else:
        fields.append(f"  journal = {{arXiv preprint arXiv:{arxiv_id}}}")

    bibtex = f"@{entry_type}{{{key},\n" + ",\n".join(fields) + "\n}"

    return {"url": url, "content": content, "bibtex": bibtex}


# ---------------------------------------------------------------------------
# Chat formatting
# ---------------------------------------------------------------------------


def format_chat(example: dict, tokenizer) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"URL: {example['url']}\n\nContent: {example['content']}",
        },
        {"role": "assistant", "content": example["bibtex"]},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return {"text": text}


# ---------------------------------------------------------------------------
# Model / tokenizer helpers
# ---------------------------------------------------------------------------


def load_quantized_model(model_name: str):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(model)
    return model


def load_and_configure_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    return tokenizer


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()

    # ---- Tokenizer --------------------------------------------------------
    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = load_and_configure_tokenizer(args.model_name)

    # ---- Dataset ----------------------------------------------------------
    if args.dataset_path:
        print(f"Loading local dataset: {args.dataset_path}")
        dataset = load_dataset("json", data_files=args.dataset_path, split="train")
    else:
        print(f"Loading HF dataset: {args.dataset_name}")
        dataset = load_dataset(args.dataset_name, split="train")

        n = min(args.max_train_samples, len(dataset))
        print(f"Sampling {n} rows and synthesising BibTeX …")
        dataset = dataset.shuffle(seed=42).select(range(n))
        dataset = dataset.map(
            preprocess_arxiv,
            remove_columns=dataset.column_names,
            num_proc=4,
            desc="Building BibTeX",
        )
        before = len(dataset)
        dataset = dataset.filter(lambda x: x["bibtex"] is not None)
        print(f"Kept {len(dataset)} / {before} rows after filtering incomplete entries")

    # Format as chat and split
    dataset = dataset.map(
        lambda ex: format_chat(ex, tokenizer),
        remove_columns=dataset.column_names,
        desc="Formatting chat",
    )

    split = dataset.train_test_split(test_size=args.eval_split_ratio, seed=42)
    train_ds, eval_ds = split["train"], split["test"]
    print(f"Train: {len(train_ds)}  |  Validation: {len(eval_ds)}")

    # ---- Model ------------------------------------------------------------
    print(f"Loading model (4-bit QLoRA): {args.model_name}")
    model = load_quantized_model(args.model_name)

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ---- Training ---------------------------------------------------------
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        fp16=(
            not torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False
        ),
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        eval_strategy="epoch",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=training_args,
        max_seq_length=args.max_seq_length,
    )

    print("Starting training …")
    trainer.train()

    print(f"Saving LoRA adapters → {args.output_dir}")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("Done.")


if __name__ == "__main__":
    main()
