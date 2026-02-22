# citation-generator

Fine-tune an open-source LLM to generate BibTeX citations from a URL and raw webpage content using QLoRA (4-bit) supervised fine-tuning.

## Setup

**Prerequisites**: Python 3.11+, [uv](https://docs.astral.sh/uv/), a CUDA-capable GPU with at least 16 GB VRAM (24 GB recommended).

```bash
uv sync
```

If gated models like Llama 3 are used, authenticate first:

```bash
uv run huggingface-cli login
```

## Dataset

By default the training script uses **[librarian-bots/arxiv-metadata-snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot)** — a ~3 M record mirror of the arXiv metadata corpus (title, authors, abstract, DOI, journal-ref, version history).  The script automatically:

1. Downloads and samples `--max_train_samples` rows (default 50 000).
2. Synthesises ground-truth BibTeX from the structured metadata.
3. Simulates raw webpage content from the abstract and header fields.
4. Splits into train / validation sets.

### Using a custom local dataset

You can override the HuggingFace dataset with a local JSONL file.  Each line must have three keys:

```json
{"url": "https://example.com/article", "content": "Full text of the webpage …", "bibtex": "@misc{doe_2026_example,\n  author = {Doe, Jane},\n  title = {Example Article},\n  url = {https://example.com/article},\n  journal = {Example Blog},\n  year = {2026},\n  note = {Accessed: 2026-02-22}\n}"}
```

Pass it with `--dataset_path`:

```bash
uv run python train.py --dataset_path citation_dataset.jsonl
```

### Other candidate datasets

| Dataset | Records | Notes |
|---|---|---|
| [librarian-bots/arxiv-metadata-snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot) | ~3 M | **Used by default.** arXiv papers with parsed authors, DOI, journal-ref. |
| [common-pile/arxiv_abstracts](https://huggingface.co/datasets/common-pile/arxiv_abstracts) | ~2.5 M | Abstracts with arXiv IDs, license, author metadata. |
| [sentence-transformers/s2orc](https://huggingface.co/datasets/sentence-transformers/s2orc) | ~81 M | Semantic Scholar corpus with resolved bibliographic references. |
| [DBLP XML dumps](https://dblp.org/) | ~6 M | Full computer-science bibliography with BibTeX export (CC0). |

## Train

```bash
uv run python train.py
```

Key flags (all optional):

| Flag | Default | Description |
|---|---|---|
| `--dataset_name` | `librarian-bots/arxiv-metadata-snapshot` | HuggingFace dataset id |
| `--dataset_path` | — | Local JSONL override (skips HF dataset) |
| `--max_train_samples` | `50000` | Rows sampled from the HF dataset |
| `--eval_split_ratio` | `0.05` | Fraction held out for validation |
| `--model_name` | `meta-llama/Meta-Llama-3-8B-Instruct` | HuggingFace model id |
| `--output_dir` | `./bibtex-model-lora` | Where to save LoRA adapters |
| `--max_seq_length` | `2048` | Max token length per example |
| `--num_train_epochs` | `3` | Training epochs |
| `--per_device_train_batch_size` | `4` | Batch size per GPU |
| `--gradient_accumulation_steps` | `4` | Gradient accumulation steps |
| `--learning_rate` | `2e-4` | Peak learning rate |
| `--lora_rank` | `16` | LoRA rank |
| `--lora_alpha` | `32` | LoRA alpha |
| `--lora_dropout` | `0.05` | LoRA dropout |

Example with Mistral:

```bash
uv run python train.py --model_name mistralai/Mistral-7B-Instruct-v0.2
```

## Evaluate

The evaluation script generates BibTeX for a held-out test set and measures quality at three levels.

```bash
uv run python evaluate.py
```

### Metrics

| Level | Metric | What it measures |
|---|---|---|
| **Syntax** | Valid BibTeX rate | % of outputs parseable by `bibtexparser` |
| **Field** | Presence | Does the field exist in the output? |
| **Field** | Exact match | Normalised string equality per field |
| **Field** | Fuzzy match | SequenceMatcher ratio per field (handles minor formatting differences) |
| **Aggregate** | Macro-avg exact | Average exact-match across all compared fields |
| **Aggregate** | Macro-avg fuzzy | Average fuzzy-match across all compared fields |

Compared fields: `author`, `title`, `year`, `url`, `doi`, `journal`.

### How it works

1. A disjoint slice of the arXiv dataset (indices `--eval_offset` to `--eval_offset + --max_eval_samples`) is preprocessed identically to training data to produce ground-truth `(url, content, bibtex)` triples.
2. The model generates a BibTeX entry for each `(url, content)` pair using greedy decoding.
3. Both the prediction and the ground truth are parsed into field dictionaries.
4. Per-field presence, exact-match, and fuzzy-match scores are computed and aggregated.

### Flags

| Flag | Default | Description |
|---|---|---|
| `--model_dir` | `./bibtex-model-lora` | Path to LoRA adapter directory |
| `--base_model` | — | Evaluate a vanilla model (no LoRA) for baseline comparison |
| `--eval_offset` | `50000` | Start index in the HF dataset (beyond training data) |
| `--max_eval_samples` | `200` | Number of test examples |
| `--max_new_tokens` | `512` | Max generated tokens per example |
| `--output` | `eval_results.json` | Path for the full results JSON |

Example — compare the fine-tuned model against the base model:

```bash
# Fine-tuned
uv run python evaluate.py --model_dir ./bibtex-model-lora

# Base model baseline
uv run python evaluate.py --base_model meta-llama/Meta-Llama-3-8B-Instruct
```

## Inference

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

model = AutoPeftModelForCausalLM.from_pretrained("./bibtex-model-lora", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained("./bibtex-model-lora")

messages = [
    {"role": "system", "content": "You are an expert academic librarian. ..."},
    {"role": "user", "content": "URL: https://example.com/article\n\nContent: ..."},
]

inputs = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True).to(model.device)
outputs = model.generate(inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True))
```
