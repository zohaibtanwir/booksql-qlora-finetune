# BookSQL × QLoRA — Text-to-SQL Fine-Tuning POC

Fine-tuning Gemma-2-2B to generate SQL over a **real accounting database**, showing why org-level fine-tuning matters: generic models collapse on domain-specific schemas, and a lightweight QLoRA adapter recovers production-grade accuracy.

## Result

| Metric | Base Gemma-2-2B | Fine-tuned (QLoRA) |
|---|---|---|
| Exact-match | 0.0% | 22.0% |
| **Execution accuracy** | **0.0%** | **80.9%** |
| Valid SQL produced | — | 86% (43/50) |

Trained on a 2,000-example slice in ~16 minutes on a single L4 GPU, updating just **0.79%** of parameters.

![Before/after](results/before_after.png)
![Two metrics](results/two_metric.png)

## Why two metrics

Exact-match (22%) is strict — it fails queries that are *correct* but worded differently from the reference. Execution accuracy (80.9%) measures what matters: does the SQL return the right rows? The gap is the lesson.

## Method

- **Model:** google/gemma-2-2b-it, 4-bit (QLoRA)
- **Adapter:** LoRA (r=16, alpha=32) on attention + MLP projections
- **Training:** SFTTrainer (TRL), 1 epoch, effective batch 16
- **Eval:** held-out validation split, zero train/eval question leakage verified

## Reproduce

BookSQL is **not included** here (license). To reproduce:
1. Request access to [BookSQL on Hugging Face](https://huggingface.co/datasets/Exploration-Lab/BookSQL)
2. Run `notebooks/booksql_qlora.ipynb` on a Colab GPU runtime

## Dataset & License

Uses **BookSQL** (Kumar et al., NAACL 2024, arXiv:2406.07860), licensed **CC-BY-NC-SA**. Not redistributed here; obtain it from the authors. This repo (code + results) is a non-commercial research/educational demonstration.
