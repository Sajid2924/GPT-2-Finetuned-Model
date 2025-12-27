# GPT-2 Medium (355M) — From Scratch, Weight Conversion & Instruction Fine-Tuning
This repository presents a **from-scratch reimplementation of GPT-2 Medium (355M)** in pure **PyTorch**, covering the entire model lifecycle:
- Transformer architecture implemented manually (no Hugging Face model code)
- Conversion of official **OpenAI GPT-2 TensorFlow checkpoints → PyTorch**
- Instruction fine-tuning using the **Alpaca dataset**
- Model evaluation using an **LLM-as-a-Judge (Ollama / LLaMA-3)**
- Direct comparison between **base and instruction-tuned** behavior.

The goal of this project is **deep understanding of LLM internals**, not API-level usage.

This project demonstrates the ability to build, fine-tune, and evaluate large language models end-to-end without relying on high-level abstractions or pretrained frameworks.

## What This Project Demonstrates
- How GPT-2 actually works internally (attention, masking, residuals, LayerNorm)
- How pretrained LLM weights are structured and mapped across frameworks
- How instruction fine-tuning changes model behavior
- How to evaluate generative models beyond loss metrics

This is an **engineering-level LLM project**, not a wrapper or library demo.


### Intended Audience

- Machine Learning Engineers

- LLM / NLP Researchers

- Students learning transformer and LLM internals

- Engineers interested in model training and fine-tuning pipelines

## Repository Structure
```text
├── demo_run_architecture.py — GPT architecture, attention, training, generation

├── gpt_download3.py — Download OpenAI GPT-2 TensorFlow checkpoints

├── weight_loading.py — Manual TF → PyTorch weight conversion

├── finetune.py — Instruction fine-tuning pipeline

├── evaluate.py — LLM-as-Judge evaluation (Ollama)

├── compare_response.py — Qualitative comparison (Base vs SFT)

├── .gitignore — Ignores large artifacts

│

├── gpt2_medium_pytorch.pth — Base GPT-2 weights (git-ignored)

├── gpt2-medium-sft.pth — Fine-tuned weights (git-ignored)

├── eval_base.json — Base model generations (git-ignored)

├── eval_sft.json — SFT model generations (git-ignored)

└── gpt2/ — OpenAI TF checkpoints (git-ignored)
```


## Key Design Choices
- Manual weight mapping — QKV, projections, MLPs, LayerNorm
- Causal LM training objective — same as original GPT-2
- Instruction formatting — Instruction / Input / Response style
- Evaluation via another LLM — not just loss numbers
- No Hugging Face models — architecture implemented explicitly

## Environment Setup

Python ≥ 3.9

**Install dependencies:**
```bash
pip install torch

pip install numpy tqdm requests

pip install tiktoken datasets

pip install tensorflow

pip install ollama
```


TensorFlow is required **only** for loading OpenAI checkpoints.


## Hardware Requirements

- CPU-only (≥ 8 GB RAM) is sufficient for architecture inspection, weight conversion, and small tests.

- Instruction fine-tuning of GPT-2 Medium (355M) is not practical on CPU.

- Recommended: NVIDIA GPU with ≥ 12 GB VRAM and ≥ 16 GB system RAM.

- Fine-tuning uses a small batch size (4) to fit on consumer GPUs.


## Workflow Overview

**1.**  Build GPT-2 Medium architecture from scratch

**2.**  Download OpenAI TensorFlow checkpoints

**3.**  Convert TF weights → PyTorch

**4.**  Instruction fine-tune on Alpaca

**5.**  Evaluate base vs fine-tuned behavior


## Weight Conversion (TF → PyTorch)

File: weight_loading.py

This script:

- Loads OpenAI GPT-2 TensorFlow checkpoints

- Maps every parameter manually:

     QKV projections

     Attention outputs

     Feed-forward layers

     LayerNorm scale & shift

- Saves PyTorch weights

**Output:**
gpt2_medium_pytorch.pth

**Run:**
```bash
python weight_loading.py
```

## Instruction Fine-Tuning

File: finetune.py

Dataset: tatsu-lab/alpaca

Training details:

- Optimizer: AdamW

- Learning rate: 5e-5

- Epochs: 3

- Batch size: 4

- Context length: 1024

**Run:**
```bash
python finetune.py
```

**Output:**
gpt2-medium-sft.pth


## Evaluation (LLM-as-a-Judge)

File: evaluate.py

Process:

- Generate responses from base and fine-tuned models

- Use Ollama (LLaMA-3) to score responses (0–100)

- Store generations for qualitative inspection

**Requirement:**
```bash
ollama run llama3
```

**Run:**
```bash
python evaluate.py
```

## Sample Output (Representative Example)

**Instruction:**
Translate the given sentence to French.

**Input:**
I enjoy learning machine learning.

**Reference Output (Expected):**
J’aime apprendre l’apprentissage automatique.

**Base GPT-2 Medium (Observed Behavior):**
Often produces partial or incorrect translations.
Illustrative example:
“I enjoy learning machine learning en français…”

**Instruction-Tuned GPT-2 Medium (Observed Behavior):**
Typically generates translations closer to the expected output.
Illustrative example:
“J’aime apprendre le machine learning.”


## Results Summary

Instruction fine-tuning leads to:

- Better instruction adherence

- More structured and relevant responses

- Higher LLM-judge scores compared to base GPT-2

Qualitative differences can be inspected using compare_response.py.


## Reproducibility

All artifacts can be regenerated by running:
```bash
python weight_loading.py
python finetune.py
python evaluate.py
```

No pretrained PyTorch weights are required initially.
