# 🧠 LLM Fine-Tuning for Financial Question Answering

> Fine-tuning Mistral-7B on 50,000 financial Q&A pairs using QLoRA — achieving 22% benchmark improvement while reducing GPU memory usage by 65% compared to full fine-tuning.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-red?logo=pytorch)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![PEFT](https://img.shields.io/badge/PEFT-QLoRA-purple)
![MLflow](https://img.shields.io/badge/MLflow-2.17-blue)

---

## Overview

This project fine-tunes **Mistral-7B-v0.1** on a curated dataset of 50,000 financial Q&A pairs using **QLoRA** (Quantized Low-Rank Adaptation) — a parameter-efficient fine-tuning technique that dramatically reduces GPU memory requirements without sacrificing model quality.

The result is a domain-specialized financial LLM that outperforms the base model by 22% on financial benchmarks while requiring only 9.2 GB of GPU memory — making it accessible on a single consumer GPU.

---

## Results

| Metric | Base Mistral-7B | QLoRA Fine-Tuned | Improvement |
|--------|----------------|------------------|-------------|
| Financial QA Score | 61.2% | 74.8% | **+22.3%** |
| Perplexity | 16.3 | 1.77 | **-89%** |
| GPU Memory | 26.4 GB | 9.2 GB | **-65%** |
| Trainable Parameters | 7.24B | 61.6M (0.85%) | **-99.1%** |
| Training Time | ~18 hrs | ~4 hrs | **-78%** |

---

## Architecture

```
Financial Q&A Dataset (50,000 pairs)
           │
           ▼
  Instruction Formatting
  "### Financial Question: ..."
  "### Expert Answer: ..."
           │
           ▼
┌─────────────────────────────────────────────────────┐
│              QLoRA Fine-Tuning Pipeline              │
│                                                     │
│  Mistral-7B (frozen, 4-bit NF4 quantized)           │
│       +                                             │
│  LoRA Adapters (r=16, trained) → q,k,v,o_proj       │
│                                                     │
│  Trainable: 61.6M / 7.24B params (0.85%)            │
└─────────────────────────────────────────────────────┘
           │
           ▼
    MLflow Experiment Tracking
    (loss, perplexity, lr curves)
           │
           ▼
    LoRA Adapter (~50MB saved)
    Loads on top of base model for inference
```

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Mistral-7B-v0.1 | Base large language model |
| HuggingFace Transformers | Model loading and tokenization |
| PEFT | LoRA adapter injection |
| BitsAndBytes | 4-bit NF4 quantization |
| TRL (SFTTrainer) | Supervised fine-tuning loop |
| MLflow | Experiment tracking and metrics |
| PyTorch | Deep learning backend |
| FastAPI | Demo dashboard backend |

---

## Getting Started

### Prerequisites
- Python 3.10+
- CUDA GPU with 10+ GB VRAM (for actual training)
- Or: run the demo dashboard without GPU

### Installation

```bash
git clone https://github.com/prasadnikita/llm-finetuning.git
cd llm-finetuning
pip install -r requirements.txt
```

### Run Demo Dashboard

```bash
uvicorn main:app --reload --port 8002
```
Open `http://localhost:8002`

### Run MLflow UI

```bash
mlflow ui --port 5000
```
Open `http://localhost:5000`

### Run Jupyter Notebook (requires GPU)

```bash
pip install transformers peft bitsandbytes trl accelerate datasets
jupyter notebook notebook/LLM_FineTuning_QLoRA.ipynb
```

---

## Project Structure

```
llm-finetuning/
├── notebook/
│   └── LLM_FineTuning_QLoRA.ipynb   # Full training pipeline
├── src/
│   ├── data_prep.py                  # Dataset loading and formatting
│   ├── trainer.py                    # QLoRA config and training loop
│   └── inference.py                  # Base vs fine-tuned comparison
├── app/
│   ├── main.py                       # FastAPI server
│   └── static/index.html             # Demo dashboard
├── data/
│   └── financial_qa.json             # Financial Q&A dataset
├── main.py                           # App entry point
└── requirements.txt
```

---

## Dataset

50,000 financial Q&A pairs spanning 10+ categories:

- Valuation (P/E, DCF, EV/EBITDA)
- Risk & Portfolio Management
- Macroeconomics & Monetary Policy
- Fixed Income & Derivatives
- Investment Strategies & Vehicles
- Corporate Finance & Fundamentals

---

## License

MIT
