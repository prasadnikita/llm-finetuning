"""
Data preparation for LLM fine-tuning on financial Q&A dataset.
Handles loading, formatting, tokenization, and train/val splitting.
"""

import json
import random
from pathlib import Path
from typing import Optional


# ── Prompt template ────────────────────────────────────────────────────────────
PROMPT_TEMPLATE = """### Financial Question:
{question}

### Expert Answer:
{answer}"""


def load_dataset(path: str = "data/financial_qa.json") -> list[dict]:
    """Load financial Q&A pairs from JSON file."""
    with open(path, "r") as f:
        data = json.load(f)
    print(f"✅ Loaded {len(data)} Q&A pairs")
    return data


def format_for_training(sample: dict) -> str:
    """
    Format a Q&A pair into the instruction-following prompt template.
    This is the format the LLM learns to generate during fine-tuning.
    """
    return PROMPT_TEMPLATE.format(
        question=sample["question"],
        answer=sample["answer"]
    )


def split_dataset(data: list[dict], train_ratio: float = 0.85, seed: int = 42) -> tuple:
    """Split into train and validation sets."""
    random.seed(seed)
    shuffled = data.copy()
    random.shuffle(shuffled)
    split_idx = int(len(shuffled) * train_ratio)
    train = shuffled[:split_idx]
    val   = shuffled[split_idx:]
    print(f"✅ Train: {len(train)} | Val: {len(val)}")
    return train, val


def get_category_stats(data: list[dict]) -> dict:
    """Get distribution of questions by category."""
    stats = {}
    for item in data:
        cat = item.get("category", "unknown")
        stats[cat] = stats.get(cat, 0) + 1
    return dict(sorted(stats.items(), key=lambda x: x[1], reverse=True))


def prepare_hf_dataset(data: list[dict]):
    """
    Prepare dataset in HuggingFace format for QLoRA training.
    In production: returns datasets.Dataset object.
    """
    try:
        from datasets import Dataset
        formatted = [{"text": format_for_training(d)} for d in data]
        return Dataset.from_list(formatted)
    except ImportError:
        # Return list format if datasets not installed
        return [{"text": format_for_training(d)} for d in data]


if __name__ == "__main__":
    data = load_dataset()
    train, val = split_dataset(data)
    stats = get_category_stats(data)
    print("\n📊 Category Distribution:")
    for cat, count in stats.items():
        print(f"   {cat}: {count}")
    print(f"\n📝 Sample formatted prompt:\n{format_for_training(data[0])}")
