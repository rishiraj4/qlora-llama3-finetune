"""Dataset loading and Llama-3 chat formatting.

Alpaca-cleaned has fields: instruction, input, output. We format them into
Llama-3's chat template so SFTTrainer can train on assistant-only tokens.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase


SYSTEM_PROMPT = (
    "You are a helpful, precise assistant. Follow the user's instruction "
    "exactly and avoid unnecessary preamble."
)


@dataclass
class DataConfig:
    dataset: str = "yahma/alpaca-cleaned"
    split: str = "train"
    eval_size: int = 500
    max_seq_length: int = 1024
    seed: int = 42


def _build_messages(row: dict) -> list[dict]:
    user = row["instruction"].strip()
    if row.get("input"):
        user = f"{user}\n\n{row['input'].strip()}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
        {"role": "assistant", "content": row["output"].strip()},
    ]


def _format_row(row: dict, tokenizer: PreTrainedTokenizerBase) -> dict:
    messages = _build_messages(row)
    text = tokenizer.apply_chat_template(messages, tokenize=False)
    return {"text": text}


def load_splits(cfg: DataConfig, tokenizer: PreTrainedTokenizerBase) -> tuple[Dataset, Dataset]:
    raw = load_dataset(cfg.dataset, split=cfg.split)
    raw = raw.shuffle(seed=cfg.seed)

    eval_n = min(cfg.eval_size, len(raw) // 10)
    train_raw = raw.select(range(eval_n, len(raw)))
    eval_raw = raw.select(range(eval_n))

    cols_to_drop = [c for c in train_raw.column_names if c != "text"]
    train_ds = train_raw.map(
        lambda r: _format_row(r, tokenizer),
        remove_columns=train_raw.column_names,
        desc="format train",
    )
    eval_ds = eval_raw.map(
        lambda r: _format_row(r, tokenizer),
        remove_columns=eval_raw.column_names,
        desc="format eval",
    )
    return train_ds, eval_ds


def held_out_prompts(cfg: DataConfig, n: int = 50) -> list[dict[str, Any]]:
    """Return [{prompt, reference}] for before/after eval."""
    raw = load_dataset(cfg.dataset, split=cfg.split).shuffle(seed=cfg.seed)
    out: list[dict[str, Any]] = []
    for row in raw.select(range(min(n, cfg.eval_size))):
        user = row["instruction"].strip()
        if row.get("input"):
            user = f"{user}\n\n{row['input'].strip()}"
        out.append({"prompt": user, "reference": row["output"].strip()})
    return out
