"""Merge a LoRA adapter into the base model and save FP16 weights.

Inference latency is lower with merged weights (no adapter add). Tradeoff:
no longer 4-bit; FP16 8B is ~16GB on disk and in VRAM. Keep the adapter
checkpoint around for portability.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("merge")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/alpaca.yaml")
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    base_model = cfg["model"]["name"]

    log.info("loading base model %s in fp16 (no quantization for merge)", base_model)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, use_fast=True)

    log.info("attaching adapter from %s", args.adapter)
    peft_model = PeftModel.from_pretrained(base, args.adapter)

    log.info("merging adapter into base weights")
    merged = peft_model.merge_and_unload()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out), safe_serialization=True)
    tokenizer.save_pretrained(str(out))
    log.info("saved merged FP16 model to %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
