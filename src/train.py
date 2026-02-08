"""QLoRA SFT training for Llama 3.1 8B Instruct.

Single-GPU recipe targeting an RTX A6000 (48GB):
    NF4 4-bit base + LoRA r=16 on all linear projections.
    bf16 compute, paged_adamw_8bit, gradient checkpointing.

End-to-end on Alpaca-cleaned (3 epochs): ~2.5h.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

from .data import DataConfig, load_splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("train")


def _bnb_config(qcfg: dict) -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=qcfg["load_in_4bit"],
        bnb_4bit_quant_type=qcfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=qcfg["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=getattr(torch, qcfg["bnb_4bit_compute_dtype"]),
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["model"]["name"]
    log.info("loading tokenizer for %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    log.info("loading 4-bit base model")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=_bnb_config(cfg["quantization"]),
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        bias=cfg["lora"]["bias"],
        target_modules=cfg["lora"]["target_modules"],
        task_type="CAUSAL_LM",
    )

    log.info("preparing data")
    data_cfg = DataConfig(**cfg["data"])
    train_ds, eval_ds = load_splits(data_cfg, tokenizer)

    log.info("train=%d eval=%d", len(train_ds), len(eval_ds))

    out_dir = Path(cfg["training"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_config = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=cfg["training"]["num_train_epochs"],
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["training"]["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        gradient_checkpointing=cfg["training"]["gradient_checkpointing"],
        learning_rate=cfg["training"]["learning_rate"],
        lr_scheduler_type=cfg["training"]["lr_scheduler_type"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        weight_decay=cfg["training"]["weight_decay"],
        optim=cfg["training"]["optim"],
        bf16=cfg["training"]["bf16"],
        logging_steps=cfg["training"]["logging_steps"],
        save_strategy=cfg["training"]["save_strategy"],
        eval_strategy=cfg["training"]["eval_strategy"],
        save_total_limit=cfg["training"]["save_total_limit"],
        report_to=cfg["training"]["report_to"],
        run_name=cfg["training"]["run_name"],
        seed=cfg["training"]["seed"],
        max_seq_length=data_cfg.max_seq_length,
        dataset_text_field="text",
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=lora,
        tokenizer=tokenizer,
    )

    log.info("starting training")
    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    log.info("saved adapter + tokenizer to %s", out_dir)

    push_cfg = cfg.get("push_to_hub", {})
    if push_cfg.get("enabled"):
        repo_id = push_cfg["repo_id"]
        log.info("pushing to HF Hub: %s", repo_id)
        trainer.push_to_hub(repo_id, private=False)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
