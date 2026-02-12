"""End-to-end QLoRA run sized for a single 16GB GPU (e.g. RTX A4000).

Trains Qwen2.5-1.5B-Instruct in 4-bit NF4 + LoRA on a subset of
Alpaca-cleaned, then generates 5 before/after samples and dumps
outputs/local_run.md and outputs/local_results.json.

Used to validate the full QLoRA path on hardware smaller than the
A6000 the production configs/alpaca.yaml targets.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import yaml  # noqa: E402
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer  # noqa: E402

from src.data import DataConfig, held_out_prompts, load_splits  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("local")


def bnb_cfg(qcfg: dict) -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=qcfg["load_in_4bit"],
        bnb_4bit_quant_type=qcfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=qcfg["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=getattr(torch, qcfg["bnb_4bit_compute_dtype"]),
    )


@torch.inference_mode()
def gen(model, tok, user_prompt: str, max_new: int = 160) -> str:
    msgs = [{"role": "user", "content": user_prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main() -> int:
    cfg_path = ROOT / "configs" / "tinyllama_local.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())

    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    ckpt_dir = ROOT / cfg["training"]["output_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log.info("loading tokenizer for %s", cfg["model"]["name"])
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    log.info("loading model in 4-bit NF4 on cuda:0")
    base = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"],
        quantization_config=bnb_cfg(cfg["quantization"]),
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
    )
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base)

    eval_prompts = held_out_prompts(DataConfig(**cfg["data"]), n=5)

    log.info("baseline generation (5 prompts, before training)")
    base_outputs = []
    for ex in eval_prompts:
        base_outputs.append(gen(base, tok, ex["prompt"]))

    lora = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        bias=cfg["lora"]["bias"],
        target_modules=cfg["lora"]["target_modules"],
        task_type="CAUSAL_LM",
    )

    log.info("preparing data splits")
    train_ds, eval_ds = load_splits(DataConfig(**cfg["data"]), tok)
    train_ds = train_ds.select(range(min(2000, len(train_ds))))

    sft_args = SFTConfig(
        output_dir=str(ckpt_dir),
        num_train_epochs=cfg["training"]["num_train_epochs"],
        max_steps=cfg["training"]["max_steps"],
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
        report_to=cfg["training"]["report_to"],
        run_name=cfg["training"]["run_name"],
        seed=cfg["training"]["seed"],
        max_seq_length=cfg["data"]["max_seq_length"],
        dataset_text_field="text",
        packing=False,
    )

    log.info("starting SFT (max_steps=%d)", cfg["training"]["max_steps"])
    t0 = time.time()
    trainer = SFTTrainer(
        model=base,
        args=sft_args,
        train_dataset=train_ds,
        peft_config=lora,
        tokenizer=tok,
    )
    trainer.train()
    train_secs = time.time() - t0

    trainer.save_model(str(ckpt_dir))
    tok.save_pretrained(str(ckpt_dir))
    log.info("saved adapter to %s", ckpt_dir)

    loss_log = [{"step": l["step"], "loss": l.get("loss")}
                for l in trainer.state.log_history if "loss" in l]

    log.info("post-training generation (same 5 prompts)")
    tuned_outputs = []
    for ex in eval_prompts:
        tuned_outputs.append(gen(base, tok, ex["prompt"]))

    samples = [
        {
            "prompt": ex["prompt"],
            "reference": ex["reference"],
            "base": b,
            "tuned": t,
        }
        for ex, b, t in zip(eval_prompts, base_outputs, tuned_outputs)
    ]

    results = {
        "model": cfg["model"]["name"],
        "lora": cfg["lora"],
        "train_steps": cfg["training"]["max_steps"],
        "train_seconds": round(train_secs, 1),
        "loss_log": loss_log,
        "samples": samples,
    }

    (out_dir / "local_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        f"# QLoRA Local Run — {cfg['model']['name']} on RTX A4000",
        "",
        f"- Model: `{cfg['model']['name']}`",
        f"- 4-bit NF4 + double-quant, bf16 compute",
        f"- LoRA r={cfg['lora']['r']}, alpha={cfg['lora']['alpha']}, "
        f"targets={cfg['lora']['target_modules']}",
        f"- Train steps: **{cfg['training']['max_steps']}** "
        f"(batch {cfg['training']['per_device_train_batch_size']}, "
        f"grad-accum {cfg['training']['gradient_accumulation_steps']})",
        f"- Wall time: **{train_secs:.1f}s**",
        "",
        "## Loss curve",
        "",
        "| step | loss |",
        "|---|---|",
    ]
    for entry in loss_log:
        md.append(f"| {entry['step']} | {entry['loss']:.4f} |")
    md += ["", "## Before / after samples", ""]
    for i, s in enumerate(samples, 1):
        md += [
            f"### Sample {i}",
            "",
            f"**Prompt:** {s['prompt'][:300]}",
            "",
            "**Base (no adapter):**",
            "",
            "```",
            s["base"][:600],
            "```",
            "",
            "**Tuned (LoRA):**",
            "",
            "```",
            s["tuned"][:600],
            "```",
            "",
            "**Reference:**",
            "",
            "```",
            s["reference"][:400],
            "```",
            "",
        ]

    (out_dir / "local_run.md").write_text("\n".join(md), encoding="utf-8")
    log.info("wrote outputs/local_run.md and outputs/local_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
