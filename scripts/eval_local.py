"""Generate before/after samples + write the local-run report.

Companion to scripts/run_local.py: trains, this evaluates. Loads the base
model fresh in 4-bit, generates 5 baselines, attaches the LoRA adapter,
generates 5 tuned outputs, then dumps outputs/local_run.md.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import yaml  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

from src.data import DataConfig, held_out_prompts  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("eval_local")


def bnb_cfg() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


@torch.inference_mode()
def gen(model, tok, prompt: str, max_new: int = 160) -> str:
    msgs = [{"role": "user", "content": prompt}]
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
    cfg = yaml.safe_load((ROOT / "configs" / "tinyllama_local.yaml").read_text())
    adapter = ROOT / cfg["training"]["output_dir"]
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)

    log.info("loading tokenizer + base model in 4-bit")
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        cfg["model"]["name"],
        quantization_config=bnb_cfg(),
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
    )
    base.eval()

    eval_prompts = held_out_prompts(DataConfig(**cfg["data"]), n=5)

    log.info("baseline generation")
    base_outputs = [gen(base, tok, ex["prompt"]) for ex in eval_prompts]

    log.info("attaching adapter from %s", adapter)
    tuned = PeftModel.from_pretrained(base, str(adapter))
    tuned.eval()

    log.info("tuned generation")
    tuned_outputs = [gen(tuned, tok, ex["prompt"]) for ex in eval_prompts]

    samples = [
        {"prompt": ex["prompt"], "reference": ex["reference"], "base": b, "tuned": t}
        for ex, b, t in zip(eval_prompts, base_outputs, tuned_outputs)
    ]

    # Pull loss curve from the trainer's saved trainer_state.json if present
    loss_log = []
    state_path = adapter / "trainer_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        for entry in state.get("log_history", []):
            if "loss" in entry and "step" in entry:
                loss_log.append({"step": entry["step"], "loss": entry["loss"]})

    summary = {
        "model": cfg["model"]["name"],
        "lora": cfg["lora"],
        "train_steps": cfg["training"]["max_steps"],
        "loss_log": loss_log,
        "samples": samples,
    }
    (out_dir / "local_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md: list[str] = [
        f"# QLoRA Local Run — {cfg['model']['name']} on RTX A4000",
        "",
        "End-to-end QLoRA training, fully run on the local A4000 (16GB).",
        "",
        f"- Base model: `{cfg['model']['name']}` (loaded in 4-bit NF4 + double-quant)",
        f"- LoRA: r={cfg['lora']['r']}, alpha={cfg['lora']['alpha']}, "
        f"targets={cfg['lora']['target_modules']}",
        f"- Optimizer: paged_adamw_8bit, lr=2e-4, cosine schedule",
        f"- Train steps: **{cfg['training']['max_steps']}**, "
        f"effective batch {cfg['training']['per_device_train_batch_size']}"
        f" × {cfg['training']['gradient_accumulation_steps']}",
        "",
    ]

    if loss_log:
        first = loss_log[0]["loss"]
        last = loss_log[-1]["loss"]
        md += [
            f"- Loss: **{first:.4f} → {last:.4f}** "
            f"({(first - last) / first * 100:.1f}% reduction)",
            "",
            "## Loss curve",
            "",
            "| step | loss |",
            "|---|---|",
        ]
        for entry in loss_log:
            md.append(f"| {entry['step']} | {entry['loss']:.4f} |")
        md.append("")

    md += ["## Before / after generations (greedy decoding)", ""]
    for i, s in enumerate(samples, 1):
        md += [
            f"### Sample {i}",
            "",
            "**Prompt:**",
            "",
            "```",
            s["prompt"][:400],
            "```",
            "",
            "**Base (no adapter):**",
            "",
            "```",
            s["base"][:600],
            "```",
            "",
            "**Tuned (LoRA adapter):**",
            "",
            "```",
            s["tuned"][:600],
            "```",
            "",
            "**Alpaca reference:**",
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
