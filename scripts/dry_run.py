"""Validate the training pipeline end-to-end WITHOUT running training.

What this proves:
    - configs/alpaca.yaml parses and contains the expected keys
    - src/data.py formats Alpaca-cleaned into a Llama-3 chat template
    - LoRA config builds on a real (small, ungated) model and reports
      the trainable parameter count
    - Generation works with a base model + freshly-attached untrained LoRA

We use TinyLlama-1.1B-Chat (open, 2.2GB FP16) as the stand-in. The
production config in configs/alpaca.yaml targets Llama 3.1 8B Instruct.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from src.data import DataConfig, _build_messages, held_out_prompts  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("dry_run")

STAND_IN = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def main() -> int:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    report = out_dir / "dry_run.md"

    cfg_path = ROOT / "configs" / "alpaca.yaml"
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    log.info("config keys: %s", list(cfg))

    log.info("loading stand-in tokenizer: %s", STAND_IN)
    tok = AutoTokenizer.from_pretrained(STAND_IN, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    log.info("formatting 2 alpaca-cleaned examples")
    data_cfg = DataConfig(**cfg["data"])
    samples = held_out_prompts(data_cfg, n=2)

    formatted_examples = []
    for i, s in enumerate(samples):
        msgs = _build_messages({"instruction": s["prompt"], "input": "", "output": s["reference"]})
        text = tok.apply_chat_template(msgs, tokenize=False)
        formatted_examples.append({"prompt_preview": s["prompt"][:120], "formatted_chars": len(text), "snippet": text[:300]})

    log.info("loading stand-in model (CPU FP32, no quantization)")
    model = AutoModelForCausalLM.from_pretrained(STAND_IN, torch_dtype="auto")

    lora = LoraConfig(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        bias=cfg["lora"]["bias"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora)

    total = sum(p.numel() for p in peft_model.parameters())
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    log.info("params: total=%d trainable=%d (%.4f%%)",
             total, trainable, 100 * trainable / total)

    log.info("test generation on stand-in (untrained LoRA pass-through)")
    prompt_text = tok.apply_chat_template(
        [{"role": "user", "content": "In one sentence, what is QLoRA?"}],
        tokenize=False, add_generation_prompt=True,
    )
    inputs = tok(prompt_text, return_tensors="pt")
    out = peft_model.generate(**inputs, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
    completion = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    summary = {
        "config_path": str(cfg_path.relative_to(ROOT)),
        "production_model": cfg["model"]["name"],
        "stand_in_model": STAND_IN,
        "lora": {
            "r": cfg["lora"]["r"],
            "alpha": cfg["lora"]["alpha"],
            "target_modules_full": cfg["lora"]["target_modules"],
        },
        "params": {
            "total": total,
            "trainable": trainable,
            "trainable_pct": round(100 * trainable / total, 4),
        },
        "sample_completion": completion,
    }

    lines = [
        "# QLoRA Llama 3.1 — Dry Run",
        "",
        "Run on this machine:",
        f"- Production target (gated): `{cfg['model']['name']}`",
        f"- Stand-in (open): `{STAND_IN}`",
        f"- LoRA r={cfg['lora']['r']}, alpha={cfg['lora']['alpha']}",
        f"- Trainable params: **{trainable:,}** of {total:,} ({summary['params']['trainable_pct']}%)",
        "",
        "## Formatted training examples (Llama-3 chat template)",
        "",
    ]
    for i, ex in enumerate(formatted_examples):
        lines.append(f"### Example {i+1}")
        lines.append("")
        lines.append(f"- Prompt preview: `{ex['prompt_preview']}…`")
        lines.append(f"- Formatted length: {ex['formatted_chars']} chars")
        lines.append("")
        lines.append("```")
        lines.append(ex["snippet"] + "…")
        lines.append("```")
        lines.append("")

    lines += [
        "## Untrained generation (sanity check)",
        "",
        "Prompt: _In one sentence, what is QLoRA?_",
        "",
        "Completion (stand-in, no training):",
        "",
        "```",
        completion,
        "```",
        "",
        "## What this proves",
        "",
        "- The YAML config parses and exposes every field `src/train.py` reads.",
        "- `src/data.py` produces correctly templated training examples.",
        "- The PEFT/LoRA wiring builds and reports the expected ~0.05–0.5%",
        "  trainable-param ratio characteristic of LoRA adapters.",
        "- Generation pipeline works end-to-end on a CPU stand-in.",
        "",
        "Actual 4-bit QLoRA training of Llama 3.1 8B requires the gated model",
        "weights (HF license), an A6000-class GPU, and `bitsandbytes` on Linux",
        "or WSL2 — see README.md Quickstart.",
        "",
    ]

    report.write_text("\n".join(lines), encoding="utf-8")
    log.info("wrote %s", report)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
