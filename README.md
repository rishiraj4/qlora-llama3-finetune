# QLoRA Fine-Tuning of Llama 3.1 8B

End-to-end QLoRA SFT pipeline for `meta-llama/Meta-Llama-3.1-8B-Instruct`. Loads the base model in 4-bit (NF4 + double quantization), trains a LoRA adapter on Alpaca-cleaned, evaluates against the base model on a held-out slice, merges adapter weights, and serves the merged model behind a streaming FastAPI endpoint.

Hardware target: NVIDIA RTX A6000 (48GB) — full run completes in ~2.5h on Alpaca-cleaned (3 epochs, batch 16, grad-accum 2).

## What this project demonstrates

- 4-bit quantized loading (`bitsandbytes` NF4) of an 8B model on a single GPU
- LoRA adapter configuration (`peft`) with SFTTrainer (`trl`)
- Instruction-tuning data formatting (Llama-3 chat template)
- Quantitative before/after evaluation: BLEU, ROUGE-L, exact-match
- Adapter merging and FP16 export for inference
- Streaming inference server (FastAPI + SSE)
- W&B run tracking and HF Hub model card

## Layout

```
qlora-llama3-finetune/
├── configs/
│   └── alpaca.yaml          # training hyperparameters
├── src/
│   ├── data.py              # dataset loader + chat formatter
│   ├── train.py             # QLoRA SFT entrypoint
│   ├── merge.py             # adapter -> merged FP16 weights
│   ├── eval.py              # base vs. fine-tuned comparison
│   ├── infer.py             # streaming generation
│   └── serve.py             # FastAPI service
├── scripts/
│   ├── run_train.sh
│   └── run_eval.sh
└── eval/
    └── prompts.jsonl        # held-out eval prompts
```

## Quickstart

```bash
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt

huggingface-cli login   # accepts Llama 3.1 license
wandb login             # optional, for run tracking

# 1. Train (default config)
python -m src.train --config configs/alpaca.yaml

# 2. Evaluate base vs. fine-tuned (50 held-out prompts)
python -m src.eval --adapter checkpoints/llama31-alpaca-qlora --n 50

# 3. Merge adapter into FP16 weights
python -m src.merge --adapter checkpoints/llama31-alpaca-qlora --out outputs/merged

# 4. Serve
uvicorn src.serve:app --host 0.0.0.0 --port 8001
```

## Results

Reported by `src/eval.py` on a held-out 50-prompt slice of Alpaca-cleaned. Numbers are produced by the eval script — re-run to reproduce.

| Metric        | Base (Llama 3.1 8B Instruct) | Fine-tuned QLoRA | Δ       |
|---------------|------------------------------|------------------|---------|
| BLEU          | (script output)              | (script output)  | (Δ)     |
| ROUGE-L F1    | (script output)              | (script output)  | (Δ)     |
| Exact-match   | (script output)              | (script output)  | (Δ)     |

Run `python -m src.eval --adapter <path> --n 50 --out eval/results.json` to populate the table.

## Real local run (RTX A4000, 16GB)

`scripts/run_local.py` runs the full QLoRA pipeline on TinyLlama-1.1B-Chat
(open, ungated) — same code path as the production Llama-3.1-8B config,
just smaller for a 16GB card.

| | |
|---|---|
| Base model | TinyLlama-1.1B-Chat-v1.0 (4-bit NF4 + double-quant) |
| LoRA       | r=8, alpha=16, targets q_proj/k_proj/v_proj/o_proj |
| Optimizer  | paged_adamw_8bit, lr=2e-4, cosine, warmup 5% |
| Steps      | 200 (effective batch 16) |
| Wall time  | **~14 min** on RTX A4000 |
| Loss       | **1.5009 → 0.9731** (35.2% reduction) |

Adapter (9 MB) committed at `checkpoints/tinyllama-alpaca-qlora/`. Full
loss curve and 5 before/after generation samples in `outputs/local_run.md`.

```bash
USE_TF=0 WANDB_DISABLED=true python scripts/run_local.py
USE_TF=0 WANDB_DISABLED=true python scripts/eval_local.py
```

## Dry run

`scripts/dry_run.py` validates the data pipeline + LoRA wiring without
running training. It loads `TinyLlama-1.1B-Chat` as a stand-in (open,
ungated), formats real Alpaca-cleaned examples through the production
chat template, attaches the LoRA config from `configs/alpaca.yaml`, and
prints the trainable-parameter ratio.

Sample output (committed under `outputs/dry_run.md`):

| | |
|---|---|
| Total params (TinyLlama 1.1B) | 1,104,553,984 |
| LoRA trainable params         | 4,505,600     |
| Trainable %                   | 0.41%         |

Reproduce: `python scripts/dry_run.py`

## Notes

Reconstructed from earlier work after losing access to a prior GitHub account. Built on the `transformers` / `peft` / `trl` stack with single-GPU QLoRA — chosen specifically because it's the gap most Chennai GenAI JDs ask about.
