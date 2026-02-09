"""Before/after eval: base Llama 3.1 8B Instruct vs. QLoRA-tuned adapter.

Generates 50 (default) responses from each model on held-out Alpaca-cleaned
prompts and reports BLEU, ROUGE-L, and exact-match.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import sacrebleu
import yaml
from rouge_score import rouge_scorer
from tqdm import tqdm

from .data import DataConfig, held_out_prompts
from .infer import Generator, GenConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("eval")


def _scores(refs: list[str], hyps: list[str]) -> dict:
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l = sum(
        scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)
    ) / max(len(refs), 1)
    em = sum(int(r.strip() == h.strip()) for r, h in zip(refs, hyps)) / max(len(refs), 1)
    return {
        "bleu": round(bleu, 2),
        "rougeL": round(rouge_l, 4),
        "exact_match": round(em, 4),
    }


def _run(gen: Generator, prompts: list[dict], gen_cfg: GenConfig) -> tuple[list[str], list[str]]:
    refs, hyps = [], []
    for ex in tqdm(prompts, desc="generate"):
        hyp = gen.generate(ex["prompt"], gen_cfg)
        refs.append(ex["reference"])
        hyps.append(hyp)
    return refs, hyps


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/alpaca.yaml")
    p.add_argument("--adapter", required=True, help="path to LoRA adapter dir")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--out", default="eval/results.json")
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--greedy", action="store_true")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    base_model = cfg["model"]["name"]

    data_cfg = DataConfig(**cfg["data"])
    prompts = held_out_prompts(data_cfg, n=args.n)
    log.info("eval on %d held-out prompts", len(prompts))

    gen_cfg = GenConfig(max_new_tokens=args.max_new_tokens, do_sample=not args.greedy)

    log.info("=== base model ===")
    base = Generator(base_model=base_model)
    refs, base_hyps = _run(base, prompts, gen_cfg)
    base_metrics = _scores(refs, base_hyps)
    log.info("base: %s", base_metrics)
    del base

    log.info("=== fine-tuned (base + adapter) ===")
    tuned = Generator(base_model=base_model, adapter_path=args.adapter)
    _, tuned_hyps = _run(tuned, prompts, gen_cfg)
    tuned_metrics = _scores(refs, tuned_hyps)
    log.info("tuned: %s", tuned_metrics)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "n": len(prompts),
                "base": base_metrics,
                "tuned": tuned_metrics,
                "delta": {
                    k: round(tuned_metrics[k] - base_metrics[k], 4)
                    for k in base_metrics
                },
                "samples": [
                    {"prompt": p["prompt"], "reference": r, "base": b, "tuned": t}
                    for p, r, b, t in zip(prompts, refs, base_hyps, tuned_hyps)
                ][:10],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    log.info("wrote %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
