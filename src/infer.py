"""Inference helpers: load model (base + adapter or merged) and generate."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from threading import Thread
from typing import Iterator

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

from .data import SYSTEM_PROMPT

log = logging.getLogger(__name__)


@dataclass
class GenConfig:
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True


def _bnb_4bit() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


class Generator:
    def __init__(
        self,
        base_model: str,
        adapter_path: str | None = None,
        merged_path: str | None = None,
        load_4bit: bool = True,
    ) -> None:
        path = merged_path or base_model
        log.info("loading tokenizer from %s", path)
        self.tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        log.info("loading model from %s (4bit=%s)", path, load_4bit)
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            quantization_config=_bnb_4bit() if load_4bit else None,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
        )

        if adapter_path and not merged_path:
            log.info("attaching LoRA adapter from %s", adapter_path)
            self.model = PeftModel.from_pretrained(self.model, adapter_path)

        self.model.eval()

    def _build_prompt(self, user: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    @torch.inference_mode()
    def generate(self, user: str, cfg: GenConfig | None = None) -> str:
        cfg = cfg or GenConfig()
        prompt = self._build_prompt(user)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            do_sample=cfg.do_sample,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        gen = out[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen, skip_special_tokens=True).strip()

    def stream(self, user: str, cfg: GenConfig | None = None) -> Iterator[str]:
        cfg = cfg or GenConfig()
        prompt = self._build_prompt(user)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        kwargs = dict(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            do_sample=cfg.do_sample,
            pad_token_id=self.tokenizer.eos_token_id,
            streamer=streamer,
        )
        thread = Thread(target=self.model.generate, kwargs=kwargs)
        thread.start()
        for tok in streamer:
            yield tok
        thread.join()
