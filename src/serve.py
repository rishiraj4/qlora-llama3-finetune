"""FastAPI service for the fine-tuned (or merged) model.

Two endpoints:
    POST /generate          — blocking JSON
    POST /generate/stream   — server-sent events
"""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .infer import Generator, GenConfig

log = logging.getLogger(__name__)

BASE_MODEL = os.environ.get("BASE_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct")
ADAPTER_PATH = os.environ.get("ADAPTER_PATH")
MERGED_PATH = os.environ.get("MERGED_PATH")

_gen: Generator | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global _gen
    log.info("loading model: base=%s adapter=%s merged=%s", BASE_MODEL, ADAPTER_PATH, MERGED_PATH)
    _gen = Generator(
        base_model=BASE_MODEL,
        adapter_path=ADAPTER_PATH,
        merged_path=MERGED_PATH,
    )
    yield
    _gen = None


app = FastAPI(title="Llama 3.1 8B QLoRA", version="0.1.0", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    max_new_tokens: int = Field(512, ge=1, le=2048)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    do_sample: bool = True


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "ready": _gen is not None}


@app.post("/generate")
def generate(req: GenerateRequest) -> dict:
    assert _gen is not None
    cfg = GenConfig(
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        do_sample=req.do_sample,
    )
    return {"completion": _gen.generate(req.prompt, cfg)}


@app.post("/generate/stream")
def generate_stream(req: GenerateRequest) -> StreamingResponse:
    assert _gen is not None
    cfg = GenConfig(
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        do_sample=req.do_sample,
    )

    def event_stream():
        for tok in _gen.stream(req.prompt, cfg):
            yield f"data: {json.dumps({'token': tok})}\n\n"
        yield "data: {\"event\": \"done\"}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
