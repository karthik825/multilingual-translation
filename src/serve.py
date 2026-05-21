"""FastAPI inference service for the LoRA-tuned translator."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


CHECKPOINT = os.getenv("CHECKPOINT_DIR", "checkpoints/lora-r8")
BASE_MODEL = os.getenv("BASE_MODEL", "Helsinki-NLP/opus-mt-en-mul")

_state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, CHECKPOINT)
    model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
    _state["tok"] = tok
    _state["model"] = model
    yield
    _state.clear()


app = FastAPI(title="Multilingual Translation Service", lifespan=lifespan)


class TranslateIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2048)
    target_lang: str = Field(..., min_length=2, max_length=8)


class TranslateOut(BaseModel):
    text: str
    target_lang: str
    translation: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": BASE_MODEL, "checkpoint": CHECKPOINT}


@app.post("/translate", response_model=TranslateOut)
def translate(payload: TranslateIn) -> TranslateOut:
    if "model" not in _state:
        raise HTTPException(503, "model not ready")
    tok, model = _state["tok"], _state["model"]
    prompt = f">>{payload.target_lang}<< {payload.text}"
    inputs = tok(prompt, return_tensors="pt", truncation=True).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=128, num_beams=4)
    translation = tok.decode(out[0], skip_special_tokens=True)
    return TranslateOut(text=payload.text, target_lang=payload.target_lang, translation=translation)
