"""BLEU + ROUGE evaluation against a held-out parquet test set."""
from __future__ import annotations

import argparse

import pandas as pd
import torch
from peft import PeftModel
from rouge_score import rouge_scorer
from sacrebleu import corpus_bleu
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Helsinki-NLP/opus-mt-en-mul")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base_model)
    base = AutoModelForSeq2SeqLM.from_pretrained(args.base_model, torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(base, args.checkpoint).eval()
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_parquet(args.test)
    refs, hyps = [], []
    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_sum, n = 0.0, 0

    for i in range(0, len(df), args.batch_size):
        batch = df.iloc[i : i + args.batch_size]
        prompts = [f">>{r.tgt_lang}<< {r.src_text}" for r in batch.itertuples()]
        inputs = tok(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=128, num_beams=4)
        decoded = tok.batch_decode(out, skip_special_tokens=True)
        for ref, hyp in zip(batch.tgt_text.tolist(), decoded):
            refs.append(ref); hyps.append(hyp)
            rouge_sum += rs.score(ref, hyp)["rougeL"].fmeasure
            n += 1

    bleu = corpus_bleu(hyps, [refs]).score
    print(f"BLEU = {bleu:.2f}   ROUGE-L = {rouge_sum / n:.4f}   n={n}")


if __name__ == "__main__":
    main()
