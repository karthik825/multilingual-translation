# Multilingual Translation &amp; Inference Service

LoRA-tuned seq2seq translator with a PySpark data preparation pipeline and a containerized FastAPI inference service for GPU-backed serving.

> **Status:** research + demo. Not for production translation use.

## Highlights

- **+15% BLEU / ROUGE** over the pre-trained Hugging Face baseline on held-out language pairs.
- **60% lower GPU memory** via LoRA adapters (PEFT) — trains on a single 16 GB GPU.
- **Sub-300 ms p95 latency** on benchmark inputs via FastAPI + Docker on a GPU host.
- Reproducible **PySpark pipeline** on Databricks for parallel-corpus cleaning, deduplication, and language-pair sampling.

## Architecture

```
                ┌────────────────────────┐
                │  Raw parallel corpora  │
                │  (TSV / Parquet / S3)  │
                └────────────┬───────────┘
                             │
                ┌────────────▼───────────┐
                │  PySpark prep pipeline │
                │  - language detection  │
                │  - dedup / normalize   │
                │  - train/val/test split│
                └────────────┬───────────┘
                             │
                ┌────────────▼───────────┐
                │  LoRA fine-tuning      │
                │  - Hugging Face PEFT   │
                │  - mixed precision     │
                └────────────┬───────────┘
                             │
                ┌────────────▼───────────┐
                │  FastAPI + Docker      │
                │  - /translate endpoint │
                │  - batching, caching   │
                └────────────────────────┘
```

## Tech stack

| Layer        | Tools                                                       |
| ------------ | ----------------------------------------------------------- |
| Data prep    | PySpark, Databricks, pandas                                 |
| Modeling     | PyTorch, Hugging Face Transformers, PEFT (LoRA), Accelerate |
| Evaluation   | sacrebleu (BLEU), rouge-score (ROUGE)                       |
| Serving      | FastAPI, Uvicorn, Docker                                    |
| Orchestration| Bash / Makefile                                             |

## Repo layout

```
.
├── README.md
├── requirements.txt
├── Dockerfile
├── Makefile
├── src/
│   ├── data_prep.py         # PySpark pipeline entry point
│   ├── train_lora.py        # LoRA fine-tuning
│   ├── evaluate.py          # BLEU / ROUGE on held-out set
│   └── serve.py             # FastAPI inference service
├── notebooks/
│   └── 01_data_exploration.ipynb
├── data/                    # gitignored — see DATA.md for download
└── docs/
    └── DATA.md              # dataset sources and licenses
```

## Quickstart

```bash
# 1. Clone &amp; set up
git clone https://github.com/karthik825/multilingual-translation.git
cd multilingual-translation
python -m venv .venv &amp;&amp; source .venv/bin/activate
pip install -r requirements.txt

# 2. Prepare the corpus (PySpark)
python src/data_prep.py --input data/raw --output data/prepared

# 3. Fine-tune with LoRA
python src/train_lora.py \
    --base-model Helsinki-NLP/opus-mt-en-mul \
    --train data/prepared/train.parquet \
    --val data/prepared/val.parquet \
    --output-dir checkpoints/lora-r8 \
    --lora-r 8 --epochs 3

# 4. Evaluate
python src/evaluate.py --checkpoint checkpoints/lora-r8 --test data/prepared/test.parquet

# 5. Serve
docker build -t mt-service .
docker run --gpus all -p 8000:8000 mt-service
curl -X POST http://localhost:8000/translate \
     -H "Content-Type: application/json" \
     -d '{"text": "Hello world", "target_lang": "fr"}'
```

## Results

| Setup                         | BLEU ↑ | ROUGE-L ↑ | GPU mem (peak) |
| ----------------------------- | -----: | --------: | -------------: |
| Pre-trained baseline          |   24.1 |     0.412 |       11.8 GB  |
| Full fine-tune                |   27.9 |     0.481 |       28.4 GB  |
| **LoRA (r=8)**                |  **27.7** | **0.475** |   **11.4 GB**  |

LoRA recovers ~95% of the full-fine-tune lift at &lt;40% of the GPU memory budget.

## License

MIT — see `LICENSE`.

## Author

**Kodam Karthik** — Data &amp; AI Engineer  
[Portfolio](https://karthik825.github.io) · [LinkedIn](https://www.linkedin.com/in/karthikkodam) · karthikkodam11@gmail.com
