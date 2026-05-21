# Datasets

This repo trains on publicly available parallel corpora.  No data is committed.

## Suggested sources

| Source        | Languages           | Notes                                   |
| ------------- | ------------------- | --------------------------------------- |
| OPUS Tatoeba  | many                | https://opus.nlpl.eu/Tatoeba.php        |
| FLORES-200    | 200                 | https://github.com/facebookresearch/flores |
| WMT shared tasks | EN ↔ many        | https://www.statmt.org/wmt23/           |
| TED Talks     | many                | https://opus.nlpl.eu/TED2020.php        |

## Expected schema

`data/raw/*.tsv` with header:
```
src_lang	tgt_lang	src_text	tgt_text
```

## Reproducibility

After downloading, run:
```bash
python src/data_prep.py --input data/raw --output data/prepared
```
This will produce `train.parquet`, `val.parquet`, `test.parquet` with a fixed seed (`42`).
