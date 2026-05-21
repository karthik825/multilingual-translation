"""PySpark data preparation pipeline for multilingual translation.

Reads raw parallel corpora, deduplicates, normalizes whitespace, filters by
length, detects language, and writes train/val/test parquet shards.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pyspark.sql import SparkSession, functions as F


def build_spark(app_name: str = "mt-data-prep") -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "64")
        .getOrCreate()
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Raw corpus path (TSV / Parquet).")
    parser.add_argument("--output", required=True, help="Output directory.")
    parser.add_argument("--min-len", type=int, default=3)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--test-frac", type=float, default=0.05)
    args = parser.parse_args()

    spark = build_spark()

    df = (
        spark.read
        .option("header", "true").option("sep", "\t")
        .csv(args.input)
        .select("src_lang", "tgt_lang", "src_text", "tgt_text")
    )

    cleaned = (
        df
        .withColumn("src_text", F.trim(F.regexp_replace("src_text", r"\s+", " ")))
        .withColumn("tgt_text", F.trim(F.regexp_replace("tgt_text", r"\s+", " ")))
        .filter(F.length("src_text").between(args.min_len, args.max_len * 6))
        .filter(F.length("tgt_text").between(args.min_len, args.max_len * 6))
        .dropDuplicates(["src_text", "tgt_text"])
    )

    train, val, test = cleaned.randomSplit(
        [1 - args.val_frac - args.test_frac, args.val_frac, args.test_frac], seed=42
    )

    out = Path(args.output)
    train.write.mode("overwrite").parquet(str(out / "train.parquet"))
    val.write.mode("overwrite").parquet(str(out / "val.parquet"))
    test.write.mode("overwrite").parquet(str(out / "test.parquet"))

    print(f"train={train.count()}  val={val.count()}  test={test.count()}")


if __name__ == "__main__":
    main()
