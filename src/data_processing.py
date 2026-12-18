"""Download, inspect, clean, and save the official BANKING77 CSV files."""
from __future__ import annotations

from pathlib import Path
from urllib.request import Request, urlopen
import sys
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
RAW_TRAIN = DATA_DIR / "train.csv"
RAW_TEST = DATA_DIR / "test.csv"
CLEAN_TRAIN = DATA_DIR / "clean_train.csv"
CLEAN_TEST = DATA_DIR / "clean_test.csv"
CLEAN_ALL = DATA_DIR / "banking77_clean.csv"
PROCESSING_SUMMARY = DATA_DIR / "processing_summary.json"

URLS = {
    RAW_TRAIN: "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
    RAW_TEST: "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
}


def download_file(url: str, destination: Path) -> None:
    """Download a source CSV with a clear network error message."""
    print(f"Downloading {destination.name} ...")
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 Banking77-NLP-Student-Project"})
    try:
        with urlopen(request, timeout=45) as response, destination.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
    except Exception as exc:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download {destination.name}. Check your internet connection, "
            f"then open this direct link in a browser and save it as {destination.name}:\n{url}\n"
            f"Original error: {exc}"
        ) from exc


def ensure_raw_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for destination, url in URLS.items():
        if not destination.exists() or destination.stat().st_size < 1000:
            download_file(url, destination)


def clean_frame(frame: pd.DataFrame, split_name: str) -> tuple[pd.DataFrame, dict[str, int]]:
    # The supplied BANKING77 CSV files use `label_text` for the human-readable
    # intent name and `label` for its numeric ID. Normalize that source schema
    # to the project target name `category`.
    if "category" not in frame.columns and "label_text" in frame.columns:
        frame = frame.rename(columns={"label_text": "category"})

    required = {"text", "category"}
    if not required.issubset(frame.columns):
        raise ValueError(
            f"{split_name} CSV must contain `text` and either `category` or `label_text`. "
            f"Found: {frame.columns.tolist()}"
        )

    data = frame[["text", "category"]].copy()
    original_rows = len(data)
    missing_before = int(data[["text", "category"]].isna().any(axis=1).sum())
    data = data.dropna(subset=["text", "category"])
    data["text"] = data["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    data["category"] = data["category"].astype(str).str.strip().str.lower()
    empty_text = int(data["text"].eq("").sum())
    data = data[data["text"].ne("") & data["category"].ne("")]

    duplicate_rows = int(data.duplicated(subset=["text"], keep="first").sum())
    data = data.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)

    stats = {
        "original_rows": original_rows,
        "missing_rows_removed": missing_before,
        "empty_text_removed": empty_text,
        "duplicate_text_removed": duplicate_rows,
        "clean_rows": len(data),
    }
    print(f"\n{split_name.upper()} CLEANING")
    for key, value in stats.items():
        print(f"{key.replace('_', ' ').title()}: {value}")
    print("Unique categories:", data["category"].nunique())
    return data, stats


def main() -> int:
    print("=" * 72)
    print("BANKING77 — DATA EXPLORATION AND CLEANING")
    print("=" * 72)
    try:
        ensure_raw_files()
        train_raw = pd.read_csv(RAW_TRAIN)
        test_raw = pd.read_csv(RAW_TEST)
    except Exception as exc:
        print("\nDATA DOWNLOAD / LOAD FAILED")
        print(exc)
        print("\nYou can download the two CSV files manually from:")
        for path, url in URLS.items():
            print(f"{path.name}: {url}")
        return 1

    print("\nRAW DATA OVERVIEW")
    print("Training rows:", len(train_raw))
    print("Test rows:", len(test_raw))
    print("Total rows:", len(train_raw) + len(test_raw))
    print("Training columns:", train_raw.columns.tolist())
    print("Test columns:", test_raw.columns.tolist())
    print("Target source column:", "label_text" if "label_text" in train_raw.columns else "category")
    print("Training missing values:\n", train_raw.isna().sum().to_string())
    print("Test missing values:\n", test_raw.isna().sum().to_string())
    print("Training duplicate texts:", int(train_raw["text"].duplicated().sum()))
    print("Test duplicate texts:", int(test_raw["text"].duplicated().sum()))

    train, train_stats = clean_frame(train_raw, "training split")
    test, test_stats = clean_frame(test_raw, "official test split")

    # Keep the official test split untouched by training. If an exact text appears
    # in both files, remove it from training to prevent text leakage into the test set.
    test_texts = set(test["text"])
    overlap_mask = train["text"].isin(test_texts)
    overlap_count = int(overlap_mask.sum())
    if overlap_count:
        train = train.loc[~overlap_mask].reset_index(drop=True)
    print("\nCROSS-SPLIT LEAKAGE CHECK")
    print("Exact texts shared by train and test removed from train:", overlap_count)
    print("Final training rows:", len(train))
    print("Final test rows:", len(test))

    all_categories = set(train["category"]) | set(test["category"])
    if len(all_categories) != 77:
        print(f"WARNING: Expected 77 categories; found {len(all_categories)}.")
    if set(train["category"]) != set(test["category"]):
        missing = sorted(set(train["category"]) - set(test["category"]))
        absent = sorted(set(test["category"]) - set(train["category"]))
        print("Category sets differ. Train-only:", missing, "Test-only:", absent)

    train.to_csv(CLEAN_TRAIN, index=False, encoding="utf-8")
    test.to_csv(CLEAN_TEST, index=False, encoding="utf-8")
    combined = pd.concat(
        [train.assign(split="train"), test.assign(split="test")], ignore_index=True
    )
    combined.to_csv(CLEAN_ALL, index=False, encoding="utf-8")
    processing_summary = {
        "raw_train_rows": int(len(train_raw)),
        "raw_test_rows": int(len(test_raw)),
        "clean_train_rows": int(len(train)),
        "clean_test_rows": int(len(test)),
        "total_clean_rows": int(len(combined)),
        "intent_categories": int(combined["category"].nunique()),
        "train_stats_before_cross_split_check": train_stats,
        "test_stats": test_stats,
        "cross_split_overlap_removed_from_train": overlap_count,
        "median_train_words": float(train["text"].str.split().str.len().median()),
        "category_counts_train": {str(k): int(v) for k, v in train["category"].value_counts().sort_index().items()},
    }
    PROCESSING_SUMMARY.write_text(json.dumps(processing_summary, indent=2), encoding="utf-8")

    print("\nCLEAN DATA SAVED")
    print(CLEAN_TRAIN.relative_to(ROOT))
    print(CLEAN_TEST.relative_to(ROOT))
    print(CLEAN_ALL.relative_to(ROOT))
    print(PROCESSING_SUMMARY.relative_to(ROOT))
    print("Total cleaned rows:", len(combined))
    print("Unique categories:", combined["category"].nunique())
    print("\nTraining category counts (first 15):")
    print(train["category"].value_counts().head(15).to_string())
    print("\nMedian training message length (words):", train["text"].str.split().str.len().median())
    print("\nDATA PROCESSING COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
