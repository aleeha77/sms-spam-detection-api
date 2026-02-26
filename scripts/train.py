from __future__ import annotations

from pathlib import Path
from typing import Iterable
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODEL_DIR / "sms_spam_model.joblib"


def download_file(url: str, dest: Path, timeout: int = 30) -> None:
    print(f"Downloading dataset from: {url}")
    with urlopen(url, timeout=timeout) as response, dest.open("wb") as f:
        f.write(response.read())


def read_dataset(path: Path, compression: str | None = None) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        compression=compression,
    )


def try_download(urls: Iterable[str], zip_path: Path, tsv_path: Path) -> Path:
    last_error: Exception | None = None
    for url in urls:
        try:
            if url.endswith(".zip"):
                download_file(url, zip_path)
                return zip_path
            download_file(url, tsv_path)
            return tsv_path
        except (URLError, OSError, TimeoutError) as exc:
            last_error = exc
            print(f"Download failed: {exc}")
            continue
    raise RuntimeError("All dataset download attempts failed") from last_error


def download_and_load() -> pd.DataFrame:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "smsspamcollection.zip"
    tsv_path = DATA_DIR / "smsspamcollection.tsv"
    extracted_path = DATA_DIR / "SMSSpamCollection"

    # Check if already extracted
    if extracted_path.exists():
        df = read_dataset(extracted_path)
        print(f"Loaded dataset from {extracted_path} with {len(df)} rows")
        return df

    if tsv_path.exists():
        df = read_dataset(tsv_path)
        print(f"Loaded dataset from {tsv_path} with {len(df)} rows")
        return df

    # Download if needed
    if not zip_path.exists():
        data_path = try_download(DATA_URLS, zip_path, tsv_path)
        if data_path.suffix != ".zip":
            df = read_dataset(data_path)
            print(f"Loaded dataset from {data_path} with {len(df)} rows")
            return df

    # Extract the specific file from ZIP
    print(f"Extracting dataset from {zip_path}")
    with ZipFile(zip_path, "r") as zf:
        zf.extract("SMSSpamCollection", DATA_DIR)
    
    df = read_dataset(extracted_path)
    print(f"Loaded dataset from {extracted_path} with {len(df)} rows")
    return df


def main() -> None:
    df = download_and_load()
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    report = classification_report(y_test, preds)
    print(report)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dump(pipeline, MODEL_PATH)
    dump(pipeline.named_steps["tfidf"], MODEL_DIR / "vectorizer.joblib")
    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
