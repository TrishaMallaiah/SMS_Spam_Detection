
import pandas as pd
import re


def load_dataset(file_path):

    df = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="latin-1"
    )

    df = df.dropna()
    df = df.drop_duplicates()

    df["label"] = df["label"].str.lower().str.strip()

    return df


def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", "", text)

    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text
