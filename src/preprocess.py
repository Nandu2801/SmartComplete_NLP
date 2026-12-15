import html
import re
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import pandas as pd

START = "<s>"
END = "</s>"
UNK = "<UNK>"
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def clean_text(text: str) -> str:
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.lower()
    text = re.sub(r"\.", " ", text)
    text = re.sub(r"[^a-z0-9$%-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    cleaned = clean_text(text)
    return cleaned.split() if cleaned else []


def sentence_tokens(text: str) -> List[str]:
    words = tokenize(text)
    if not words:
        return []
    return [START] + words + [END]


def split_text_sentences(text: str) -> List[str]:
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    parts = SENTENCE_BOUNDARY.split(text)
    return [sentence for part in parts if (sentence := clean_text(part))]


def read_documents(csv_path: str, language: str = "en") -> List[str]:
    frame = pd.read_csv(csv_path)
    if "text" not in frame.columns:
        raise ValueError("CSV must contain a 'text' column")
    if "language" not in frame.columns:
        raise ValueError("CSV must contain a 'language' column")
    language_code = language.strip().lower()
    frame = frame[
        frame["language"].fillna("").astype(str).str.strip().str.lower()
        == language_code
    ]
    documents = [
        str(value).strip()
        for value in frame["text"].tolist()
        if pd.notna(value) and str(value).strip()
    ]
    if not documents:
        raise ValueError(f"CSV contains no non-empty documents for language '{language_code}'")
    return documents


def read_corpus(csv_path: str) -> List[str]:
    return [
        sentence
        for document in read_documents(csv_path)
        for sentence in split_text_sentences(document)
    ]


def build_vocabulary(sentences: Iterable[Sequence[str]], min_frequency: int = 2) -> set:
    counts = {}
    for sentence in sentences:
        for word in sentence:
            if word not in (START, END):
                counts[word] = counts.get(word, 0) + 1
    vocabulary = {word for word, count in counts.items() if count >= min_frequency}
    vocabulary.update({UNK, END})
    return vocabulary


def replace_unknown(sentence: Sequence[str], vocabulary: set) -> List[str]:
    return [word if word in vocabulary or word in (START, END) else UNK for word in sentence]


def split_documents(
    documents: Sequence[str], seed: int = 42
) -> Tuple[List[str], List[str], List[str]]:
    import random

    shuffled = list(documents)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    train_end = int(n * 0.80)
    validation_end = int(n * 0.90)
    return shuffled[:train_end], shuffled[train_end:validation_end], shuffled[validation_end:]


def write_sentences(path: str, sentences: Iterable[str]) -> None:
    Path(path).write_text("\n".join(sentences) + ("\n" if sentences else ""), encoding="utf-8")
