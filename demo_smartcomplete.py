import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

from src.app import suggest
from src.backoff import StupidBackoff
from src.interpolation import InterpolatedNGram
from src.ngram_model import NGramModel


ROOT = Path(__file__).resolve().parent


def load_predictor():
    train_path = ROOT / "data" / "train.txt"
    vocabulary_path = ROOT / "models" / "vocabulary.json"
    weights_path = ROOT / "models" / "best_interpolation_weights.json"
    alpha_path = ROOT / "models" / "best_backoff_alpha.json"
    required = (train_path, vocabulary_path, weights_path, alpha_path)
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Run main.py first to generate predictor artifacts; missing: "
            + ", ".join(str(path) for path in missing)
        )

    training = [
        line.split()
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    vocabulary = set(json.loads(vocabulary_path.read_text(encoding="utf-8")))
    weights: Dict[str, Dict[str, float]] = json.loads(
        weights_path.read_text(encoding="utf-8")
    )
    alpha_data = json.loads(alpha_path.read_text(encoding="utf-8"))
    model = NGramModel(training, vocabulary)
    interpolator = InterpolatedNGram(model)
    backoff = StupidBackoff(model, float(alpha_data["alpha"]))
    trigram = weights["trigram"]
    selected_weights: Tuple[float, float, float] = (
        float(trigram["lambda1"]),
        float(trigram["lambda2"]),
        float(trigram["lambda3"]),
    )
    return model, interpolator, backoff, selected_weights


def print_case(model, interpolator, backoff, weights, label: str, text: str) -> None:
    result = suggest(model, interpolator, backoff, text, weights)
    print(f"\n{label}")
    print(f"Input: {text or '[empty context]'}")
    print(f"Normalized context: {' '.join(result['context']) or '[none]'}")
    if result["unknown"]:
        print("Unknown words mapped to <UNK>: " + ", ".join(result["unknown"]))
    else:
        print("Unknown words: none")
    print(
        "Linear Interpolation: "
        + ", ".join(word for word, _ in result["interpolation"])
    )
    print(
        "Stupid Backoff: "
        + ", ".join(word for word, _ in result["backoff"])
    )


def run(section: str) -> None:
    model, interpolator, backoff, weights = load_predictor()
    print("SmartComplete - Customer Support Next-Word Predictor")
    print(f"Vocabulary size: {len(model.vocabulary):,}")
    print(f"Selected trigram weights: {weights}")
    print(f"Selected Stupid Backoff alpha: {backoff.alpha}")

    if section in ("all", "startup"):
        print_case(
            model, interpolator, backoff, weights,
            "Startup / in-vocabulary trigram context", "fastest delivery",
        )
    if section in ("all", "contexts"):
        print_case(
            model, interpolator, backoff, weights,
            "Two-word history (trigram context)", "fastest delivery",
        )
        print_case(
            model, interpolator, backoff, weights,
            "One-word history (bigram context)", "fastest",
        )
        print_case(
            model, interpolator, backoff, weights,
            "No history (unigram fallback)", "",
        )
    if section in ("all", "unknown"):
        print_case(
            model, interpolator, backoff, weights,
            "Unseen phrase / unknown-word handling", "zzqv unobtainium",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Print clear SmartComplete examples for demonstration."
    )
    parser.add_argument(
        "--section",
        choices=("all", "startup", "contexts", "unknown"),
        default="all",
        help="choose which demonstration block to print",
    )
    run(parser.parse_args().section)
