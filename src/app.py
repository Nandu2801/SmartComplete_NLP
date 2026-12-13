from typing import Callable, List, Tuple, TypedDict

from .backoff import StupidBackoff
from .interpolation import InterpolatedNGram
from .ngram_model import NGramModel
from .preprocess import START, UNK, sentence_tokens


Prediction = List[Tuple[str, float]]


class SuggestionResult(TypedDict):
    normalized: List[str]
    unknown: List[str]
    context: List[str]
    interpolation: Prediction
    backoff: Prediction


def suggest(
    model: NGramModel,
    interpolator: InterpolatedNGram,
    backoff: StupidBackoff,
    text: str,
    weights: Tuple[float, float, float],
    top_k: int = 3,
) -> SuggestionResult:
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    tokens = sentence_tokens(text)
    if not tokens:
        tokens = [START]
    else:
        tokens = [START] + tokens[1:-1]

    unknown = [
        token for token in tokens
        if token not in model.vocabulary and token != START
    ]
    normalized = [token if token in model.vocabulary or token == START else UNK for token in tokens]
    context = normalized[1:] if normalized and normalized[0] == START else normalized

    lambda1, lambda2, lambda3 = weights
    if len(context) >= 2:
        interpolation = interpolator.predict_trigram(
            context[-2], context[-1], lambda1, lambda2, lambda3, top_k
        )
    elif len(context) == 1:
        interpolation = interpolator.predict_trigram_boundary(
            context[-1], lambda1, lambda2, lambda3, top_k
        )
    else:
        interpolation = model.predict_unigram(top_k=top_k)

    backoff_predictions = backoff.predict(context, top_k)
    return {
        "normalized": normalized,
        "unknown": unknown,
        "context": context,
        "interpolation": interpolation,
        "backoff": backoff_predictions,
    }


def run_interactive(
    model: NGramModel,
    interpolator: InterpolatedNGram,
    backoff: StupidBackoff,
    weights: Tuple[float, float, float],
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    output_fn("SmartComplete interactive mode. Enter :q, quit, or exit to stop.")
    while True:
        try:
            text = input_fn("Complete this sentence: ")
        except EOFError:
            output_fn("")
            return
        if text.strip().lower() in {":q", "quit", "exit"}:
            return
        result = suggest(model, interpolator, backoff, text, weights)
        if result["unknown"]:
            output_fn("Unknown words mapped to <UNK>: " + ", ".join(result["unknown"]))
        output_fn(
            "Linear interpolation: "
            + ", ".join(word for word, _ in result["interpolation"])
        )
        output_fn(
            "Stupid Backoff: "
            + ", ".join(word for word, _ in result["backoff"])
        )
