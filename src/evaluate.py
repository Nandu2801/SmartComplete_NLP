import math
from typing import Iterable, Sequence, Tuple



def perplexity(sentences: Iterable[Sequence[str]], probability_fn) -> float:
    log_probability = 0.0
    token_count = 0
    for sentence in sentences:
        words = list(sentence)
        for index in range(1, len(words)):
            probability = probability_fn(words, index)
            if probability <= 0:
                return float("inf")
            log_probability += math.log(probability)
            token_count += 1
    if token_count == 0:
        return float("inf")
    return math.exp(-log_probability / token_count)


def accuracy(sentences: Iterable[Sequence[str]], prediction_fn) -> Tuple[float, float]:
    top1 = 0
    top3 = 0
    total = 0
    for sentence in sentences:
        words = list(sentence)
        for index in range(1, len(words)):
            predictions = prediction_fn(words, index)
            actual = words[index]
            if not predictions:
                continue
            words_predicted = [word for word, _ in predictions]
            top1 += int(words_predicted[0] == actual)
            top3 += int(actual in words_predicted)
            total += 1
    if total == 0:
        return 0.0, 0.0
    return top1 / total, top3 / total
