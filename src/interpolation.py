import math
from typing import List, Tuple


class InterpolatedNGram:
    def __init__(self, model):
        self.model = model

    @staticmethod
    def _validate_weights(*weights: float) -> None:
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("Interpolation weights must be finite and non-negative")
        if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Interpolation weights must sum to 1")

    def predict_bigram(self, previous: str, lambda1: float, lambda2: float,
                       top_k: int = 3) -> List[Tuple[str, float]]:
        self._validate_weights(lambda1, lambda2)
        scores = {}
        candidates = sorted(self.model.vocabulary - {"<s>"})
        for word in candidates:
            scores[word] = (
                lambda2 * self.model.bigram_probability(previous, word)
                + lambda1 * self.model.unigram_probability(word)
            )
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]

    def predict_trigram(self, first: str, second: str, lambda1: float,
                        lambda2: float, lambda3: float,
                        top_k: int = 3) -> List[Tuple[str, float]]:
        self._validate_weights(lambda1, lambda2, lambda3)
        scores = {}
        candidates = sorted(self.model.vocabulary - {"<s>"})
        for word in candidates:
            scores[word] = (
                lambda3 * self.model.trigram_probability(first, second, word)
                + lambda2 * self.model.bigram_probability(second, word)
                + lambda1 * self.model.unigram_probability(word)
            )
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]

    def bigram_probability(self, previous: str, word: str,
                           lambda1: float, lambda2: float) -> float:
        self._validate_weights(lambda1, lambda2)
        return (lambda2 * self.model.bigram_probability(previous, word)
                + lambda1 * self.model.unigram_probability(word))

    def trigram_probability(self, first: str, second: str, word: str,
                            lambda1: float, lambda2: float,
                            lambda3: float) -> float:
        self._validate_weights(lambda1, lambda2, lambda3)
        return (lambda3 * self.model.trigram_probability(first, second, word)
                + lambda2 * self.model.bigram_probability(second, word)
                + lambda1 * self.model.unigram_probability(word))

    def trigram_boundary_probability(
        self, previous: str, word: str, lambda1: float,
        lambda2: float, lambda3: float,
    ) -> float:
        self._validate_weights(lambda1, lambda2, lambda3)
        lower_order_mass = lambda1 + lambda2
        if lower_order_mass == 0:
            raise ValueError(
                "Trigram weights must assign positive mass to lower-order models "
                "for the first sentence token"
            )
        return (
            lambda2 * self.model.bigram_probability(previous, word)
            + lambda1 * self.model.unigram_probability(word)
        ) / lower_order_mass

    def predict_trigram_boundary(
        self, previous: str, lambda1: float,
        lambda2: float, lambda3: float, top_k: int = 3,
    ) -> List[Tuple[str, float]]:
        self._validate_weights(lambda1, lambda2, lambda3)
        candidates = sorted(self.model.vocabulary - {"<s>"})
        scores = {
            word: self.trigram_boundary_probability(
                previous, word, lambda1, lambda2, lambda3
            )
            for word in candidates
        }
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
