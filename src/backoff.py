import math
from typing import List, Tuple


class StupidBackoff:
    def __init__(self, model, alpha: float = 0.4):
        if not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("Stupid Backoff alpha must be between 0 and 1")
        self.model = model
        self.alpha = alpha

    def score(self, first: str, second: str, word: str) -> float:
        trigram_count = self.model.trigram[((first, second), word)]
        if trigram_count > 0:
            return self.model.trigram_probability(first, second, word)
        bigram_count = self.model.bigram[(second, word)]
        if bigram_count > 0:
            return self.alpha * self.model.bigram_probability(second, word)
        return self.alpha ** 2 * self.model.unigram_probability(word)

    def predict(self, context, top_k: int = 3) -> List[Tuple[str, float]]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if isinstance(context, (list, tuple)):
            parts = list(context)
        else:
            parts = str(context).split()
        if len(parts) >= 2:
            first, second = parts[-2], parts[-1]
        elif len(parts) == 1:
            return self.model.predict_bigram(parts[-1], top_k)
        else:
            return self.model.predict_unigram(top_k=top_k)
        candidates = sorted(self.model.vocabulary - {"<s>"})
        scores = {word: self.score(first, second, word) for word in candidates}
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
