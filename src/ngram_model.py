from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

from .preprocess import START


class NGramModel:
    def __init__(self, sentences: Iterable[Sequence[str]], vocabulary: set):
        self.vocabulary = set(vocabulary)
        self.unigram = Counter()
        self.bigram = Counter()
        self.bigram_context = Counter()
        self.trigram = Counter()
        self.trigram_context = Counter()

        for sentence in sentences:
            words = list(sentence)
            for index, word in enumerate(words):
                if word == START:
                    continue
                self.unigram[word] += 1
                if index >= 1:
                    previous = words[index - 1]
                    self.bigram[(previous, word)] += 1
                    self.bigram_context[previous] += 1
                if index >= 2:
                    context = (words[index - 2], words[index - 1])
                    self.trigram[(context, word)] += 1
                    self.trigram_context[context] += 1

        self.unigram_total = sum(self.unigram.values())
        self._candidate_words = sorted(self.vocabulary - {START})

    def unigram_probability(self, word: str) -> float:
        if self.unigram_total == 0:
            return 0.0
        return self.unigram[word] / self.unigram_total

    def bigram_probability(self, context: str, word: str) -> float:
        denominator = self.bigram_context[context]
        if denominator == 0:
            return 0.0
        return self.bigram[(context, word)] / denominator

    def trigram_probability(self, first: str, second: str, word: str) -> float:
        context = (first, second)
        denominator = self.trigram_context[context]
        if denominator == 0:
            return 0.0
        return self.trigram[(context, word)] / denominator

    @staticmethod
    def _rank(scores: Dict[str, float], candidates: Iterable[str]) -> List[Tuple[str, float]]:
        return sorted(((word, scores[word]) for word in set(candidates)),
                      key=lambda item: (-item[1], item[0]))

    def predict_unigram(self, context=None, top_k: int = 3) -> List[Tuple[str, float]]:
        """Return global frequency rankings; context keeps predictor APIs consistent."""
        _ = context
        scores = {word: self.unigram_probability(word) for word in self._candidate_words}
        return self._rank(scores, self._candidate_words)[:top_k]

    def predict_bigram(self, context, top_k: int = 3) -> List[Tuple[str, float]]:
        previous = context[-1] if isinstance(context, (list, tuple)) else context
        scores = {word: self.bigram_probability(previous, word) for word in self._candidate_words}
        ranked = self._rank(scores, self._candidate_words)
        if not any(score > 0 for _, score in ranked):
            return self.predict_unigram(top_k=top_k)
        return ranked[:top_k]

    def predict_trigram(self, context, top_k: int = 3) -> List[Tuple[str, float]]:
        if isinstance(context, (list, tuple)):
            parts = list(context)
        else:
            parts = str(context).split()
        if len(parts) < 2:
            return self.predict_bigram(parts[-1:] if parts else None, top_k)
        first, second = parts[-2], parts[-1]
        scores = {word: self.trigram_probability(first, second, word) for word in self._candidate_words}
        ranked = self._rank(scores, self._candidate_words)
        if not any(score > 0 for _, score in ranked):
            return self.predict_bigram(second, top_k)
        return ranked[:top_k]
