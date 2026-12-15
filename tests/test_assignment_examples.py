import unittest

from main import DATASET_PATH
from src.app import run_interactive, suggest
from src.evaluate import perplexity
from src.interpolation import InterpolatedNGram
from src.ngram_model import NGramModel
from src.backoff import StupidBackoff
from src.preprocess import (
    read_documents,
    sentence_tokens,
    split_documents,
    split_text_sentences,
)


def small_model():
    corpus = [
        "Please share your order id.",
        "Please share your phone number.",
        "Your order id is shipped.",
        "Share your order id again.",
    ]
    sentences = [sentence_tokens(text) for text in corpus]
    vocabulary = {"please", "share", "your", "order", "id", "phone",
                  "number", "is", "shipped", "again", "</s>", "<UNK>"}
    return NGramModel(sentences, vocabulary)


class AssignmentExampleTests(unittest.TestCase):
    def test_bundled_dataset_is_available_and_reads_english_records(self):
        self.assertTrue(DATASET_PATH.is_file())
        self.assertEqual(len(read_documents(str(DATASET_PATH))), 391)

    def test_mle_probabilities(self):
        model = small_model()
        self.assertAlmostEqual(model.bigram_probability("your", "order"), 0.75)
        self.assertAlmostEqual(model.bigram_probability("order", "id"), 1.00)
        self.assertEqual(model.bigram[("share", "your")], 3)
        self.assertEqual(model.bigram[("order", "</s>")], 0)
        self.assertAlmostEqual(
            model.trigram_probability("share", "your", "order"), 2 / 3
        )

    def test_interpolation_probabilities(self):
        model = small_model()
        interpolator = InterpolatedNGram(model)
        order = interpolator.trigram_probability(
            "share", "your", "order", 0.2, 0.3, 0.5
        )
        id_probability = interpolator.trigram_probability(
            "share", "your", "id", 0.2, 0.3, 0.5
        )
        self.assertAlmostEqual(order, 0.5833333333)
        self.assertAlmostEqual(id_probability, 0.025)

    def test_interpolation_distributions_are_normalized(self):
        model = small_model()
        interpolator = InterpolatedNGram(model)
        candidates = model.vocabulary - {"<s>"}
        bigram_mass = sum(
            interpolator.bigram_probability("<s>", word, 0.2, 0.8)
            for word in candidates
        )
        trigram_mass = sum(
            interpolator.trigram_probability("share", "your", word, 0.2, 0.3, 0.5)
            for word in candidates
        )
        boundary_mass = sum(
            interpolator.trigram_boundary_probability(
                "<s>", word, 0.1, 0.2, 0.7
            )
            for word in candidates
        )
        self.assertAlmostEqual(bigram_mass, 1.0)
        self.assertAlmostEqual(trigram_mass, 1.0)
        self.assertAlmostEqual(boundary_mass, 1.0)
        with self.assertRaises(ValueError):
            interpolator.predict_trigram("share", "your", 0.1, 0.2, 0.2)

    def test_stupid_backoff_scores(self):
        model = small_model()
        backoff = StupidBackoff(model, 0.4)
        self.assertAlmostEqual(backoff.score("share", "your", "order"), 2 / 3)
        # This trigram is present in the corpus, so MLE takes precedence.
        self.assertAlmostEqual(backoff.score("share", "your", "phone"), 1 / 3)
        self.assertAlmostEqual(backoff.score("share", "your", "id"), 0.020)

    def test_backoff_uses_bigram_for_single_history_token(self):
        model = small_model()
        backoff = StupidBackoff(model, 0.4)
        self.assertEqual(backoff.predict(["<s>"]), model.predict_bigram(["<s>"]))

    def test_suggest_maps_unknown_words_and_returns_both_models(self):
        model = small_model()
        result = suggest(
            model, InterpolatedNGram(model), StupidBackoff(model, 0.4),
            "unknown phrase", (0.2, 0.3, 0.5),
        )
        self.assertEqual(result["unknown"], ["unknown", "phrase"])
        self.assertEqual(result["context"], ["<UNK>", "<UNK>"])
        self.assertEqual(len(result["interpolation"]), 3)
        self.assertEqual(len(result["backoff"]), 3)

    def test_interactive_mode_accepts_input_and_quits(self):
        model = small_model()
        inputs = iter(["Please share your", ":q"])
        output = []
        run_interactive(
            model, InterpolatedNGram(model), StupidBackoff(model, 0.4),
            (0.2, 0.3, 0.5),
            input_fn=lambda _: next(inputs),
            output_fn=output.append,
        )
        self.assertTrue(any(line.startswith("Linear interpolation:") for line in output))
        self.assertTrue(any(line.startswith("Stupid Backoff:") for line in output))

    def test_message_split_and_sentence_split(self):
        train, validation, test = split_documents([f"record-{i}" for i in range(10)])
        self.assertEqual((len(train), len(validation), len(test)), (8, 1, 1))
        self.assertEqual(split_text_sentences("First request. Second request?"),
                         ["first request", "second request"])

    def test_perplexity_counts_end_but_not_start(self):
        observed_predictions = []

        def fixed_probability(words, index):
            observed_predictions.append(words[index])
            return 0.5

        result = perplexity([["<s>", "token", "</s>"]], fixed_probability)
        self.assertEqual(observed_predictions, ["token", "</s>"])
        self.assertAlmostEqual(result, 2.0)


if __name__ == "__main__":
    unittest.main()
