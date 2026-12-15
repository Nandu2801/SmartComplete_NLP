import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATASET_PATH = ROOT / "data" / "nlp_customer_support_classification.csv"
sys.path.insert(0, str(ROOT))

from src.preprocess import (build_vocabulary, read_documents,
                            replace_unknown, sentence_tokens, split_documents,
                            split_text_sentences, write_sentences)
from src.ngram_model import NGramModel
from src.interpolation import InterpolatedNGram
from src.backoff import StupidBackoff
from src.evaluate import perplexity, accuracy
from src.app import run_interactive, suggest


def prepare_data(csv_path: Path):
    documents = read_documents(str(csv_path))
    train_documents, validation_documents, test_documents = split_documents(
        documents, seed=42
    )

    def split_documents_to_sentences(document_group):
        return [
            sentence
            for document in document_group
            for sentence in split_text_sentences(document)
        ]

    raw_sentences = split_documents_to_sentences(documents)
    train_raw = split_documents_to_sentences(train_documents)
    validation_raw = split_documents_to_sentences(validation_documents)
    test_raw = split_documents_to_sentences(test_documents)

    train_sentences = [sentence_tokens(text) for text in train_raw]
    train_sentences = [sentence for sentence in train_sentences if sentence]
    vocabulary = build_vocabulary(train_sentences, min_frequency=2)

    def mapped(sentences):
        mapped_sentences = []
        for text in sentences:
            sentence = sentence_tokens(text)
            if sentence:
                mapped_sentences.append(replace_unknown(sentence, vocabulary))
        return mapped_sentences

    train = mapped(train_raw)
    validation = mapped(validation_raw)
    test = mapped(test_raw)

    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    write_sentences(data_dir / "corpus.txt", raw_sentences)
    write_sentences(data_dir / "train.txt", [" ".join(sentence) for sentence in train])
    write_sentences(data_dir / "validation.txt", [" ".join(sentence) for sentence in validation])
    write_sentences(data_dir / "test.txt", [" ".join(sentence) for sentence in test])
    (data_dir / "vocabulary.txt").write_text(
        "\n".join(sorted(vocabulary)), encoding="utf-8"
    )

    return train, validation, test, vocabulary


def transition_context_probability(model, interpolator, kind, weights):
    l1, l2, l3 = weights

    def fn(words, index):
        if kind == "unigram":
            return model.unigram_probability(words[index])
        if kind == "bigram":
            return model.bigram_probability(words[index - 1], words[index])
        if kind == "trigram":
            if index == 1:
                return model.bigram_probability(words[index - 1], words[index])
            return model.trigram_probability(
                words[index - 2], words[index - 1], words[index]
            )
        if kind == "interpolated_bigram":
            return interpolator.bigram_probability(
                words[index - 1], words[index], l1, l2
            )
        if kind == "interpolated_trigram":
            if index == 1:
                return interpolator.trigram_boundary_probability(
                    words[index - 1], words[index], l1, l2, l3
                )
            return interpolator.trigram_probability(
                words[index - 2], words[index - 1], words[index],
                l1, l2, l3
            )
        raise ValueError(kind)

    return fn


def prediction_fn(model, kind, weights, interpolator, alpha):
    l1, l2, l3 = weights
    if kind == "unigram":
        return lambda words, index: model.predict_unigram(
            words[:index], top_k=3
        )
    if kind == "bigram":
        return lambda words, index: model.predict_bigram(
            words[max(0, index - 1):index], top_k=3
        )
    if kind == "trigram":
        return lambda words, index: model.predict_trigram(
            words[max(0, index - 2):index], top_k=3
        )
    if kind == "interpolated_bigram":
        return lambda words, index: interpolator.predict_bigram(
            words[index - 1], l1, l2, top_k=3
        )
    if kind == "interpolated_trigram":
        return lambda words, index: (
            interpolator.predict_trigram(
                words[index - 2], words[index - 1], l1, l2, l3, top_k=3
            ) if index >= 2 else interpolator.predict_trigram_boundary(
                words[index - 1], l1, l2, l3, top_k=3
            )
        )
    if kind == "backoff":
        backoff = StupidBackoff(model, alpha)
        return lambda words, index: backoff.predict(
            words[max(0, index - 2):index], top_k=3
        )
    raise ValueError(kind)


def run(interactive: bool = False):
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Bundled customer-support dataset not found: {DATASET_PATH}"
        )
    train, validation, test, vocabulary = prepare_data(DATASET_PATH)
    model = NGramModel(train, vocabulary)
    interpolator = InterpolatedNGram(model)

    bigram_grid = [(0.1, 0.9), (0.3, 0.7), (0.5, 0.5)]
    trigram_grid = [(0.4, 0.3, 0.3), (0.2, 0.3, 0.5), (0.1, 0.2, 0.7)]

    weight_rows = []
    for lambda1, lambda2 in bigram_grid:
        fn = transition_context_probability(
            model, interpolator, "interpolated_bigram", (lambda1, lambda2, 0.0)
        )
        pp = perplexity(validation, fn)
        weight_rows.append({
            "model": "Interpolated Bigram",
            "lambda1": lambda1,
            "lambda2": lambda2,
            "lambda3": "",
            "validation_perplexity": pp,
        })
    for lambda1, lambda2, lambda3 in trigram_grid:
        fn = transition_context_probability(
            model, interpolator, "interpolated_trigram",
            (lambda1, lambda2, lambda3)
        )
        pp = perplexity(validation, fn)
        weight_rows.append({
            "model": "Interpolated Trigram",
            "lambda1": lambda1,
            "lambda2": lambda2,
            "lambda3": lambda3,
            "validation_perplexity": pp,
        })

    best_bigram = min(
        (row for row in weight_rows if row["model"] == "Interpolated Bigram"),
        key=lambda row: row["validation_perplexity"]
    )
    best_trigram = min(
        (row for row in weight_rows if row["model"] == "Interpolated Trigram"),
        key=lambda row: row["validation_perplexity"]
    )

    alpha_rows = []
    for alpha in (0.2, 0.4, 0.6):
        fn = prediction_fn(model, "backoff", (0, 0, 0), interpolator, alpha)
        top1, top3 = accuracy(validation, fn)
        alpha_rows.append({
            "alpha": alpha,
            "validation_top1_accuracy": top1,
            "validation_top3_accuracy": top3,
        })
    best_alpha_row = max(
        alpha_rows,
        key=lambda row: (row["validation_top3_accuracy"],
                         row["validation_top1_accuracy"], -row["alpha"])
    )

    bigram_weights = (best_bigram["lambda1"], best_bigram["lambda2"], 0.0)
    trigram_weights = (
        best_trigram["lambda1"], best_trigram["lambda2"], best_trigram["lambda3"]
    )
    best_alpha = best_alpha_row["alpha"]

    comparison = []
    model_specs = [
        ("Unigram", "unigram", (0.0, 0.0, 0.0)),
        ("Bigram", "bigram", (0.0, 0.0, 0.0)),
        ("Trigram", "trigram", (0.0, 0.0, 0.0)),
        ("Interpolated Bigram", "interpolated_bigram", bigram_weights),
        ("Interpolated Trigram", "interpolated_trigram", trigram_weights),
    ]
    for name, kind, weights in model_specs:
        pp_fn = transition_context_probability(model, interpolator, kind, weights)
        pred_fn = prediction_fn(model, kind, weights, interpolator, best_alpha)
        pp = perplexity(test, pp_fn)
        top1, top3 = accuracy(test, pred_fn)
        comparison.append({
            "Model": name,
            "Perplexity": pp,
            "Top-1 Accuracy": top1,
            "Top-3 Accuracy": top3,
        })
    pred_backoff = prediction_fn(model, "backoff", (0, 0, 0), interpolator, best_alpha)
    top1, top3 = accuracy(test, pred_backoff)
    comparison.append({
        "Model": "Stupid Backoff",
        "Perplexity": None,
        "Top-1 Accuracy": top1,
        "Top-3 Accuracy": top3,
    })

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "comparison_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Model", "Perplexity", "Top-1 Accuracy", "Top-3 Accuracy"])
        writer.writeheader()
        writer.writerows(comparison)
    with (results_dir / "weight_experiments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "lambda1", "lambda2", "lambda3", "validation_perplexity"])
        writer.writeheader()
        writer.writerows(weight_rows)
    with (results_dir / "alpha_experiments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["alpha", "validation_top1_accuracy", "validation_top3_accuracy"])
        writer.writeheader()
        writer.writerows(alpha_rows)

    comparison_md = ["| Model | Perplexity | Top-1 Accuracy | Top-3 Accuracy |",
                     "|---|---:|---:|---:|"]
    for row in comparison:
        pp = "N/A" if row["Perplexity"] is None else f"{row['Perplexity']:.4f}"
        comparison_md.append(
            f"| {row['Model']} | {pp} | {row['Top-1 Accuracy']:.4%} | {row['Top-3 Accuracy']:.4%} |"
        )
    (results_dir / "comparison_table.md").write_text("\n".join(comparison_md), encoding="utf-8")

    names = [row["Model"] for row in comparison]
    perplexities = [float("nan") if row["Perplexity"] is None else row["Perplexity"] for row in comparison]
    applicable = [(name, value) for name, value in zip(names, perplexities)
                  if value == value]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([name for name, _ in applicable],
           [value for _, value in applicable], color="steelblue")
    ax.set_title("Test-Set Perplexity by Applicable Model")
    ax.set_xlabel("Model")
    ax.set_ylabel("Perplexity")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(results_dir / "plots" / "perplexity_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(comparison))
    width = 0.35
    ax.bar([i - width / 2 for i in x],
           [row["Top-1 Accuracy"] for row in comparison],
           width, label="Top-1", color="darkorange")
    ax.bar([i + width / 2 for i in x],
           [row["Top-3 Accuracy"] for row in comparison],
           width, label="Top-3", color="seagreen")
    ax.set_xticks(list(x), names, rotation=20)
    ax.set_xlabel("Model")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Test-Set Next-Word Accuracy")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "plots" / "accuracy_comparison.png", dpi=150)
    plt.close(fig)

    (ROOT / "models").mkdir(parents=True, exist_ok=True)
    (ROOT / "models" / "vocabulary.json").write_text(
        json.dumps(sorted(vocabulary), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    counts = {
        "unigram": dict(model.unigram),
        "bigram": {f"{key[0]}|{key[1]}": value for key, value in model.bigram.items()},
        "trigram": {f"{key[0][0]}|{key[0][1]}|{key[1]}": value for key, value in model.trigram.items()},
    }
    (ROOT / "models" / "model_counts.json").write_text(
        json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ROOT / "models" / "best_interpolation_weights.json").write_text(
        json.dumps({
            "bigram": {"lambda1": bigram_weights[0], "lambda2": bigram_weights[1]},
            "trigram": {"lambda1": trigram_weights[0],
                        "lambda2": trigram_weights[1],
                        "lambda3": trigram_weights[2]},
        }, indent=2), encoding="utf-8"
    )
    (ROOT / "models" / "best_backoff_alpha.json").write_text(
        json.dumps({"alpha": best_alpha}, indent=2), encoding="utf-8"
    )

    backoff = StupidBackoff(model, best_alpha)
    examples = ["Please share your", "Your order id", "Your refund will be",
                "unknowncustomercontext"]
    print("\nSmartComplete demonstration")
    for text in examples:
        result = suggest(model, interpolator, backoff, text, trigram_weights)
        print(f"\nInput: {text}")
        print("Unknown words:", result["unknown"] or "none")
        print("Interpolation:", ", ".join(word for word, _ in result["interpolation"]))
        print("Stupid Backoff:", ", ".join(word for word, _ in result["backoff"]))

    print("\nTest-set comparison")
    print("\n".join(comparison_md))
    print(f"\nSelected trigram weights: {trigram_weights}")
    print(f"Selected bigram weights: {bigram_weights}")
    print(f"Selected backoff alpha: {best_alpha}")

    if interactive:
        run_interactive(model, interpolator, backoff, trigram_weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and run SmartComplete.")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="continue into a prompt for interactive next-word suggestions",
    )
    arguments = parser.parse_args()
    run(interactive=arguments.interactive)
