# SmartComplete: N-gram Language Modelling
## NLP Assignment 1

## 1. Dataset and Preprocessing

The implementation uses the supplied `nlp_customer_support_classification (1).csv` dataset: 800 customer-support message records in the `text` column. Records are split before sentence segmentation to prevent sentences from a single message crossing dataset partitions. With seed 42, there are 640 training, 80 validation, and 80 test records; sentence segmentation produces 782 training, 99 validation, and 99 test sentences.

Text is split at sentence-ending punctuation, lowercased, stripped of HTML and URLs, and whitespace-normalized. Each sentence receives `<s>` and `</s>` boundaries. The vocabulary uses only training text and a minimum frequency of 2; unseen validation/test words are mapped to `<UNK>`.

## 2. Models and Evaluation

The project implements unigram, bigram, trigram, interpolated bigram, interpolated trigram, and Stupid Backoff with dictionary/counter counts. MLE probabilities use observed next-word counts divided by context counts. Interpolated models combine unigram, bigram, and trigram evidence. Stupid Backoff uses the highest-order available n-gram and applies alpha scaling at each backoff level.

For sentence-initial predictions, only lower-order contexts are available to the interpolated trigram model. Its active bigram/unigram weights are renormalized so the initial-token distribution sums to one. `<s>` is a context, not a predicted word; `</s>` is counted as a prediction.

## 3. Hyperparameter Selection

### Bigram interpolation grid

| lambda1 | lambda2 | Validation perplexity |
|---:|---:|---:|
| 0.1 | 0.9 | 7.0157 |
| 0.3 | 0.7 | 8.0300 |
| 0.5 | 0.5 | 10.2137 |

### Trigram interpolation grid

| lambda1 | lambda2 | lambda3 | Validation perplexity |
|---:|---:|---:|---:|
| 0.4 | 0.3 | 0.3 | 7.3928 |
| 0.2 | 0.3 | 0.5 | 5.9938 |
| 0.1 | 0.2 | 0.7 | 5.7153 |

The selected settings were bigram `(0.1, 0.9)` and trigram `(0.1, 0.2, 0.7)`.

### Stupid Backoff alpha grid

| alpha | Validation Top-1 | Validation Top-3 |
|---:|---:|---:|
| 0.2 | 64.8675% | 74.5829% |
| 0.4 | 64.8675% | 74.5829% |
| 0.6 | 64.8675% | 74.5829% |

All three alpha values tied on validation accuracy. Alpha `0.2` was selected with the deterministic tie-breaker that prefers the smaller value.

## 4. Test Results

| Model | Perplexity | Top-1 Accuracy | Top-3 Accuracy |
|---|---:|---:|---:|
| Unigram | 177.1726 | 9.8020% | 17.3267% |
| Bigram | infinity | 52.3762% | 69.6040% |
| Trigram | infinity | 65.1485% | 75.2475% |
| Interpolated Bigram | 6.6228 | 52.2772% | 69.1089% |
| Interpolated Trigram | 5.3563 | 65.4455% | 75.6436% |
| Stupid Backoff | N/A | 65.1485% | 75.8416% |

The interpolated trigram has the lowest finite perplexity and best Top-1 accuracy. Stupid Backoff has the highest Top-3 accuracy by a small margin. The raw bigram and trigram perplexities are infinite because unseen test transitions receive zero MLE probability. The unigram has full support for this test vocabulary because rare training tokens are folded into `<UNK>`.

### Test-set plots

![Test-set perplexity by model](../results/plots/perplexity_comparison.png)

![Test-set Top-1 and Top-3 accuracy by model](../results/plots/accuracy_comparison.png)

## 5. Discussion

Interpolation substantially lowers perplexity compared with the unsmoothed bigram and trigram models. It prevents unseen transitions from receiving zero probability when unigram support exists. Trigram sparsity is visible in the infinite unsmoothed perplexity; lower-order evidence remains useful.

Changing alpha did not change validation Top-1 or Top-3 accuracy on this split. Lower perplexity aligned with stronger Top-1 results for the interpolated models, but did not guarantee the highest Top-3 accuracy: Stupid Backoff ranked slightly better in the test top three. The 800-record, product-specific support corpus has domain vocabulary and limited context coverage; a larger, more diverse corpus could improve rare-word and unseen-context behavior. Results are specific to this corpus and deterministic split.

Stupid Backoff scores are unnormalized, so perplexity is not reported. Unsmoothed MLE is a transparent baseline but is vulnerable to unseen contexts. Interpolated trigram is the strongest smoothed model overall here; Stupid Backoff is a strong alternative for Top-3 suggestions.

## 6. SmartComplete Demonstration

Run `python main.py --interactive` to enter partial sentences and see the top suggestions from both Linear Interpolation and Stupid Backoff. Enter `:q`, `quit`, or `exit` to stop. A non-interactive run also prints in-vocabulary and unknown-word demonstration cases.

## 7. Visual Evidence

The graphs below are generated from held-out test results.

![Test-set perplexity by model](../results/plots/perplexity_comparison.png)

![Test-set Top-1 and Top-3 accuracy by model](../results/plots/accuracy_comparison.png)

The following terminal evidence images show the SmartComplete context demo and interactive mode with unknown-word handling.

![SmartComplete context demonstration](../screenshots/SmartComplete_Context_Demo.png)

![SmartComplete interactive demonstration](../screenshots/SmartComplete_Interactive_Demo.png)
