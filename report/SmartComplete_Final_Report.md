# SmartComplete: N-gram Language Modelling
## NLP Assignment 1

## 1. Dataset and Preprocessing

The implementation uses the bundled `data/nlp_customer_support_classification.csv` file. The source has 800 customer-support messages in multiple languages; only its 391 English (`en`) records are used to meet the assignment's English/Hinglish corpus requirement. These records are split before sentence segmentation to prevent sentences from one message crossing partitions. With seed 42, there are 312 training, 39 validation, and 40 test records; sentence segmentation produces 388 training, 48 validation, and 53 test sentences.

Text is split at sentence-ending punctuation, lowercased, stripped of HTML and URLs, and whitespace-normalized. Each sentence receives `<s>` and `</s>` boundaries. The vocabulary uses only training text and a minimum frequency of 2; unseen validation/test words are mapped to `<UNK>`.

## 2. Models and Evaluation

The project implements unigram, bigram, trigram, interpolated bigram, interpolated trigram, and Stupid Backoff with dictionary/counter counts. MLE probabilities use observed next-word counts divided by context counts. Interpolated models combine unigram, bigram, and trigram evidence. Stupid Backoff uses the highest-order available n-gram and applies alpha scaling at each backoff level.

For sentence-initial predictions, only lower-order contexts are available to the interpolated trigram model. Its active bigram/unigram weights are renormalized so the initial-token distribution sums to one. `<s>` is a context, not a predicted word; `</s>` is counted as a prediction.

## 3. Hyperparameter Selection

### Bigram interpolation grid

| lambda1 | lambda2 | Validation perplexity |
|---:|---:|---:|
| 0.1 | 0.9 | 6.1801 |
| 0.3 | 0.7 | 7.1738 |
| 0.5 | 0.5 | 9.1866 |

### Trigram interpolation grid

| lambda1 | lambda2 | lambda3 | Validation perplexity |
|---:|---:|---:|---:|
| 0.4 | 0.3 | 0.3 | 6.4293 |
| 0.2 | 0.3 | 0.5 | 5.1546 |
| 0.1 | 0.2 | 0.7 | 4.8809 |

The selected settings were bigram `(0.1, 0.9)` and trigram `(0.1, 0.2, 0.7)`.

### Stupid Backoff alpha grid

| alpha | Validation Top-1 | Validation Top-3 |
|---:|---:|---:|
| 0.2 | 66.3306% | 78.2258% |
| 0.4 | 66.3306% | 77.8226% |
| 0.6 | 66.3306% | 77.4194% |

Alpha `0.2` was selected because it achieved the best validation Top-3 accuracy; all three values tied on Top-1 accuracy.

## 4. Test Results

| Model | Perplexity | Top-1 Accuracy | Top-3 Accuracy |
|---|---:|---:|---:|
| Unigram | 142.4361 | 10.3113% | 18.6770% |
| Bigram | infinity | 52.7237% | 69.8444% |
| Trigram | infinity | 63.2296% | 75.4864% |
| Interpolated Bigram | 6.4687 | 52.7237% | 69.2607% |
| Interpolated Trigram | 5.4803 | 63.6187% | 76.6537% |
| Stupid Backoff | N/A | 63.2296% | 76.4591% |

The interpolated trigram has the lowest finite perplexity and the best Top-1 and Top-3 accuracy in this run. The raw bigram and trigram perplexities are infinite because unseen test transitions receive zero MLE probability. The unigram has full support for this test vocabulary because rare training tokens are folded into `<UNK>`.

### Test-set plots

![Test-set perplexity by model](../results/plots/perplexity_comparison.png)

![Test-set Top-1 and Top-3 accuracy by model](../results/plots/accuracy_comparison.png)

## 5. Discussion

Interpolation substantially lowers perplexity compared with the unsmoothed bigram and trigram models. It prevents unseen transitions from receiving zero probability when unigram support exists. Trigram sparsity is visible in the infinite unsmoothed perplexity; lower-order evidence remains useful.

Changing alpha did not change validation Top-1 accuracy on this split; alpha `0.2` achieved the best validation Top-3 accuracy. The interpolated trigram performed best on the reported test perplexity and both accuracy metrics. The 391-record, product-specific English subset has domain vocabulary and limited context coverage; a larger, more diverse English corpus could improve rare-word and unseen-context behavior. Results are specific to this corpus and deterministic split.

Stupid Backoff scores are unnormalized, so perplexity is not reported. Unsmoothed MLE is a transparent baseline but is vulnerable to unseen contexts. Interpolated trigram is the strongest smoothed model overall here; Stupid Backoff is a strong alternative for Top-3 suggestions.

## 6. SmartComplete Demonstration

Run `python main.py --interactive` to enter partial sentences and see the top suggestions from both Linear Interpolation and Stupid Backoff. Enter `:q`, `quit`, or `exit` to stop. A non-interactive run also prints in-vocabulary and unknown-word demonstration cases.

## 7. Visual Evidence

The graphs below are generated from held-out test results.

![Test-set perplexity by model](../results/plots/perplexity_comparison.png)

![Test-set Top-1 and Top-3 accuracy by model](../results/plots/accuracy_comparison.png)

The following rendered CLI-output illustrations show the SmartComplete context demo and interactive mode with unknown-word handling.

![SmartComplete context demonstration](../screenshots/SmartComplete_Context_Demo.png)

![SmartComplete interactive demonstration](../screenshots/SmartComplete_Interactive_Demo.png)
