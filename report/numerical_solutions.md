# **Numerical Solutions — SmartComplete NLP Assignment**

## **Student Details**

| **Field** | **Details** |
|---|---|
| **Student Name** | Nagireddy Nandu Srinivasa Hariharan |
| **Student ID / Group** | 2025AC05410 / Group 121 |
| **Submission Date** | 16 December 2026 |
| **Group Members** | Atish Satish Gosavi, Rushikesh Dilip Surwase, Geetha Sambhavi Bodapati, Nagireddy N Srinivasa Hariharan, Ashvinkumar Shivabhai Patel |

## Q1. N-gram Counts and MLE

### Normalized training sentences

```text
<s> please share your order id </s>
<s> please share your phone number </s>
<s> your order id is shipped </s>
<s> share your order id again </s>
```

`<s>` is a context only; it is not a predicted word. `</s>` is a predicted word. Thus there are 24 predicted tokens across the four sentences.

### Unigram counts

| Word | Count | Probability |
|---|---:|---:|
| please | 2 | 2/24 = 0.0833 |
| share | 3 | 3/24 = 0.1250 |
| your | 4 | 4/24 = 0.1667 |
| order | 3 | 3/24 = 0.1250 |
| id | 3 | 3/24 = 0.1250 |
| phone | 1 | 1/24 = 0.0417 |
| number | 1 | 1/24 = 0.0417 |
| is | 1 | 1/24 = 0.0417 |
| shipped | 1 | 1/24 = 0.0417 |
| again | 1 | 1/24 = 0.0417 |
| `</s>` | 4 | 4/24 = 0.1667 |
| **Total** | **24** | **1.0000** |

### Bigram counts

| Context | Next word | Count |
|---|---|---:|
| `<s>` | please | 2 |
| `<s>` | your | 1 |
| `<s>` | share | 1 |
| please | share | 2 |
| share | your | 3 |
| your | order | 3 |
| your | phone | 1 |
| order | id | 3 |
| order | `</s>` | **0** |
| id | `</s>` | 1 |
| id | is | 1 |
| id | again | 1 |
| is | shipped | 1 |
| shipped | `</s>` | 1 |
| phone | number | 1 |
| number | `</s>` | 1 |
| again | `</s>` | 1 |

The context counts are `C(<s>)=4`, `C(please)=2`, `C(share)=3`, `C(your)=4`, `C(order)=3`, and `C(id)=3`; each of `phone`, `number`, `is`, `shipped`, and `again` occurs once as a context. The predicted bigram counts sum to 24.

The assignment's printed bigram table has two count errors: it gives `C(share,your)=2`, but the corpus contains this transition three times; and it gives `C(order,</s>)=1`, but all three occurrences of `order` are followed by `id`, so that count is zero.

### Trigram counts

| Trigram | Count |
|---|---:|
| `<s>, please, share` | 2 |
| `<s>, your, order` | 1 |
| `<s>, share, your` | 1 |
| `please, share, your` | 2 |
| `share, your, order` | 2 |
| `share, your, phone` | 1 |
| `your, order, id` | 3 |
| `order, id, </s>` | 1 |
| `order, id, is` | 1 |
| `order, id, again` | 1 |
| `your, phone, number` | 1 |
| `phone, number, </s>` | 1 |
| `id, is, shipped` | 1 |
| `is, shipped, </s>` | 1 |
| `id, again, </s>` | 1 |

### MLE calculations

For an n-gram context `h`, `P(w|h) = C(h,w) / C(h)`.

1. `P(order|your) = C(your,order)/C(your) = 3/4 = 0.75`.
2. `P(id|order) = C(order,id)/C(order) = 3/3 = 1.00`.
3. `P(order|share,your) = C(share,your,order)/C(share,your) = 2/3 ≈ 0.6667`.
4. `P(id|your) = C(your,id)/C(your) = 0/4 = 0`.

MLE assigns zero probability to an unseen n-gram. A single unseen transition makes the whole sentence probability zero and its unsmoothed perplexity infinite.

## Q2. Linear Interpolation

Use `lambda1=0.2`, `lambda2=0.3`, and `lambda3=0.5`, with the weights summing to one:

`P(w|u,v) = lambda3*P_MLE(w|u,v) + lambda2*P_MLE(w|v) + lambda1*P_MLE(w)`.

For `order`, the components are `2/3`, `3/4`, and `3/24`:

`P(order|share,your) = 0.5*(2/3) + 0.3*(3/4) + 0.2*(3/24)`

`= 0.3333 + 0.2250 + 0.0250 = 0.5833`.

For `id`, the trigram and bigram components are zero; the unigram component is `3/24`:

`P(id|share,your) = 0.5*0 + 0.3*0 + 0.2*(3/24) = 0.0250`.

The lower-order terms retain probability for events missing at higher orders. Select weights on validation data; using training data encourages overfitting, and selecting on test data invalidates the final estimate.

## Q3. Stupid Backoff

With `alpha=0.4`, use the highest-order observed n-gram; multiply by alpha at each backoff level.

- `S(order|share,your) = 2/3 = 0.6667`, because the trigram is observed twice out of three contexts.
- `S(phone|share,your) = 1/3 = 0.3333`, because the trigram is observed once out of the three contexts.
- `S(id|share,your) = 0.4^2*(3/24) = 0.16*0.125 = 0.0200`, because neither the trigram nor `(your,id)` bigram is observed.

The assignment's example labels `(share,your,phone)` unseen and gives `0.1000`; this conflicts with its own training corpus, which contains that trigram once. `0.1000` would be the score only if the trigram were absent: `0.4*P(phone|your) = 0.4*(1/4)`.

Stupid Backoff produces ranking scores, not a normalized probability distribution, so its scores do not have to sum to one and it is not assigned perplexity.

## Q4. Perplexity

For the test sentence `<s> please share your id </s>`, there are five predicted tokens: `please`, `share`, `your`, `id`, and `</s>`.

### Unsmoothed bigram calculation

| Transition | Probability |
|---|---:|
| `P(please|<s>)` | 2/4 = 0.5000 |
| `P(share|please)` | 2/2 = 1.0000 |
| `P(your|share)` | 3/3 = 1.0000 |
| `P(id|your)` | 0/4 = 0 |
| `P(</s>|id)` | 1/3 = 0.3333 |

Sentence probability: `0.5*1*1*0*(1/3) = 0`. Therefore `PP = 0^(-1/5) = infinity`.

### Interpolated bigram calculation

For `lambda=0.7`, `P(w|v)=0.7*P_MLE(w|v)+0.3*P_MLE(w)`.

| Transition | Calculation | Probability |
|---|---|---:|
| `P(please|<s>)` | `0.7*(2/4)+0.3*(2/24)` | 0.3750 |
| `P(share|please)` | `0.7*(2/2)+0.3*(3/24)` | 0.7375 |
| `P(your|share)` | `0.7*(3/3)+0.3*(4/24)` | 0.7500 |
| `P(id|your)` | `0.7*(0/4)+0.3*(3/24)` | 0.0375 |
| `P(</s>|id)` | `0.7*(1/3)+0.3*(4/24)` | 0.2833 |

Sentence probability:

`0.3750*0.7375*0.7500*0.0375*0.2833 ≈ 0.0022038574`.

`PP = (0.0022038574)^(-1/5) ≈ 3.3991`.

An unseen bigram makes unsmoothed sentence probability zero and perplexity infinite. Interpolation retains unigram probability for this transition. Lower perplexity often indicates a stronger language model, but it does not guarantee higher exact next-word accuracy: the metrics measure probability calibration and ranked exact matches, respectively.
