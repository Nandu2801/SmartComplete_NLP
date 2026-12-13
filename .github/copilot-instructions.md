# SmartComplete Project Instructions

- Keep application modules in `src/` and the workflow entry point in `main.py`.
- Keep source data, partitions, and vocabulary in `data/`; model artifacts in `models/`; tables and plots in `results/`; screenshots in `screenshots/`; and reports in `report/`.
- Implement unigram, bigram, trigram, linear interpolation, and Stupid Backoff directly with Python counters/dictionaries. Do not use a prebuilt language-model library.
- Split message records into deterministic 80/10/10 partitions with seed `42` before sentence segmentation to prevent document leakage. Learn vocabulary and n-gram counts from `data/train.txt` only; tune weights and alpha on validation data, not test data.
- Include `</s>` as a predicted token and exclude `<s>` from predicted-token counts.
- Ensure interpolation probability distributions sum to one, including sentence-initial contexts with fewer than three history tokens.
- Do not report perplexity for Stupid Backoff; its scores are unnormalized.
- Preserve reproducible commands in `README.md`. Run `python -m unittest discover -s tests -v` after code changes.
- Keep generated PDFs and their Markdown sources in `report/`.
