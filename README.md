# SmartComplete: N-gram Language Modelling

SmartComplete predicts next words from customer-support messages using unigram, bigram, trigram, linear-interpolation, and Stupid Backoff models implemented from scratch.

## Folder Structure

```text
SmartComplete_NLP_Assignment1/
├── .github/copilot-instructions.md
├── .vscode/settings.json
├── data/                 # Corpus, 80/10/10 partitions, vocabulary
├── models/               # Counts and selected hyperparameters
├── report/               # Markdown sources and submission PDFs
├── results/plots/        # Comparison charts
├── screenshots/          # Optional app screenshots
├── src/                  # Preprocessing, models, evaluation, app
├── tests/                # Mathematical reference tests
├── export_reports.py     # Rebuild both PDFs
├── demo_smartcomplete.py # Print clean, repeatable demo cases
├── main.py               # Prepare, train, evaluate, demonstrate
├── TEAMMATE_RUN_GUIDE.md # Clone, install, run, and troubleshoot
├── prepare_and_verify.ps1 # Rebuild and audit the submission
└── requirements.txt
```

## Setup and Run

Open this directory as the VS Code workspace, then run in PowerShell:

```powershell
python -m pip install -r requirements.txt
python main.py
```

`main.py` reads the bundled customer-support CSV from `data/nlp_customer_support_classification.csv` and uses its English (`en`) records to meet the assignment's English/Hinglish corpus requirement. It creates the dataset partitions and training-only vocabulary, selects hyperparameters on validation data, evaluates once on test data, writes tables and plots, saves model artifacts, and prints suggestion examples. No external CSV in the parent directory is required.

To keep entering partial sentences and receive next-word suggestions from both systems, run:

```powershell
python main.py --interactive
```

Enter `:q`, `quit`, or `exit` to leave interactive mode.

For concise, repeatable demonstration output before capturing screenshots:

```powershell
python demo_smartcomplete.py
python demo_smartcomplete.py --section contexts
python demo_smartcomplete.py --section unknown
```

To run the focused assignment reference tests:

```powershell
python -m unittest discover -s tests -v
```

For teammate clone, install, run, and troubleshooting instructions, see [TEAMMATE_RUN_GUIDE.md](TEAMMATE_RUN_GUIDE.md).

For the complete reproducible build, test, PDF generation, and required-file audit:

```powershell
powershell -ExecutionPolicy Bypass -File .\prepare_and_verify.ps1
```

The script does not move or delete files. It lists unexpected root entries for manual review and warns when fewer than two visual evidence images are present.

## Reproducibility and Evaluation

- Message-record split: 80/10/10 with seed `42`; records are partitioned before sentence segmentation to prevent messages from crossing data splits.
- Vocabulary: derived from training sentences only, minimum frequency 2; unseen validation/test tokens map to `<UNK>`.
- Interpolation: choose weights by validation perplexity.
- Stupid Backoff: choose alpha using validation accuracy; perplexity is not reported because its scores are unnormalized.
- Perplexity counts `</s>` as a prediction and excludes `<s>`.

The assignment's reference corpus is covered by tests. The supplied corpus and generated partitions are under `data/`. The experiment tables, plots, selected parameters, and model counts are under `results/` and `models/`.

## Rebuild Submission PDFs

Install dependencies if needed, then from the project root run:

```powershell
python export_reports.py
```

This converts `report/numerical_solutions.md` and `report/SmartComplete_Final_Report.md` to their corresponding PDFs. The final report PDF embeds the generated graphs from `results/plots/`.

## Final Submission Contents

Include the source code, `data/`, `models/`, `results/`, both PDFs in `report/`, and the Markdown report sources. The current images in `screenshots/` are rendered console-output illustrations; capture actual application screenshots there if your instructor requires genuine screenshots.
