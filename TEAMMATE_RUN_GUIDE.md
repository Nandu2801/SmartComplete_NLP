# SmartComplete Teammate Setup Guide

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer
- Git

The project includes its customer-support CSV at `data/nlp_customer_support_classification.csv`. You do not need a separate CSV file beside the project folder.

## Clone and install

```powershell
git clone https://github.com/Nandu2801/SmartComplete_NLP.git
cd SmartComplete_NLP
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run SmartComplete

From the project root (the directory containing `main.py`), start interactive next-word suggestions:

```powershell
python main.py --interactive
```

Type an incomplete sentence to see suggestions from Linear Interpolation and Stupid Backoff. Enter `:q`, `quit`, or `exit` to stop.

To run training, evaluation, and the non-interactive examples:

```powershell
python main.py
```

The program uses only the dataset rows marked English (`en`), then splits messages into training, validation, and testing sets. It writes the resulting splits, vocabulary, selected model settings, test comparison table, and plots into `data/`, `models/`, and `results/`.

## Run tests and rebuild report PDFs

```powershell
python -m unittest discover -s tests -v
python export_reports.py
```

For the full preparation, training, test, PDF generation, and required-file audit on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\prepare_and_verify.ps1
```

## Troubleshooting

- **Dataset `FileNotFoundError`:** run commands from the cloned project root and confirm `data/nlp_customer_support_classification.csv` exists. Do not copy a CSV into the parent directory; the application expects the bundled path.
- **`ModuleNotFoundError`:** activate the project's virtual environment and run `python -m pip install -r requirements.txt`.
- **PowerShell blocks venv activation:** use `python -m pip ...` with the environment's Python, or activate using the shell-specific instructions for your system.
- **Predictions differ from assignment examples:** the examples are illustrative; predictions depend on the bundled English corpus and validation-selected settings.

## Submission files

- `report/numerical_solutions.pdf` and `.md`: reference-corpus numerical answers
- `report/SmartComplete_Final_Report.pdf` and `.md`: method, validation choices, test results, and discussion
- `results/comparison_table.csv` and `.md`: test comparison metrics
- `results/plots/`: perplexity and accuracy charts
- `src/`, `main.py`: from-scratch model implementation and application
