param(
    [string]$ProjectRoot = $PSScriptRoot
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
Set-Location -LiteralPath $ProjectRoot

Write-Host "=== SmartComplete Preparation and Verification ===" -ForegroundColor Cyan
Write-Host "Project: $ProjectRoot"

$directories = @(
    "data", "models", "report", "results", "results\plots",
    "screenshots", "src", "tests", ".vscode", ".github"
)
foreach ($directory in $directories) {
    New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot $directory) |
        Out-Null
}

$requiredSources = @(
    "main.py",
    "demo_smartcomplete.py",
    "export_reports.py",
    "README.md",
    "TEAMMATE_RUN_GUIDE.md",
    "requirements.txt",
    ".vscode\settings.json",
    ".github\copilot-instructions.md",
    "report\numerical_solutions.md",
    "report\SmartComplete_Final_Report.md"
)
$missingSources = @(
    $requiredSources | Where-Object {
        -not (Test-Path -LiteralPath (Join-Path $ProjectRoot $_) -PathType Leaf)
    }
)
if ($missingSources.Count -gt 0) {
    throw "Required project source files are missing: $($missingSources -join ', ')"
}

$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    throw "Python was not found on PATH. Install Python and the dependencies in requirements.txt."
}

Write-Host "`n--- Running full training and evaluation workflow ---" -ForegroundColor Cyan
& $python.Source main.py
if ($LASTEXITCODE -ne 0) {
    throw "Training/evaluation failed with exit code $LASTEXITCODE."
}

Write-Host "`n--- Running tests ---" -ForegroundColor Cyan
& $python.Source -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) {
    throw "Unit tests failed with exit code $LASTEXITCODE."
}

Write-Host "`n--- Building PDFs from Markdown ---" -ForegroundColor Cyan
& $python.Source export_reports.py
if ($LASTEXITCODE -ne 0) {
    throw "PDF generation failed with exit code $LASTEXITCODE."
}

$requiredFiles = @(
    "main.py", "demo_smartcomplete.py", "README.md", "TEAMMATE_RUN_GUIDE.md",
    "requirements.txt",
    "data\nlp_customer_support_classification.csv",
    "data\corpus.txt", "data\train.txt", "data\validation.txt",
    "data\test.txt", "data\vocabulary.txt",
    "src\preprocess.py", "src\ngram_model.py", "src\interpolation.py",
    "src\backoff.py", "src\evaluate.py", "src\app.py",
    "models\model_counts.json", "models\vocabulary.json",
    "models\best_interpolation_weights.json", "models\best_backoff_alpha.json",
    "results\comparison_table.csv", "results\comparison_table.md",
    "results\weight_experiments.csv", "results\alpha_experiments.csv",
    "results\plots\perplexity_comparison.png",
    "results\plots\accuracy_comparison.png",
    "screenshots\SmartComplete_Context_Demo.png",
    "screenshots\SmartComplete_Interactive_Demo.png",
    "report\numerical_solutions.pdf", "report\SmartComplete_Final_Report.pdf"
)

Write-Host "`n--- Required Files ---" -ForegroundColor Cyan
$missingFiles = @()
foreach ($relativePath in $requiredFiles) {
    $fullPath = Join-Path $ProjectRoot $relativePath
    if ((Test-Path -LiteralPath $fullPath -PathType Leaf) -and
        (Get-Item -LiteralPath $fullPath).Length -gt 0) {
        "{0,-52} [OK] {1,10} bytes" -f $relativePath, (Get-Item -LiteralPath $fullPath).Length
    }
    else {
        "{0,-52} [MISSING/EMPTY]" -f $relativePath
        $missingFiles += $relativePath
    }
}

Write-Host "`n--- Supporting Folders ---" -ForegroundColor Cyan
foreach ($relativePath in @("tests", "screenshots")) {
    $fullPath = Join-Path $ProjectRoot $relativePath
    $files = @(Get-ChildItem -LiteralPath $fullPath -Recurse -File -ErrorAction SilentlyContinue)
    "{0,-20} [PRESENT] {1} file(s)" -f $relativePath, $files.Count
}
$screenshots = @(
    Get-ChildItem -LiteralPath (Join-Path $ProjectRoot "screenshots") -File |
        Where-Object { $_.Extension -match "^\.(png|jpg|jpeg)$" }
)
if ($screenshots.Count -lt 2) {
    Write-Host "[ACTION NEEDED] Add at least two SmartComplete visual evidence images to screenshots\." -ForegroundColor Yellow
}

$allowedRootEntries = @(
    "data", "models", "report", "results", "screenshots", "src", "tests",
    ".vscode", ".github", "__pycache__", ".pytest_cache", ".git", ".gitignore",
    "main.py", "README.md", "requirements.txt", "export_reports.py",
    "demo_smartcomplete.py", "prepare_and_verify.ps1", "TEAMMATE_RUN_GUIDE.md"
)
$extraRootEntries = @(
    Get-ChildItem -LiteralPath $ProjectRoot -Force |
        Where-Object { $allowedRootEntries -notcontains $_.Name }
)
Write-Host "`n--- Extra Root Items (review manually; nothing is moved or deleted) ---" -ForegroundColor Cyan
if ($extraRootEntries.Count -eq 0) {
    Write-Host "None."
}
else {
    $extraRootEntries | ForEach-Object { Write-Host "[REVIEW] $($_.Name)" -ForegroundColor Yellow }
}

if ($missingFiles.Count -gt 0) {
    throw "Verification failed: $($missingFiles.Count) required file(s) are missing or empty."
}

Write-Host "`nVerification passed: all required files are present and non-empty." -ForegroundColor Green
