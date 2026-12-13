param(
    [string]$ProjectRoot = "C:\Users\Nagireddy Nandu\OneDrive\Documents\Desktop\Mtech\SmartComplete_NLP_Assignment1",
    [string]$GitHubUser = "Nandu2801",
    [string]$RepoName = "SmartComplete_NLP",
    [string]$Branch = "main"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $ProjectRoot -PathType Container)) {
    Write-Error "Project directory not found: $ProjectRoot"
    exit 1
}

Push-Location -LiteralPath $ProjectRoot
try {
    Write-Host "=== GitHub & Local Submission Audit ===" -ForegroundColor Cyan
    $localIssues = @()
    $syncKnown = $false
    $inSync = $false
    $workingTreeClean = $false
    $originMatches = $false

    Write-Host "`n--- 1. Local Git & Remote Sync Check ---" -ForegroundColor Cyan
    $gitRoot = (& git rev-parse --show-toplevel 2>$null)
    if ($LASTEXITCODE -ne 0 -or -not $gitRoot) {
        Write-Host "[ERROR] No Git repository found in $ProjectRoot" -ForegroundColor Red
        $localIssues += "Local Git repository is unavailable."
    } else {
        $resolvedGitRoot = [System.IO.Path]::GetFullPath($gitRoot.Trim()).TrimEnd("\")
        $resolvedProjectRoot = [System.IO.Path]::GetFullPath($ProjectRoot).TrimEnd("\")
        if ($resolvedGitRoot -ine $resolvedProjectRoot) {
            Write-Host "[ERROR] Git resolved to a different root: $resolvedGitRoot" -ForegroundColor Red
            $localIssues += "Git root does not match ProjectRoot."
        } else {
            Write-Host "[OK] Git root matches the project directory." -ForegroundColor Green
        }

        $remotes = @(& git remote)
        if ($LASTEXITCODE -ne 0 -or $remotes -notcontains "origin") {
            Write-Host "[ERROR] No origin remote configured." -ForegroundColor Red
            $localIssues += "Origin remote is missing."
        } else {
            $originUrl = (& git remote get-url origin 2>$null)
            if ($LASTEXITCODE -eq 0 -and $originUrl) {
                $normalizedOrigin = $originUrl.Trim().TrimEnd("/")
                if ($normalizedOrigin.EndsWith(".git", [System.StringComparison]::OrdinalIgnoreCase)) {
                    $normalizedOrigin = $normalizedOrigin.Substring(0, $normalizedOrigin.Length - 4)
                }
                $expectedHttps = "https://github.com/$GitHubUser/$RepoName"
                $expectedSsh = "git@github.com:$GitHubUser/$RepoName"
                $originMatches = ($normalizedOrigin -ieq $expectedHttps -or $normalizedOrigin -ieq $expectedSsh)
                if ($originMatches) {
                    Write-Host "[OK] origin points to $GitHubUser/$RepoName." -ForegroundColor Green
                } else {
                    Write-Host "[ERROR] origin does not point to the requested GitHub repository." -ForegroundColor Red
                    $localIssues += "Origin remote does not match the requested repository."
                }
            } else {
                Write-Host "[ERROR] Could not read the origin remote." -ForegroundColor Red
                $localIssues += "Origin remote URL could not be read."
            }

            $fetchOutput = @(& git fetch --quiet origin $Branch 2>&1)
            if ($LASTEXITCODE -ne 0) {
                Write-Host "[WARN] Could not fetch origin/$Branch." -ForegroundColor Yellow
                $localIssues += "Remote branch fetch failed."
            }

            $status = @(& git status --short)
            if ($LASTEXITCODE -ne 0) {
                Write-Host "[ERROR] Could not read local Git status." -ForegroundColor Red
                $localIssues += "Git status failed."
            } elseif ($status.Count -eq 0) {
                $workingTreeClean = $true
                Write-Host "[OK] Working tree is clean." -ForegroundColor Green
            } else {
                Write-Host "[WARN] Local changes are not committed:" -ForegroundColor Yellow
                $status | ForEach-Object { Write-Host "  $_" }
                $localIssues += "Working tree contains uncommitted or untracked changes."
            }

            $aheadBehind = @(& git rev-list --left-right --count "HEAD...origin/$Branch" 2>$null)
            if ($LASTEXITCODE -eq 0 -and $aheadBehind.Count -gt 0) {
                $parts = $aheadBehind[0].Trim() -split "\s+"
                if ($parts.Count -eq 2) {
                    $localAhead = [int]$parts[0]
                    $remoteAhead = [int]$parts[1]
                    $syncKnown = $true
                    $inSync = ($localAhead -eq 0 -and $remoteAhead -eq 0)
                    Write-Host "Commit diff (local ahead: $localAhead, remote ahead: $remoteAhead)"
                    if ($inSync) {
                        Write-Host "[OK] Local and remote branch are in sync." -ForegroundColor Green
                    } else {
                        Write-Host "[WARN] Local and remote branch differ." -ForegroundColor Yellow
                    }
                }
            }
            if (-not $syncKnown) {
                Write-Host "[WARN] Could not compare HEAD with origin/$Branch." -ForegroundColor Yellow
                $localIssues += "Local/remote commit sync could not be verified."
            } elseif (-not $inSync) {
                $localIssues += "Local and remote branches are not in sync."
            }
        }
    }

    Write-Host "`n--- 2. Remote GitHub File Check ($GitHubUser/$RepoName @ $Branch) ---" -ForegroundColor Cyan
    $apiUrl = "https://api.github.com/repos/$GitHubUser/$RepoName/git/trees/$Branch`?recursive=1"
    $headers = @{ "User-Agent" = "SmartComplete-Audit-Script" }
    try {
        $response = Invoke-RestMethod -Uri $apiUrl -Headers $headers -Method Get
    } catch {
        Write-Host "[ERROR] Could not fetch the repository tree from GitHub." -ForegroundColor Red
        Write-Host "        Check the repository name, branch, and public API access." -ForegroundColor Yellow
        exit 1
    }

    $remoteFiles = @{}
    foreach ($item in $response.tree) {
        if ($item.type -eq "blob") {
            $remoteFiles[$item.path] = [int64]$item.size
        }
    }

    if ($response.truncated) {
        Write-Host "[WARN] GitHub returned a truncated repository tree." -ForegroundColor Yellow
        $localIssues += "GitHub API response was truncated."
    }
    Write-Host "Total files found on GitHub ($Branch): $($remoteFiles.Count)`n"

    $requiredFiles = @(
        "main.py",
        "README.md",
        "requirements.txt",
        "data/corpus.txt",
        "data/train.txt",
        "data/validation.txt",
        "data/test.txt",
        "data/vocabulary.txt",
        "src/preprocess.py",
        "src/ngram_model.py",
        "src/interpolation.py",
        "src/backoff.py",
        "src/evaluate.py",
        "src/app.py",
        "results/comparison_table.csv",
        "results/comparison_table.md",
        "results/weight_experiments.csv",
        "results/alpha_experiments.csv",
        "results/plots/perplexity_comparison.png",
        "results/plots/accuracy_comparison.png",
        "report/numerical_solutions.pdf"
    )

    $missingOrEmpty = @()
    foreach ($path in $requiredFiles) {
        if ($remoteFiles.ContainsKey($path) -and $remoteFiles[$path] -gt 0) {
            "{0,-48} [OK on GitHub] {1,8} bytes" -f $path, $remoteFiles[$path]
        } elseif ($remoteFiles.ContainsKey($path)) {
            "{0,-48} [EMPTY on GitHub] 0 bytes" -f $path
            $missingOrEmpty += $path
        } else {
            "{0,-48} [MISSING on GitHub]" -f $path
            $missingOrEmpty += $path
        }
    }

    $reportCandidates = @("report/SmartComplete_Final_Report.pdf", "report/report.pdf")
    $foundReport = $reportCandidates |
        Where-Object { $remoteFiles.ContainsKey($_) -and $remoteFiles[$_] -gt 0 } |
        Select-Object -First 1
    if ($foundReport) {
        "{0,-48} [OK on GitHub] {1,8} bytes" -f $foundReport, $remoteFiles[$foundReport]
    } else {
        "{0,-48} [MISSING on GitHub]" -f "report/SmartComplete_Final_Report.pdf"
        $missingOrEmpty += "report/SmartComplete_Final_Report.pdf"
    }

    Write-Host "`n--- 3. Supporting Folders on GitHub ---" -ForegroundColor Cyan
    foreach ($prefix in @("models/", "tests/", "screenshots/")) {
        $matches = @($remoteFiles.Keys | Where-Object { $_.StartsWith($prefix) })
        if ($matches.Count -gt 0) {
            "{0,-48} [PRESENT] {1} file(s)" -f $prefix, $matches.Count
        } else {
            "{0,-48} [EMPTY / MISSING]" -f $prefix
        }
    }

    Write-Host "`n--- 4. Unwanted / Clutter Files Check on GitHub ---" -ForegroundColor Cyan
    $clutter = @($remoteFiles.Keys | Where-Object {
        $_ -like "_archive/*" -or
        $_ -like "*/__pycache__/*" -or
        $_ -like "__pycache__/*" -or
        $_ -like "*.pyc" -or
        $_ -eq "plan.md"
    })
    if ($clutter.Count -eq 0) {
        Write-Host "[OK] No clutter or archive files found on GitHub." -ForegroundColor Green
    } else {
        Write-Host "[WARN] Clutter files found on GitHub:" -ForegroundColor Yellow
        $clutter | ForEach-Object { Write-Host "  $_" }
    }

    Write-Host "`n--- Summary ---" -ForegroundColor Cyan
    if ($missingOrEmpty.Count -eq 0 -and
        $localIssues.Count -eq 0 -and
        $workingTreeClean -and
        $inSync -and
        $originMatches) {
        Write-Host "ALL REQUIRED DELIVERABLES ARE PRESENT; LOCAL AND REMOTE ARE CLEAN AND IN SYNC." -ForegroundColor Green
    } else {
        Write-Host "Audit found items requiring attention:" -ForegroundColor Red
        $localIssues | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
        $missingOrEmpty | ForEach-Object { Write-Host "  - Missing or empty: $_" -ForegroundColor Red }
        if ($clutter.Count -gt 0) {
            Write-Host "  - Review the clutter paths listed above." -ForegroundColor Yellow
        }
    }
} finally {
    Pop-Location
}
