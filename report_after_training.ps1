param([int]$TrainingProcess)
Set-Location -LiteralPath $PSScriptRoot
Wait-Process -Id $TrainingProcess -ErrorAction SilentlyContinue
if (Test-Path results_selective_b.json) {
    & .\.venv\Scripts\python.exe selective_b_report.py
}
