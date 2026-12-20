$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
foreach ($script in 'selective_train.py','selective_diagnostics.py','selective_report.py') {
    & .\.venv\Scripts\python.exe -u $script
    if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
}
