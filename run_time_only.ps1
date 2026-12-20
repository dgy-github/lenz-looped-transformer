Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
foreach ($f in 'time_only_train.py','time_only_eval.py','time_only_report.py'){
    & .\.venv\Scripts\python.exe -u $f
    if ($LASTEXITCODE -ne 0){exit $LASTEXITCODE}
}
