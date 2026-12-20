Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& .\.venv\Scripts\python.exe -u randomized_train.py --smoke
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
& .\.venv\Scripts\python.exe -u randomized_train.py
if ($LASTEXITCODE -ne 0) {exit $LASTEXITCODE}
& .\.venv\Scripts\python.exe -u randomized_eval.py
