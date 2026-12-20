Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$runner=Start-Process -FilePath .\.venv\Scripts\python.exe -ArgumentList '-u','time_only_ready.py' -WindowStyle Hidden -RedirectStandardOutput .venv/ready.log -RedirectStandardError .venv/ready.err -PassThru
foreach ($f in 'time_only_train.py','time_only_eval.py','time_only_report.py'){
    if($f -eq 'time_only_eval.py'){$runner.WaitForExit()}
    for($i=1;$i -le 3;$i++){
        & .\.venv\Scripts\python.exe -u $f
        if ($LASTEXITCODE -eq 0){break}
        if ($i -eq 3){exit $LASTEXITCODE}
        Start-Sleep -Seconds 10
    }
}
