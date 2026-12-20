Set-Location -LiteralPath $PSScriptRoot
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
foreach ($script in 'continuous_scale.py','continuous_report.py','continuous_train.py','continuous_report.py') {
    for ($i=1;$i -le 3;$i++){
        & .\.venv\Scripts\python.exe -u $script
        if($LASTEXITCODE -eq 0){break}
        if($i -eq 3){exit $LASTEXITCODE}
        Start-Sleep -Seconds 10
    }
}
