# Rebuilds and executes hartmann6.ipynb and forrester_a_l_oeil.ipynb from whatever records exist in results\std
# (BelowNormal, 1 BLAS thread). Usage: powershell -File rebuild_std_notebooks.ps1
$b = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $b "..\..\..\.venv-mds\Scripts\python.exe"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$env:OMP_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
Set-Location $b
foreach ($nb in @(@("build_hartmann_notebook.py", "hartmann6.ipynb"), @("build_forrester_notebook.py", "forrester_a_l_oeil.ipynb"))) {
    & $py $nb[0]
    & $py -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=venv-mds `
        --ExecutePreprocessor.timeout=-1 $nb[1]
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $($nb[1])"; exit 1 }
}
Write-Host "rebuilt: hartmann6.ipynb, forrester_a_l_oeil.ipynb"
