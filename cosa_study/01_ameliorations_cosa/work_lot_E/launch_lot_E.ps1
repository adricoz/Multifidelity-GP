# Executes a notebook of cosa_study/01_ameliorations_cosa (argument: its file name), below-normal priority (inherited
# by the kernel and its worker processes). Part E computes or reads work_lot_E\results. Logs: work_lot_E\launcher.log,
# work_lot_E\console.log. keep-awake is shared: started here, never ended here.
param([string]$Notebook = 'verifications_boucle_cosa.ipynb')
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start $Notebook" | Out-File -Append 'work_lot_E\launcher.log' -Encoding utf8
& $py -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=venv-mds --ExecutePreprocessor.timeout=-1 $Notebook *>> 'work_lot_E\console.log'
"$(Get-Date -Format s) end $Notebook, exit $LASTEXITCODE" | Out-File -Append 'work_lot_E\launcher.log' -Encoding utf8
