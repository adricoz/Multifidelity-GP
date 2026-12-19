# Executes a notebook of the study folder in place (argument: its file name; default the delivered notebook), from
# the caches, independent of any Claude session. Below-normal priority (inherited by the kernel), 2 BLAS threads,
# COSA_NB_WORKERS=1: every part runs in the kernel (part B's VPP pool keeps one worker).
# Launch:  schtasks /Run /TN "Adri cosa lot H notebook"
# Logs:    work_lot_H\status_notebook.txt (start / end, exit code), work_lot_H\notebook.console.log
param([string]$Notebook = 'verifications_boucle_cosa.ipynb')
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'
$env:COSA_NB_WORKERS = '1'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start $Notebook (launcher PID $PID)" | Out-File -Append 'work_lot_H\status_notebook.txt' -Encoding utf8
& $py -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=venv-mds --ExecutePreprocessor.timeout=-1 $Notebook *>> 'work_lot_H\notebook.console.log'
"$(Get-Date -Format s) end $Notebook, exit $LASTEXITCODE" | Out-File -Append 'work_lot_H\status_notebook.txt' -Encoding utf8
