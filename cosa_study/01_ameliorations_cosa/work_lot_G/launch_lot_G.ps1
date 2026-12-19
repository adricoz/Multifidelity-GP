# Executes a notebook of part G (argument: its path; default the part-G-only working notebook built by
#   python build_verifications_notebook.py --only-g --out _lot_G_only.ipynb
# whose cells compute or read work_lot_G\results), independent of any Claude session. Below-normal priority (inherited
# by the kernel and its 4 code processes: 6 processes in all), 2 BLAS threads each.
# Launch:  schtasks /Run /TN "Adri cosa lot G"
# Logs:    work_lot_G\launcher.log (start / end, exit code), work_lot_G\console.log, work_lot_G\codes\run.log (progress)
# keep-awake is shared: started here, never ended here.
param([string]$Notebook = 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa\_lot_G_only.ipynb')
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start $Notebook (launcher PID $PID)" | Out-File -Append 'work_lot_G\launcher.log' -Encoding utf8
& $py -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=venv-mds --ExecutePreprocessor.timeout=-1 $Notebook *>> 'work_lot_G\console.log'
"$(Get-Date -Format s) end $Notebook, exit $LASTEXITCODE" | Out-File -Append 'work_lot_G\launcher.log' -Encoding utf8
