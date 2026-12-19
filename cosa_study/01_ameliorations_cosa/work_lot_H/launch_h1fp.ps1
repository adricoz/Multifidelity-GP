# H1 diagnostic: rebuild the final models of part G's E1 fixed points (compute_lot_H.py h1fp). One interpreter,
# below-normal priority, 2 BLAS threads. Launch: schtasks /Run /TN "Adri cosa lot H fp"; log: work_lot_H\status.txt
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa\work_lot_H'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'
$py = (Resolve-Path '..\..\..\.venv-mds\Scripts\python.exe').Path
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) h1fp start" | Out-File -Append 'status.txt' -Encoding utf8
& $py compute_lot_H.py h1fp *>> 'h1fp.console.log'
"$(Get-Date -Format s) h1fp end, exit $LASTEXITCODE" | Out-File -Append 'status.txt' -Encoding utf8
