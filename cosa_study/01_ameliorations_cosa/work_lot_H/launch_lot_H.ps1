# Heavy computations of part H (compute_lot_H.py h1 and h2), independent of any Claude session: two interpreters in
# parallel, each single-process (codes and VPP in-process), 2 BLAS threads each, below-normal priority (set first:
# inherited by the interpreters). The venv's python.exe is a launcher that starts the interpreter as a child (idle).
# Launch:  schtasks /Run /TN "Adri cosa lot H"
# Logs:    work_lot_H\status.txt (start / end, exit codes), work_lot_H\h1.console.log, h2.console.log,
#          work_lot_H\codes\run.log (progress). keep-awake is shared: started here, never ended here.
param([string]$Until = '2026-12-20T02:30')
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa\work_lot_H'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'
$py = (Resolve-Path '..\..\..\.venv-mds\Scripts\python.exe').Path
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start (launcher PID $PID), h2 until $Until" | Out-File -Append 'status.txt' -Encoding utf8
$h1 = Start-Process -FilePath $py -ArgumentList 'compute_lot_H.py', 'h1' -RedirectStandardOutput 'h1.console.log' -RedirectStandardError 'h1.err.log' -PassThru -WindowStyle Hidden
$h2 = Start-Process -FilePath $py -ArgumentList 'compute_lot_H.py', 'h2', '--until', $Until -RedirectStandardOutput 'h2.console.log' -RedirectStandardError 'h2.err.log' -PassThru -WindowStyle Hidden
"$(Get-Date -Format s) h1 PID $($h1.Id), h2 PID $($h2.Id)" | Out-File -Append 'status.txt' -Encoding utf8
$h1.WaitForExit(); "$(Get-Date -Format s) h1 end, exit $($h1.ExitCode)" | Out-File -Append 'status.txt' -Encoding utf8
$h2.WaitForExit(); "$(Get-Date -Format s) h2 end, exit $($h2.ExitCode)" | Out-File -Append 'status.txt' -Encoding utf8
"$(Get-Date -Format s) lot H end" | Out-File -Append 'status.txt' -Encoding utf8
