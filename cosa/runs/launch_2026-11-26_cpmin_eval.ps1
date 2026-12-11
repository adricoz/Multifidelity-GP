# 2026-11-26, asked by Adrian: Cpmin / cavitation margin of the sections of the 25/11 FSI run at their VPP states, AVL x
# XFOIL at the true speed, rigid and iterative FSI bdfoil_v1 (scripts/cpmin_eval.py), then the report (cpmin_report.py).
# 3 workers, BelowNormal (shared machine, another agent may run).
#   schtasks /Create /TN "Adri cpmin eval" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File <this file>" /SC ONCE /SD 01/01/2099 /ST 23:59 /F
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
$run = 'runs/2026-11-25_1957_ixxv095_rigidcodes_fsi_k10'
& $python scripts\cpmin_eval.py $run 3 *> "$run\cpmin_eval.out"
"eval exit $LASTEXITCODE" | Out-File -Append "$run\cpmin_eval.status"
& $python scripts\cpmin_report.py $run *> "$run\cpmin_report.out"
"report exit $LASTEXITCODE" | Out-File -Append "$run\cpmin_eval.status"
