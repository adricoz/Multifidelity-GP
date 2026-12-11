# Constrained ascent with the exact gradient (see exact_ascent.py), independent of any Claude session.
# Starts the keep-awake task, then the ascent. Everything is written in the run folder.
# Launch:  schtasks /Run /TN "Adri cosa exact ascent"     Stop:  create <run folder>\STOP
param([string]$Run = 'results\exact_ascent_2026-12-04', [double]$Hours = 2.0, [int]$Iterations = 120, [string]$Metric = 'rms')
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
New-Item -ItemType Directory -Force $Run | Out-Null
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start, $Hours h, metric $Metric" | Out-File -Append "$Run\launcher.log" -Encoding utf8
& $py 'results\lhs_run\exact_ascent.py' $Run --hours $Hours --iterations $Iterations --metric $Metric *>> "$Run\console.log"
"$(Get-Date -Format s) end, exit $LASTEXITCODE" | Out-File -Append "$Run\launcher.log" -Encoding utf8
