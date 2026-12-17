# Rigid exact ascent on MDS's VPP with one point per wind (exact_ascent.py --vpp v3), independent of any Claude session.
# Transition 3 % (the studies since 11/12); nodes 0 and 36 of profile_v2 left out (no equilibrium >= 6 kt with hull split_v3).
# Starts the keep-awake task, then the ascent. Everything is written in the run folder.
# Launch:  schtasks /Run /TN "Adri cosa exact ascent v3"     Stop:  create <run folder>\STOP
param([string]$Run = 'results\exact_ascent_2026-12-14_v3', [double]$Hours = 2.0, [int]$Iterations = 120, [string]$Start = '', [string]$V = 'half_thickness')
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:VPP_FOIL_XTR = '0.03,0.03'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '4'
$env:NUMBA_NUM_THREADS = '4'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
New-Item -ItemType Directory -Force $Run | Out-Null
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start, $Hours h, vpp v3, exclude 0 36, v $V, xtr $env:VPP_FOIL_XTR" | Out-File -Append "$Run\launcher.log" -Encoding utf8
$startArgs = if ($Start) { @('--start', $Start) } else { @() }      # restart from a best.json: fresh BFGS model
& $py 'results\lhs_run\exact_ascent.py' $Run --hours $Hours --iterations $Iterations --vpp v3 --exclude 0 36 --v $V @startArgs *>> "$Run\console.log"
"$(Get-Date -Format s) end, exit $LASTEXITCODE" | Out-File -Append "$Run\launcher.log" -Encoding utf8
