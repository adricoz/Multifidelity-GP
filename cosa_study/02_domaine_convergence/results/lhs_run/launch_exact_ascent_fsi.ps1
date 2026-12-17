# Exact ascent WITH FSI (gradient A: exact dY/dw of bdfoil_v1's FSI at the 625 nodes of the 4-D surface) on MDS's VPP with
# one point per wind (exact_ascent.py --vpp v3 --fsi), v of Ixx / v = distance from the neutral axis to the farthest fibre.
# Transition 3 %; nodes 0 and 36 of profile_v2 left out (no equilibrium >= 6 kt with hull split_v3). The FSI chain runs in
# bdToolbox's venv, $Workers processes of 2 threads, below normal. At the end, the sections of --also on this objective.
# Launch:  schtasks /Run /TN "Adri cosa exact ascent fsi"     Stop:  create <run folder>\STOP
param([string]$Run = 'results\exact_ascent_2026-12-14_fsi_A', [double]$Hours = 9.0, [int]$Iterations = 60, [int]$Workers = 8)
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:VPP_FOIL_XTR = '0.03,0.03'
$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '4'
$env:NUMBA_NUM_THREADS = '4'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
New-Item -ItemType Directory -Force $Run | Out-Null
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start, $Hours h, vpp v3 + fsi, v neutral_fibre, exclude 0 36, $Workers workers, xtr $env:VPP_FOIL_XTR" | Out-File -Append "$Run\launcher.log" -Encoding utf8
$also = @('results/exact_ascent_2026-12-14_v3_neutral/best.json', 'results/exact_ascent_2026-12-11_xtr3/best.json', 'results/exact_ascent_2026-12-14_v3/best.json', 'results/exact_ascent_2026-12-14_v3/it20.json')
& $py 'results\lhs_run\exact_ascent.py' $Run --hours $Hours --iterations $Iterations --vpp v3 --exclude 0 36 --fsi --workers $Workers --v neutral_fibre --also @also *>> "$Run\console.log"
"$(Get-Date -Format s) end, exit $LASTEXITCODE" | Out-File -Append "$Run\launcher.log" -Encoding utf8
& $py 'results\lhs_run\build_fsi_report.py' $Run *>> "$Run\report.log"   # the morning comparison page
