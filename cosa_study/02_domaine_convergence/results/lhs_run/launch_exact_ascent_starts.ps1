# Exact ascents (exact_ascent.py, step in weight norm) from other start sections, one process each, in parallel,
# independent of any Claude session: does the ascent reach the same optimum from the two ends of the alpha0 range?
# Starts the keep-awake task. Everything is written in the run folders.
# Launch:  schtasks /Run /TN "Adri cosa exact ascent starts"     Stop:  create <run folder>\STOP
param([double]$Hours = 0.67, [string]$Only = '')      # -Only low : only the run folders whose name contains 'low'
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
$env:NUMBA_NUM_THREADS = '4'      # shared machine: two ascents side by side
$env:OMP_NUM_THREADS = '1'
# run folder -> start section of the LHS cloud (the feasible sections with the highest and the lowest alpha0)
$starts = [ordered]@{
    'results\exact_ascent_weights_from_high_2026-12-08' = 'k2278a9a1a31c'   # alpha0 -1.32 deg
    'results\exact_ascent_weights_from_low_2026-12-08'  = 'k6e9625ec0c2c'   # alpha0 -5.32 deg: the lowest whose VPP converges at the 36 nodes from MC2's equilibria
}
schtasks /Run /TN 'Adri keep-awake' | Out-Null
$runs = @($starts.Keys | Where-Object { $_ -like "*$Only*" })
$jobs = foreach ($run in $runs) {
    New-Item -ItemType Directory -Force $run | Out-Null
    "$(Get-Date -Format s) start, $Hours h, from $($starts[$run])" | Out-File -Append "$run\launcher.log" -Encoding utf8
    Start-Process -FilePath $py -WindowStyle Hidden -PassThru -RedirectStandardOutput "$run\console.log" -RedirectStandardError "$run\console_err.log" `
        -ArgumentList @('results\lhs_run\exact_ascent.py', $run, '--hours', $Hours, '--metric', 'weights', '--start', $starts[$run])
}
$jobs | Wait-Process
foreach ($run in $runs) { "$(Get-Date -Format s) end" | Out-File -Append "$run\launcher.log" -Encoding utf8 }
