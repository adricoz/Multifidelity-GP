# Robustness of the optimum of the exact ascent (robustesse_optimum.ipynb), independent of any Claude session:
#   1. one ascent from the optimum of 04/12 with the Kulfan box twice as wide (what does the box really cost?);
#   2. ascents from start sections spread over the feasible cloud (robust_starts.py): is there another, better optimum?
# At most $Parallel ascents at a time (shared machine). Starts the keep-awake task. A run folder that already has an
# ascent.log is skipped, so the task can be run again after a stop.
# Launch:  schtasks /Run /TN "Adri cosa robustness"     Stop one run:  create <run folder>\STOP
param([double]$Hours = 1.0, [int]$Starts = 8, [int]$Parallel = 4)
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
$env:NUMBA_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '1'
$root = 'results\robustness_2026-12-09'
New-Item -ItemType Directory -Force $root | Out-Null
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start, $Hours h per ascent, $Starts starts, $Parallel at a time" | Out-File -Append "$root\launcher.log" -Encoding utf8
$launch = {
    param($run, $extra)
    if (Test-Path "$run\ascent.log") { return }
    New-Item -ItemType Directory -Force $run | Out-Null
    "$(Get-Date -Format s) launch $run" | Out-File -Append "$root\launcher.log" -Encoding utf8
    Start-Process -FilePath $py -WindowStyle Hidden -PassThru -RedirectStandardOutput "$run\console.log" -RedirectStandardError "$run\console_err.log" `
        -ArgumentList (@('results\lhs_run\exact_ascent.py', $run, '--hours', $Hours, '--metric', 'weights') + $extra)
}
$jobs = @(& $launch "$root\box2" @('--start', 'results\exact_ascent_2026-12-04\best.json', '--box', '2'))      # runs while the starts are chosen
if (-not (Test-Path "$root\starts.csv") -or @(Import-Csv "$root\starts.csv").Count -lt $Starts) {
    Start-Process -FilePath $py -WindowStyle Hidden -Wait -RedirectStandardOutput "$root\starts_console.log" -RedirectStandardError "$root\starts_console_err.log" `
        -ArgumentList @('results\lhs_run\robust_starts.py', $root, $Starts)
}
foreach ($s in (Import-Csv "$root\starts.csv")) {
    while (@($jobs | Where-Object { -not $_.HasExited }).Count -ge $Parallel) { Start-Sleep -Seconds 20 }
    $jobs += @(& $launch "$root\start_$($s.section)" @('--start', $s.section))
}
if ($jobs) { $jobs | Wait-Process }
"$(Get-Date -Format s) end" | Out-File -Append "$root\launcher.log" -Encoding utf8
