# Gradient-based multi-start with Sobol starts (Chernukhin & Zingg, AIAA J. 51(6), 2013) for robustesse_optimum.ipynb,
# independent of any Claude session: the starts are the next feasible points of a Sobol sequence in the Kulfan box
# (robust_starts.py ... sobol), one exact ascent from each with the NeuralFoil confidence guard, at most $Parallel at a
# time (shared machine). One batch = one folder; a later batch continues the sequence with -First (the last index tried
# is the last line of the previous starts.log). A run folder that already has an ascent.log is skipped.
# Launch:  powershell -File launch_sobol_multistart.ps1 -Batch 1 -First 0     Stop one run:  create <run folder>\STOP
param([int]$Batch = 1, [int]$First = 0, [int]$Starts = 8, [int]$Parallel = 4, [double]$Hours = 1.0, [double]$Confidence = 0.9)
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
$env:NUMBA_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '1'
$root = "results\sobol_multistart_2026-12-09\batch$Batch"
New-Item -ItemType Directory -Force $root | Out-Null
"$(Get-Date -Format s) start: batch $Batch, Sobol index from $First, $Starts starts, $Parallel at a time, $Hours h per ascent, confidence guard $Confidence" |
    Out-File -Append "$root\launcher.log" -Encoding utf8
if (-not (Test-Path "$root\starts.csv") -or @(Import-Csv "$root\starts.csv").Count -lt $Starts) {
    Start-Process -FilePath $py -WindowStyle Hidden -Wait -RedirectStandardOutput "$root\starts_console.log" -RedirectStandardError "$root\starts_console_err.log" `
        -ArgumentList @('results\lhs_run\robust_starts.py', $root, $Starts, 'sobol', $Confidence, $First)
}
$jobs = @()
foreach ($s in (Import-Csv "$root\starts.csv")) {
    $run = "$root\$($s.section)"
    if (Test-Path "$run\ascent.log") { continue }
    while (@($jobs | Where-Object { -not $_.HasExited }).Count -ge $Parallel) { Start-Sleep -Seconds 20 }
    New-Item -ItemType Directory -Force $run | Out-Null
    "$(Get-Date -Format s) launch $run" | Out-File -Append "$root\launcher.log" -Encoding utf8
    $jobs += Start-Process -FilePath $py -WindowStyle Hidden -PassThru -RedirectStandardOutput "$run\console.log" -RedirectStandardError "$run\console_err.log" `
        -ArgumentList @('results\lhs_run\exact_ascent.py', $run, '--hours', $Hours, '--metric', 'weights', '--start', $s.start_arg, '--confidence', $Confidence)
}
if ($jobs) { $jobs | Wait-Process }
"$(Get-Date -Format s) end" | Out-File -Append "$root\launcher.log" -Encoding utf8
