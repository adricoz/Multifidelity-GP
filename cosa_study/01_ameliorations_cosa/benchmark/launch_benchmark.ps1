# COSA benchmark (v2, v1, v1 restarted, gradient ascent) on the problem family of problems.py, independent of any
# Claude session. One raw record per (arm, case, seed) in results\<arm>\<case>\seed<s>.pkl: a finished job is never
# redone (resumable); a killed job leaves nothing and is redone at the next start.
# Machine rules (shared machine, another run of the project in progress):
#   before Sunday 20/12 05:30: at most 3 workers + this launcher (4 processes); a job starts only if its expected end
#   (longest measured duration of its arm and case x 1.3, else a default) is before 05:25; at 05:25 the remaining
#   workers are killed (by PID) and the launcher exits;
#   from 05:30 until cosa\runs\optim_v2_1cond.status contains "long run exit" or "smoke failed": no process at all (the
#   scheduled task fires every 5 min and this script exits at once while the line is missing);
#   after that line: at most 11 workers + this launcher (12); no job starts after 17:30, kill at 17:50; then the
#   notebook is built and executed and BENCH_DONE is written (later firings exit at once).
# Each worker: the base interpreter with __PYVENV_LAUNCHER__ (= the venv, one process instead of the venv stub + its
# child), 2 BLAS threads, BelowNormal priority.
# Task:   schtasks /Create /TN "Adri cosa benchmark" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle
#         Hidden -File <this file>" /SC ONCE /SD 20.12.2026 /ST 05:40 /RI 5 /DU 13:00 /IT /F ; schtasks /Run (phase 1)
# Logs:   launcher.log (jobs), logs\<arm>_<case>_<seed>.out/.err, durations.csv
$ErrorActionPreference = 'Continue'
$here = 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa\benchmark'
Set-Location $here
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$status = 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa\runs\optim_v2_1cond.status'
$done = Join-Path $here 'BENCH_DONE'
$log = Join-Path $here 'launcher.log'
function Write-Log($m) { "$(Get-Date -Format s) $m" | Out-File -Append $log -Encoding utf8 }

if (Test-Path $done) { exit 0 }
$quiet = Get-Date '2026-12-20 05:30'
$now = Get-Date
if ($now -lt $quiet) {
    $phase = 1; $maxWorkers = 3; $lastStart = Get-Date '2026-12-20 05:25'; $killAt = Get-Date '2026-12-20 05:25'
} else {
    $ready = (Test-Path $status) -and (Select-String -Path $status -Pattern 'long run exit|smoke failed' -Quiet)
    if (-not $ready) { exit 0 }
    $phase = 2; $maxWorkers = 11; $lastStart = Get-Date '2026-12-20 17:30'; $killAt = Get-Date '2026-12-20 17:50'
}
Write-Log "phase $phase start (max $maxWorkers workers)"
schtasks /Run /TN 'Adri keep-awake' | Out-Null

$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'
$env:__PYVENV_LAUNCHER__ = 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\.venv-mds\Scripts\python.exe'
$py = 'C:\Users\SIM\.conda\envs\bdToolbox\python.exe'
New-Item -ItemType Directory -Force (Join-Path $here 'logs') | Out-Null

# the job table: cases in priority order (cut from the end), all seeds and arms of a case before the next case
# order: the 7 main arms on the cases of 2 and 5 scores, then v2_mixany (both variants, optional) on them, then the
# 10-score case (largest dimension: cut first), then its v2_mixany
$small = @('two_basins', 'five_basins', 'narrow', 'deceptive', 'fail_region', 'four_conditions', 'k5', 'k5_small_domain')
$arms = @('v2', 'v2_mix', 'v2_anylevel', 'ego', 'v1r', 'v1', 'ascent')
$loops = @{ 'v2_mix' = 'variants:Mix'; 'v2_anylevel' = 'variants:AnyLevelFar'; 'v2_mixany' = 'variants:MixAnyLevel' }
$default = @{ 'v2' = 15; 'v2_mix' = 20; 'v2_anylevel' = 20; 'v2_mixany' = 20; 'ego' = 10; 'v1r' = 15; 'v1' = 8; 'ascent' = 1 }   # minutes, until measured
function New-Jobs($cases, $armList) { foreach ($c in $cases) { foreach ($s in 0..9) { foreach ($a in $armList) { [pscustomobject]@{ arm = $a; case = $c; seed = $s; started = $null } } } } }
# order changed on 20/12 12:05 (measured durations under 11-way load: k5_small_domain could not finish by 17:30):
# K=2 cases, k5, v2_mixany on the K=2 cases, then k5_small_domain, k10, v2_mixany on the rest
$k2 = $small[0..5]
$jobs = @(New-Jobs ($k2 + @('k5')) $arms) + @(New-Jobs $k2 @('v2_mixany')) + @(New-Jobs @('k5_small_domain', 'k10') $arms) + @(New-Jobs @('k5', 'k5_small_domain', 'k10') @('v2_mixany'))
$durations = Join-Path $here 'durations.csv'
if (-not (Test-Path $durations)) { "arm,case,minutes" | Out-File $durations -Encoding ascii }

function Get-Expected($job) {
    $m = $default[$job.arm]
    if ($job.case -eq 'k10') { $m *= 3 } elseif ($job.case -like 'k5*') { $m *= 2 }
    if (Test-Path $durations) {
        $d = Import-Csv $durations | Where-Object { $_.arm -eq $job.arm -and $_.case -eq $job.case }
        if ($d) { $m = [Math]::Max(1.0, 1.3 * (($d | Measure-Object -Property minutes -Maximum).Maximum)) }
    }
    return $m
}

$running = @{}
while ($true) {
    # finished workers
    foreach ($key in @($running.Keys)) {
        $r = $running[$key]
        if ($r.proc.HasExited) {
            $min = ((Get-Date) - $r.start).TotalMinutes
            $ok = Test-Path (Join-Path $here "results\$($r.job.arm)\$($r.job.case)\seed$($r.job.seed).pkl")
            if ($ok) { "$($r.job.arm),$($r.job.case),$([Math]::Round($min, 2))" | Out-File -Append $durations -Encoding ascii }
            Write-Log "end $key ($([Math]::Round($min, 1)) min, record $ok, exit $($r.proc.ExitCode))"
            $running.Remove($key)
        }
    }
    $now = Get-Date
    if ($now -ge $killAt) {
        foreach ($key in @($running.Keys)) { taskkill /PID $running[$key].proc.Id /T /F | Out-Null; Write-Log "killed $key (deadline)" }
        break
    }
    # new workers (max_workers.txt, if present, lowers the limit: to free processes for a check by hand)
    $limit = $maxWorkers
    if (Test-Path 'max_workers.txt') { $limit = [Math]::Min($maxWorkers, [int](Get-Content 'max_workers.txt' -TotalCount 1)) }
    # workers of an earlier launcher instance still running (same command line): counted, never started twice
    $others = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'harness\.py (\S+) (\S+) (\d+)' } | ForEach-Object { $null = $_.CommandLine -match 'harness\.py (\S+) (\S+) (\d+)'; "$($Matches[1])_$($Matches[2])_$($Matches[3])" } | Where-Object { -not $running.ContainsKey($_) })
    $limit = $limit - $others.Count
    $todo = $jobs | Where-Object { ($others -notcontains "$($_.arm)_$($_.case)_$($_.seed)") -and -not $_.started -and -not (Test-Path (Join-Path $here "results\$($_.arm)\$($_.case)\seed$($_.seed).pkl")) }
    if (-not $todo -and $running.Count -eq 0) { break }
    foreach ($job in $todo) {
        if ($running.Count -ge $limit) { break }
        if ($now.AddMinutes((Get-Expected $job)) -gt $lastStart) { continue }
        $key = "$($job.arm)_$($job.case)_$($job.seed)"
        $argv = @('-W', 'ignore', 'harness.py', $job.arm, $job.case, $job.seed)
        if ($loops.ContainsKey($job.arm)) { $argv += @('--loop', $loops[$job.arm]) }
        $p = Start-Process -FilePath $py -ArgumentList $argv `
            -WorkingDirectory $here -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput "logs\$key.out" -RedirectStandardError "logs\$key.err"
        try { $p.PriorityClass = 'BelowNormal' } catch {}
        $job.started = Get-Date
        $running[$key] = [pscustomobject]@{ proc = $p; start = $job.started; job = $job }
        Write-Log "start $key (pid $($p.Id), expected $([Math]::Round((Get-Expected $job), 0)) min)"
    }
    if ($running.Count -eq 0 -and $limit -gt 0) { break }          # nothing fits before the deadline
    Start-Sleep -Seconds 20
}
Write-Log "phase ${phase}: no more jobs"

if ($phase -eq 2) {
    $env:__PYVENV_LAUNCHER__ = $null
    $venv = 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\.venv-mds\Scripts\python.exe'
    Write-Log "notebook build + execute"
    & $venv build_benchmark_notebook.py *>> (Join-Path $here 'notebook.console.log')
    & $venv -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=venv-mds --ExecutePreprocessor.timeout=-1 benchmark_cosa.ipynb *>> (Join-Path $here 'notebook.console.log')
    Write-Log "notebook exit $LASTEXITCODE"
    "done $(Get-Date -Format s)" | Out-File $done -Encoding utf8
}
Write-Log "phase $phase end"
