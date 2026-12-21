# Attitude-bench campaign (banc.py), independent of any Claude session. Jobs from jobs.csv (make_jobs.py), in file
# order: block A (K = 2), B (K = 5), C (v2 at K = 5, cut first). One raw record per job in results\campaign\<arm>\
# <case id>\seed<s>.pkl: a job whose record exists is skipped (resumable); a killed job leaves nothing.
# Machine rules (shared machine): workers BelowNormal, 1 BLAS thread; at most max_workers.txt workers (first line,
# read at every loop: lower it to free processes by hand), 12 if the file is missing; a job starts only if
# now + its expected minutes (jobs.csv, or 1.3 x the longest measured duration of its arm and case) ends before
# -StopAt; at -StopAt + 20 min the launcher kills ITS OWN workers (the PIDs it started, with their trees) and exits.
# Each worker: the base interpreter with __PYVENV_LAUNCHER__ (= the venv, one process instead of the venv stub + its
# child).
# Task (not created by this file):
#   schtasks /Create /TN "Adri banc attitudes" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden
#     -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa\banc_attitudes\launch_campaign.ps1
#     -StopAt 2026-12-22T07:30" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri banc attitudes"
# Logs: campaign_launcher.log (jobs), campaign_status.txt (one status line, rewritten every loop),
#       results\campaign\logs\<arm>_<case id>_<seed>.out/.err, campaign_durations.csv
param([string]$StopAt = '')
$ErrorActionPreference = 'Continue'
$here = 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa\banc_attitudes'
Set-Location $here
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$results = Join-Path $here 'results\campaign'
$log = Join-Path $here 'campaign_launcher.log'
$statusFile = Join-Path $here 'campaign_status.txt'
$durations = Join-Path $here 'campaign_durations.csv'
function Write-Log($m) { "$(Get-Date -Format s) $m" | Out-File -Append $log -Encoding utf8 }

$stop = if ($StopAt) { Get-Date $StopAt } else { (Get-Date).Date.AddDays(1).AddHours(7) }   # default: 07:00 tomorrow
$killAt = $stop.AddMinutes(20)
Write-Log "start (stop $stop, kill $killAt)"
schtasks /Run /TN 'Adri keep-awake' | Out-Null

$env:PYTHONIOENCODING = 'utf-8'
$env:OMP_NUM_THREADS = '1'; $env:OPENBLAS_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'
$env:__PYVENV_LAUNCHER__ = 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\.venv-mds\Scripts\python.exe'
$py = 'C:\Users\SIM\.conda\envs\bdToolbox\python.exe'
New-Item -ItemType Directory -Force (Join-Path $results 'logs') | Out-Null
if (-not (Test-Path $durations)) { "arm,case_id,minutes" | Out-File $durations -Encoding ascii }

$jobs = @(Import-Csv (Join-Path $here 'jobs.csv') | ForEach-Object {
    $_ | Add-Member -NotePropertyName started -NotePropertyValue $null -PassThru })
function Get-Expected($job) {
    $m = [double]$job.expected_min
    $d = Import-Csv $durations | Where-Object { $_.arm -eq $job.arm -and $_.case_id -eq $job.case_id }
    if ($d) { $m = [Math]::Max(1.0, 1.3 * (($d | Measure-Object -Property minutes -Maximum).Maximum)) }
    return $m
}
function Test-Done($job) { Test-Path (Join-Path $results $job.record) }

$running = @{}
while ($true) {
    foreach ($key in @($running.Keys)) {
        $r = $running[$key]
        if ($r.proc.HasExited) {
            $min = ((Get-Date) - $r.start).TotalMinutes
            $ok = Test-Done $r.job
            if ($ok) { "$($r.job.arm),$($r.job.case_id),$([Math]::Round($min, 2))" | Out-File -Append $durations -Encoding ascii }
            Write-Log "end $key ($([Math]::Round($min, 1)) min, record $ok, exit $($r.proc.ExitCode))"
            $running.Remove($key)
        }
    }
    $now = Get-Date
    if ($now -ge $killAt) {
        foreach ($key in @($running.Keys)) { taskkill /PID $running[$key].proc.Id /T /F | Out-Null; Write-Log "killed $key (stop time)" }
        break
    }
    $limit = 12
    if (Test-Path 'max_workers.txt') { $limit = [int](Get-Content 'max_workers.txt' -TotalCount 1) }
    $todo = @($jobs | Where-Object { -not $_.started -and -not (Test-Done $_) })
    $done = @($jobs | Where-Object { Test-Done $_ }).Count
    $left = ($todo | ForEach-Object { [double]$_.expected_min } | Measure-Object -Sum).Sum
    "$(Get-Date -Format s) done $done/$($jobs.Count), running $($running.Count)/$limit, to do $($todo.Count) (~$([Math]::Round($left / 60, 1)) process-h expected), blocks to do: $((($todo | Select-Object -ExpandProperty block -Unique) -join ''))" | Out-File $statusFile -Encoding utf8
    if ($todo.Count -eq 0 -and $running.Count -eq 0) { break }
    foreach ($job in $todo) {
        if ($running.Count -ge $limit) { break }
        if ($now.AddMinutes((Get-Expected $job)) -gt $stop) { continue }
        $key = "$($job.arm)_$($job.case_id)_$($job.seed)"
        $argv = @('-W', 'ignore', 'banc.py') + ($job.args -split ' ') + @('--results', $results)
        $p = Start-Process -FilePath $py -ArgumentList $argv -WorkingDirectory $here -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput (Join-Path $results "logs\$key.out") -RedirectStandardError (Join-Path $results "logs\$key.err")
        try { $p.PriorityClass = 'BelowNormal' } catch {}
        $job.started = Get-Date
        $running[$key] = [pscustomobject]@{ proc = $p; start = $job.started; job = $job }
        Write-Log "start $key (pid $($p.Id), block $($job.block), expected $([Math]::Round((Get-Expected $job), 0)) min)"
    }
    if ($running.Count -eq 0 -and $limit -gt 0) { break }          # nothing fits before the stop time
    Start-Sleep -Seconds 20
}
Write-Log "end of the campaign launcher"
