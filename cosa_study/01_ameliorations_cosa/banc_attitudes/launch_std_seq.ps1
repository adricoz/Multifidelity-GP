# Detached launcher of arm v2_seq on the standard cases (seq_att.py): hartmann6 (budget 8000 s) then forrester (4000 s),
# seeds 0-9, wall cap 3600 s, max refit size 800. Run by the scheduled task "Adri v2_seq std".
# Workers BelowNormal, 1 BLAS thread, at most $MaxWorkers at once; a job whose record exists is skipped;
# status line in results\std\status_v2_seq.txt, one log per job in results\std\logs.
# -Out / -WallS / -Cases: rerun with a longer wall cap in another records folder (the 1 h records stay in results\std).
param([int]$MaxWorkers = 6, [string]$Out = "results\std", [int]$WallS = 3600, [string[]]$Cases = @("hartmann6", "forrester"))
(Get-Process -Id $PID).PriorityClass = "BelowNormal"     # inherited by the venv launcher and its real python
$b = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $b "..\..\..\.venv-mds\Scripts\python.exe"
$out = Join-Path $b $Out; $logs = Join-Path $out "logs"; $status = Join-Path $out "status_v2_seq.txt"
New-Item -ItemType Directory -Force $logs | Out-Null
$env:OMP_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
schtasks /Run /TN "Adri keep-awake" | Out-Null
$opts = "--base-arm v2 --loop seq_att:SeqAttLoop --option n_near_eval=0 --option n_far_eval=1 --option n_far_pool=1 " +
        "--option far_scale=0.0 --max-refit-size 800 --max-wall-s $WallS --results `"$out`""
$jobs = foreach ($c in @(@("hartmann6", 8000), @("forrester", 4000))) { foreach ($s in 0..9) {
    [pscustomobject]@{case = $c[0]; budget = $c[1]; seed = $s;
                      rec = Join-Path $out "v2_seq\$($c[0])_a3_c1_L2_nl0.5\seed$s.pkl"} } }
$jobs = @($jobs | Where-Object { $Cases -contains $_.case })
$queue = [System.Collections.Queue]::new(@($jobs | Where-Object { -not (Test-Path $_.rec) }))
$running = @{}
function Write-Status($msg) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm') $msg" | Out-File -FilePath $status -Encoding utf8 }
while ($queue.Count -gt 0 -or $running.Count -gt 0) {
    foreach ($k in @($running.Keys)) { if ($running[$k].HasExited) { $running.Remove($k) } }
    if ($queue.Count -gt 0 -and $running.Count -lt $MaxWorkers) {
        $j = $queue.Dequeue(); $name = "v2_seq_$($j.case)_$($j.seed)"
        $p = Start-Process -FilePath $py -ArgumentList ("-W ignore banc.py v2_seq $($j.case) $($j.seed) --budget $($j.budget) " + $opts) `
            -WorkingDirectory $b -RedirectStandardOutput (Join-Path $logs "$name.out") `
            -RedirectStandardError (Join-Path $logs "$name.err") -NoNewWindow -PassThru
        $p.PriorityClass = "BelowNormal"; $running[$name] = $p
        continue
    }
    $done = @($jobs | Where-Object { Test-Path $_.rec }).Count
    Write-Status "running: $(@($running.Keys) -join ',') | records: $done/$($jobs.Count) | queued: $($queue.Count)"
    Start-Sleep -Seconds 60
}
$done = @($jobs | Where-Object { Test-Path $_.rec }).Count
Write-Status "FINISHED | records: $done/$($jobs.Count) (a missing record = the job ended on an error: see logs\v2_seq_*.err)"
