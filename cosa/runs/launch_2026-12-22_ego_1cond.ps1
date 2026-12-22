# 2026-12-22: the three reference methods on the one-condition problem of the loops' reference run
# 2026-12-20_0721_v2_1cond_free_nf100 (free domain, k 10, Ixx/v >= 1.0 x current with v = neutral fibre, RIGID exact VPP,
# TWA 80 / TWS 10.5): ego_classique, ego_corrige (scripts/run_real_ego.py), montee (scripts/run_real_ascent.py),
# 3 seeds each; same budget for all, 8652 s of cumulated code time with the start design (the reference's loop),
# wall limit 6 h; each run's final section judged after it (scripts/judge_run.py, its own map folder).
# Processes per job (run, then its judge): EGO run = 1 main + 2 code workers (VPP solves in the main process), judge =
# 1 + 2 workers -> 3; montee = 1 process (its judge too: codes in its process). The jobs run in parallel within -MaxProcesses
# (default 16): 4 EGO + 3 montee at once (15), the last 2 EGO when slots free. Workers BelowNormal, 2 BLAS threads.
# Order: smokes (3 in parallel, 7 processes; skipped once their records exist), then the 9 jobs if all passed.
# A run whose final record (results/summary.txt) exists is skipped, a judge whose results/judge.txt exists too:
# relaunching resumes the queue. Status (one line, rewritten): runs\ego_1cond.status
#   -StartAfter '00:55' : no start before that time (next occurrence of HH:mm, or 'yyyy-MM-dd HH:mm')
#   -MaxOther 2         : then waits until fewer than this many python processes of OTHER jobs remain
#                         (banc.py, seq.py, harness.py, carte_verite.py, run_real_vpp.py), 12 h at most
#   -SmokeOnly          : the smokes only
# Independent of any session:
#   schtasks /Create /TN "Adri ego 1 condition" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa\runs\launch_2026-12-22_ego_1cond.ps1 -StartAfter 00:55" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri ego 1 condition"
param([switch]$SmokeOnly, [string]$StartAfter = '', [int]$MaxOther = 2, [int]$MaxProcesses = 16)
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$statusFile = 'runs\ego_1cond.status'
function Set-Status($text) { "$(Get-Date -Format s) $text" | Set-Content $statusFile -Encoding utf8 }
$job = (Resolve-Path 'runs\job_2026-12-22_ego.ps1').Path

if ($StartAfter) {
    $at = if ($StartAfter -match '^\d\d:\d\d$') { [datetime]::ParseExact($StartAfter, 'HH:mm', $null) } else { [datetime]::Parse($StartAfter) }
    if ($StartAfter -match '^\d\d:\d\d$' -and $at -lt (Get-Date).AddMinutes(-1)) { $at = $at.AddDays(1) }
    Set-Status "waiting until $at"
    while ((Get-Date) -lt $at) { Start-Sleep -Seconds 60 }
}
$busy = 'banc\.py|seq\.py|harness\.py|carte_verite\.py|run_real_vpp\.py'
for ($i = 0; $i -lt 720; $i++) {
    $n = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match $busy).Count
    if ($n -lt $MaxOther) { break }
    Set-Status "waiting: $n python processes of other jobs"
    Start-Sleep -Seconds 60
}
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace EgoRuns -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][EgoRuns.Power]::SetThreadExecutionState([uint32]2147483649)

function Invoke-Jobs($jobs) {
    # runs the jobs (Name, Method, Seed, Extra, Procs) within MaxProcesses; returns the failed names
    $pending = [System.Collections.ArrayList]@($jobs); $running = @{}; $failed = @(); $done = 0
    while ($pending.Count -gt 0 -or $running.Count -gt 0) {
        foreach ($j in @($pending)) {
            $used = ($running.Values | ForEach-Object { $_.Procs } | Measure-Object -Sum).Sum
            if ($used + $j.Procs -le $MaxProcesses) {
                $a = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$job`" -Method $($j.Method) -Seed $($j.Seed) -Name $($j.Name)"
                if ($j.Extra) { $a += " -Extra `"$($j.Extra)`"" }
                if ($j.Procs -eq 1) { $a += " -JudgeWorkers 1" }
                $p = Start-Process powershell -ArgumentList $a -WindowStyle Hidden -PassThru
                try { $p.PriorityClass = 'BelowNormal' } catch {}
                $running[$j.Name] = [pscustomobject]@{ Proc = $p; Procs = $j.Procs }
                $pending.Remove($j)
            }
        }
        foreach ($name in @($running.Keys)) {
            $p = $running[$name].Proc
            if ($p.HasExited) {
                $p.WaitForExit(); $done++
                if ($p.ExitCode -ne 0) { $failed += "$name (exit $($p.ExitCode))" }
                $running.Remove($name)
            }
        }
        Set-Status "running: $(@($running.Keys) -join ', '); done $done / $($jobs.Count); pending $($pending.Count); failed: $($failed -join ', ')"
        Start-Sleep -Seconds 30
    }
    return ,$failed
}

$methods = @('ego_classique', 'ego_corrige', 'montee')
$procs = @{ 'ego_classique' = 3; 'ego_corrige' = 3; 'montee' = 1 }    # montee's judge runs in its one process
$smokes = $methods | ForEach-Object { [pscustomobject]@{ Name = "smoke_${_}_1cond"; Method = $_; Seed = 0; Extra = '--smoke'; Procs = $procs[$_] } }
$failed = Invoke-Jobs $smokes
if ($SmokeOnly -or $failed.Count -gt 0) {
    if ($failed.Count -gt 0) { Set-Status "smoke(s) failed: $($failed -join ', '): long runs NOT started" } else { Set-Status 'smokes done' }
    [void][EgoRuns.Power]::SetThreadExecutionState([uint32]2147483648)
    exit
}
$jobs = foreach ($seed in 0, 1, 2) { foreach ($m in $methods) {
    [pscustomobject]@{ Name = "${m}_1cond_s$seed"; Method = $m; Seed = $seed; Extra = '--time-limit-min 360'; Procs = $procs[$m] } } }
$failed = Invoke-Jobs $jobs
Set-Status "queue done; failed: $($failed -join ', ')"
[void][EgoRuns.Power]::SetThreadExecutionState([uint32]2147483648)
