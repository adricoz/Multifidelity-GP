# 2026-12-25: reuse test of the effort model on the second profile profile_v5_fort.json. Nine ego_corrige runs of
# run_reprise.py (cases R = resumed from the campaign run c9_ego_corrige_s<seed>, L = from scratch with a 2-point
# top-level start design, F = from scratch, campaign settings), seeds 0, 2, 4, the campaign's code budget B, each run
# followed by its judge (judge_reprise.py under the same profile).
# Queue: R0, L0, F0, R2, L2, F2, R4, L4, F4 within -MaxProcesses processes (run 1 + Workers, judge 1 + JudgeWorkers;
# a job larger than the cap starts only when nothing runs). Every process BelowNormal, 2 BLAS threads.
# A finished run (results\summary.txt) or judge (results\judge.txt) is skipped: relaunching resumes.
# Status: reprise.status (one line, rewritten every 30 s) and reprise.log (events, appended), in this folder; console
# outputs of the jobs in logs\.
#   schtasks /Create /TN "Adri reprise profil" /TR "powershell -NoP -EP Bypass -W Hidden -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\04_reutilisation_profil\launch_reprise.ps1" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri reprise profil"
param([int]$MaxProcesses = 15, [int]$MaxRefit = 3500, [double]$BudgetS = 6181.614, [double]$WallMin = 360, [int]$Workers = 3,
      [int]$JudgeWorkers = 2, [int]$NTop = 2, [string]$Prefix = 'r9',
      [string]$SearchProfile = '../cosa_study/04_reutilisation_profil/profile_v5_fort.json')
# arrays here, not in param(): they do not pass through powershell -File
# the three cases of a seed side by side (same machine load for the cases that are compared), 3 runs at a time:
# a refit of the effort model on ~3400 points takes 20 GB, hence -MaxProcesses 15 and -MaxRefit 3500 (no refit above)
$order = @(@('R', 0), @('L', 0), @('F', 0), @('R', 2), @('L', 2), @('F', 2), @('R', 4), @('L', 4), @('F', 4))
Set-Location $PSScriptRoot
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$statusFile = 'reprise.status'; $logFile = 'reprise.log'
function Set-Status($text) { "$(Get-Date -Format s) $text" | Set-Content $statusFile -Encoding utf8 }
function Write-Log($text) { "$(Get-Date -Format s) $text" | Out-File -Append $logFile -Encoding utf8 }
$job = (Resolve-Path 'job_reprise.ps1').Path
New-Item -ItemType Directory -Force logs | Out-Null

schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace RepriseRuns -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][RepriseRuns.Power]::SetThreadExecutionState([uint32]2147483649)

function Start-Job1($j) {
    $a = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$job`" $($j.Args)"
    $p = Start-Process powershell -ArgumentList $a -WindowStyle Hidden -PassThru
    try { $p.PriorityClass = 'BelowNormal' } catch {}
    Write-Log "start $($j.Name) ($($j.Procs) processes)"
    return $p
}

function Invoke-Queue($jobs) {
    # runs the jobs (Name, Args, Procs, Then = jobs queued after its success) within MaxProcesses; returns the failed
    $pending = [System.Collections.ArrayList]@($jobs); $running = @{}; $failed = @(); $done = 0
    while ($pending.Count -gt 0 -or $running.Count -gt 0) {
        foreach ($j in @($pending)) {
            $used = ($running.Values | ForEach-Object { $_.Job.Procs } | Measure-Object -Sum).Sum
            if (($used + $j.Procs -le $MaxProcesses) -or ($running.Count -eq 0)) {
                $running[$j.Name] = [pscustomobject]@{ Proc = (Start-Job1 $j); Job = $j }
                $pending.Remove($j)
            }
        }
        foreach ($name in @($running.Keys)) {
            $r = $running[$name]
            if ($r.Proc.HasExited) {
                $r.Proc.WaitForExit(); $done++
                Write-Log "end $name exit $($r.Proc.ExitCode)"
                if ($r.Proc.ExitCode -ne 0) { $failed += "$name (exit $($r.Proc.ExitCode))" }
                else { foreach ($t in $r.Job.Then) { [void]$pending.Add($t) } }
                $running.Remove($name)
            }
        }
        Set-Status "running: $(@($running.Keys) -join ', '); done $done; pending $($pending.Count); failed: $($failed -join ', ')"
        Start-Sleep -Seconds 30
    }
    return ,$failed
}

$jobs = @()
foreach ($o in $order) {
    $case, $seed = $o[0], $o[1]
    $name = "${Prefix}_${case}_s$seed"
    $judge = [pscustomobject]@{ Name = "judge_$name"; Procs = 1 + $JudgeWorkers; Then = @()
        Args = "-Kind judge -Name $name -SearchProfile $SearchProfile -JudgeWorkers $JudgeWorkers" }
    $jobs += [pscustomobject]@{ Name = $name; Procs = 1 + $Workers; Then = @($judge)
        Args = "-Kind run -Case $case -Seed $seed -Name $name -SearchProfile $SearchProfile -BudgetS $BudgetS -WallMin $WallMin -Workers $Workers -VppWorkers 0 -NTop $NTop -MaxRefit $MaxRefit" }
}
Write-Log "reprise start: $($jobs.Count) runs, B = $BudgetS s of code, wall $WallMin min, max $MaxProcesses processes, no effort-model refit above $MaxRefit points"
$failed = Invoke-Queue $jobs
Set-Status "reprise done; failed: $($failed -join ', ')"
Write-Log "reprise done; failed: $($failed -join ', ')"
[void][RepriseRuns.Power]::SetThreadExecutionState([uint32]2147483648)
