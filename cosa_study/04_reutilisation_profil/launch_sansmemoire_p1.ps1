# 2026-12-28: the current version (run_reprise.py case L, start design 60 + 2, --no-memory) on the profile of the
# campaign of 2026-12-23 (profiles/profile_v5.json, 9 conditions), seeds 0..4, same code budget and workers as the
# campaign's ego_corrige runs, each final section judged exactly as in the campaign (scripts/judge_run.py, map folder
# <run>/results/judge_map), to place this version in the campaign's table. RIGID foil.
# PROMISE, written before the measure (12.5425 kt is hand-set: the lowest judged level-2 speed of the campaign runs
# counted in its leading group, ego_classique seed 0):
#   on each of the 5 seeds, the run ends at a judged level-2 speed >= 12.5425 kt.
# Kept or not kept seed by seed, nothing tuned afterwards. Reported, not promised: the place among the campaign's
# methods seed by seed, code time, wall time, fixed-point rounds.
# Two waves so that at most ~12 processes run (shared machine): seeds 0, 1, 2 side by side; then seeds 3, 4 side by
# side while the judges of the first wave run one after the other; then the judges of the second wave.
# A finished run (cosa\runs\*_p1_M_s<seed> with results\summary.txt) or judge (results\judge.txt) is skipped.
# Events: sansmemoire_p1.log.
#   schtasks /Create /TN "Adri sans memoire p1" /TR "powershell -NoP -EP Bypass -W Hidden -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\04_reutilisation_profil\launch_sansmemoire_p1.ps1" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri sans memoire p1"
$waves = @(@(0, 1, 2), @(3, 4))
$nTop = 2
$searchProfile = 'profiles/profile_v5.json'
Set-Location $PSScriptRoot
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'          # inherited by the python processes
$env:OMP_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'
$python = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
$cosa = (Resolve-Path '..\..\cosa').Path
$runs = "$cosa\runs"
$logs = (New-Item -ItemType Directory -Force logs).FullName
function Write-Log($text) { "$(Get-Date -Format s) $text" | Out-File -Append sansmemoire_p1.log -Encoding utf8 }
function Find-Done($filter) { Get-ChildItem $runs -Directory -Filter $filter | Where-Object { Test-Path "$($_.FullName)\results\summary.txt" } | Sort-Object Name | Select-Object -Last 1 }
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace SansMemoireP1 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][SansMemoireP1.Power]::SetThreadExecutionState([uint32]2147483649)
$script:failed = @()

function Start-Wave($seeds) {
    $started = @()
    foreach ($seed in $seeds) {
        $name = "p1_M_s$seed"
        if (Find-Done "*_$name") { Write-Log "skip run $name (finished)"; continue }
        $arguments = "-W ignore run_reprise.py --case L --n-top-speeds $nTop --no-memory --search-profile $searchProfile --seed $seed " +
                     "--workers 3 --vpp-workers 0 --time-limit-min 360 --budget-s 6181.614 --name $name --max-refit-size 3500"
        $p = Start-Process $python -ArgumentList $arguments -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput "$logs\$name.out" -RedirectStandardError "$logs\$name.err"
        $null = $p.Handle                                        # keeps the exit code readable after the process ends
        Write-Log "start run $name (pid $($p.Id))"
        $started += , @($name, $p)
    }
    return , $started
}

function Wait-Wave($started) {
    foreach ($s in $started) {
        $s[1].WaitForExit()
        Write-Log "end run $($s[0]) exit $($s[1].ExitCode)"
        if ($s[1].ExitCode -ne 0) { $script:failed += "run $($s[0])" }
    }
}

function Invoke-Judges($seeds) {
    foreach ($seed in $seeds) {
        $name = "p1_M_s$seed"
        $run = Find-Done "*_$name"
        if (-not $run) { continue }
        if (Test-Path "$($run.FullName)\results\judge.txt") { Write-Log "skip judge $name (done)"; continue }
        Write-Log "start judge $name"
        # the campaign's judge call (cosa\runs\job_2026-12-23_campaign.ps1), from cosa\
        $arguments = "-W ignore scripts\judge_run.py `"$($run.FullName)`" --map `"$($run.FullName)\results\judge_map`" --workers 2 --hours 3"
        $p = Start-Process $python -ArgumentList $arguments -WorkingDirectory $cosa -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput "$logs\judge_$name.out" -RedirectStandardError "$logs\judge_$name.err"
        $null = $p.Handle
        $p.WaitForExit()
        Write-Log "end judge $name exit $($p.ExitCode)"
        if ($p.ExitCode -ne 0) { $script:failed += "judge $name" }
    }
}

$first = Start-Wave $waves[0]
Wait-Wave $first
$second = Start-Wave $waves[1]
Invoke-Judges $waves[0]
Wait-Wave $second
Invoke-Judges $waves[1]
Write-Log "sans memoire p1 done; failed: $($script:failed -join ', ')"
[void][SansMemoireP1.Power]::SetThreadExecutionState([uint32]2147483648)
