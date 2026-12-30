# Equal-cost test on the Kulfan space (2026-12-30): the three methods whose start plan used about the whole code budget
# in launch_kulfan_methods.ps1 (so they never searched), rerun with a start plan that leaves room for a search.
# Same problem as launch_kulfan_methods.ps1: Kulfan space of espace_kulfan.py (half-width 0.3), profile_v5 (9
# conditions), code budget 6181.614 s, seeds 0..4, rigid foil, run_kulfan_methode.py, judge_kulfan.py,
# wall limit 1440 min (safety). The ONLY difference in the method is the start plan (user decisions of 2026-12-30):
#   classique, ego1: --ego-design 60 2 = the plan of the current version ("COSA v3": 60 level-1 speeds + 2 level-2
#     speeds, the first one of each level being the current section), same effort-model seed 256 + 8 (ego1 has none).
#     Cost measured on the kf03 runs of 29/12: classique 36-45 % of the budget, ego1 63-84 % (COSA v3: 26-34 %).
#   v2: --n-design 256 16 instead of 256 64. 16 = the level-2 size that makes the start design cost 30 % of the budget:
#     (0.30 x 6181.614 - 117) / 108, 117 s = 256 level-1 points, 108 s = mean of a level-2 start point over the 320
#     level-2 start points of the five kf03_v2 runs (6522 + 5941 + 8601 + 8395 + 4993 s).
# Run names kf03e_<classique|ego1|v2>_s<seed>. Not rerun: the current version (kf03_M), the ascent (no start plan),
# ego_corrige (with this plan it is the current version with the effort model's memory).
# -NotBefore HH:mm: sleeps until that time today (night launch). -ListOnly: prints the queue and exits.
# MEMORY GATE (30/12, after kf03e_classique_s0 died of a memory error with 4 runs side by side: the machine's commit
# limit, 149 GB, was reached with other users' programs, 29 GB being free without these runs). A job starts only when
# the free commit is at least its need + the needs of the jobs already running + 8 GB left to the others. Needs, GB,
# hand-set: classique 35 (its main process peaked at 10.7 GB during the start plan, 2396 points in the effort model,
# and the arrays grow as the square of that size), v2 16 (4 AVL workers x 1.8 GB + 8 python processes x 0.6 GB + 3 GB for the main one, to be measured on kf03e_v2_s0),
# ego1 10 (4 python + 3 AVL), judge 8. While the memory is missing the job waits (one log line per hour).
# v2 PARALLEL WORKERS (30/12 23:50): 4 code + 3 VPP workers instead of the 10 + 6 of launch_kulfan_methods.ps1. With
# 10 + 6 its need (35 GB) never fitted in the 26-29 GB of free commit: 9 h of waiting. The workers only run the same
# calls side by side (CodeRunner, VPPPool): the method and its code budget are unchanged, the wall time is longer.
# Order: all ego1, then all v2, then all classique (the long ones last).
# Queue (as launch_kulfan_methods.ps1): at most 16 processes and 4 runs side by side; a run's judge is queued when the run succeeds, one judge at a time. A finished run
# (results\summary.txt) or judge (results\judge.txt) is skipped: relaunching resumes. Events: kulfan_equitable.log.
#   schtasks /Create /TN "Adri kulfan equitable" /TR "powershell -NoP -EP Bypass -W Hidden -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\05_espace_kulfan\launch_kulfan_equitable.ps1 -NotBefore 19:00" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri kulfan equitable"
param([string]$NotBefore = '', [switch]$ListOnly, [string]$RunsDir = '..\..\cosa\runs', [string[]]$Methods = @('ego1', 'v2', 'classique'),
      [int[]]$Seeds = @(0, 1, 2, 3, 4), [int]$MaxProcesses = 16, [int]$MaxRuns = 4, [double]$ReserveGB = 8)
Set-Location $PSScriptRoot
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'          # inherited by the python processes
$env:OMP_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'; $env:KULFAN_HALF_WIDTH = '0.3'
$python = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
$runs = (Resolve-Path $RunsDir).Path
$logs = (New-Item -ItemType Directory -Force logs).FullName
$B = '6181.614'
$P5 = 'profiles/profile_v5.json'
function Write-Log($text) { "$(Get-Date -Format s) $text" | Out-File -Append kulfan_equitable.log -Encoding utf8 }
function Find-Done($name) { Get-ChildItem $runs -Directory -Filter "*_$name" | Where-Object { Test-Path "$($_.FullName)\results\summary.txt" } | Sort-Object Name | Select-Object -Last 1 }

function Run-Args($m, $seed, $name) {
    $common = "--search-profile $P5 --seed $seed --time-limit-min 1440 --name $name --budget-s $B"
    switch ($m) {
        'classique' { "ego --method ego_classique $common --workers 3 --vpp-workers 0 --ego-design 60 2" }
        'ego1'      { "ego --method ego1 $common --workers 3 --vpp-workers 0 --ego-design 60 2" }
        'v2'        { "v2 --loop v2 --search-box runs/2026-11-26_1221_section_pca_free_ixxv095 --k 10 --ixx-v-rule neutral_fibre " +
                      "--ixx-v-factor 1.0 --levels nf_llt avl --costs 1 6 --profile $P5 --radius 1.0 --min-gain 0.002 " +
                      "--screen-seed $(197583743 + $seed) --xtr 0.03 --no-xtr-fallback --vpp exact --n-design 256 16 " +
                      "--workers 4 --vpp-workers 3 $common" }
    }
}
$procs = @{ 'classique' = 4; 'ego1' = 4; 'v2' = 8 }
$need = @{ 'classique' = 35; 'ego1' = 10; 'v2' = 16 }       # GB of committed memory (header)
function Get-FreeCommitGB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB, 1) }

function Judge-Job($name) { [pscustomobject]@{ Name = "judge_$name"; Run = $name; Judge = $true; Procs = 3; Need = 8; Then = @() } }
$jobs = @(); $skipped = @()
foreach ($m in $Methods) { foreach ($seed in $Seeds) {
    $name = "kf03e_${m}_s$seed"
    $done = Find-Done $name
    if ($done) {
        $skipped += $name
        if (-not (Test-Path "$($done.FullName)\results\judge.txt")) { $jobs += Judge-Job $name }
        continue
    }
    $jobs += [pscustomobject]@{ Name = $name; Run = $name; Judge = $false; Procs = $procs[$m]; Need = $need[$m]; Args = (Run-Args $m $seed $name)
                                Then = @(Judge-Job $name) }
} }
if ($ListOnly) { $jobs | ForEach-Object { "$($_.Name) [$($_.Procs) processes, $($_.Need) GB] $($_.Args)" }; "skipped: $($skipped -join ', ')"; "free commit $(Get-FreeCommitGB) GB"; exit 0 }

schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace KulfanEquitable -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][KulfanEquitable.Power]::SetThreadExecutionState([uint32]2147483649)
if ($NotBefore) {
    $at = [datetime]::Today.Add([timespan]::Parse($NotBefore))
    if ((Get-Date) -lt $at) { Write-Log "waiting until $NotBefore"; Start-Sleep -Seconds ([int]($at - (Get-Date)).TotalSeconds) }
}
Write-Log "queue: $($jobs.Count) jobs; skipped (finished): $($skipped -join ', ')"

function Start-One($j) {
    if ($j.Judge) {
        $run = Find-Done $j.Run
        if (-not $run) { return $null }
        $a = "-W ignore judge_kulfan.py `"$($run.FullName)`" --map `"$($run.FullName)\results\judge_map`" --workers 2 --hours 3"
    } else { $a = "-W ignore run_kulfan_methode.py $($j.Args)" }
    $p = Start-Process $python -ArgumentList $a -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "$logs\$($j.Name).out" -RedirectStandardError "$logs\$($j.Name).err"
    $null = $p.Handle                                            # keeps the exit code readable after the process ends
    Write-Log "start $($j.Name) (pid $($p.Id), $($j.Procs) processes, free commit $(Get-FreeCommitGB) GB)"
    return $p
}

$pending = [System.Collections.ArrayList]@($jobs); $running = @{}; $script:failed = @(); $lastWait = [datetime]::MinValue
while ($pending.Count -gt 0 -or $running.Count -gt 0) {
    foreach ($j in @($pending)) {
        $used = ($running.Values | ForEach-Object { $_.Job.Procs } | Measure-Object -Sum).Sum
        $nRuns = @($running.Values | Where-Object { -not $_.Job.Judge }).Count
        $judging = @($running.Values | Where-Object { $_.Job.Judge }).Count
        $fits = ($used + $j.Procs -le $MaxProcesses) -or ($running.Count -eq 0)
        if (-not $fits -or ($j.Judge -and $judging -ge 1) -or (-not $j.Judge -and $nRuns -ge $MaxRuns)) { continue }
        $free = Get-FreeCommitGB
        $wanted = $j.Need + $ReserveGB + ($running.Values | ForEach-Object { $_.Job.Need } | Measure-Object -Sum).Sum
        if ($free -lt $wanted) {
            if (((Get-Date) - $lastWait).TotalMinutes -ge 60) { Write-Log "memory: $($j.Name) waits (free commit $free GB, wanted $wanted GB)"; $lastWait = Get-Date }
            continue
        }
        $p = Start-One $j
        $pending.Remove($j)
        if ($p) { $running[$j.Name] = [pscustomobject]@{ Proc = $p; Job = $j } }
        else { Write-Log "judge $($j.Name): no finished run"; $script:failed += $j.Name }
    }
    foreach ($name in @($running.Keys)) {
        $r = $running[$name]
        if ($r.Proc.HasExited) {
            $r.Proc.WaitForExit()
            Write-Log "end $name exit $($r.Proc.ExitCode)"
            if ($r.Proc.ExitCode -ne 0) { $script:failed += $name } else { foreach ($t in $r.Job.Then) { [void]$pending.Add($t) } }
            $running.Remove($name)
        }
    }
    Start-Sleep -Seconds 30
}
Write-Log "kulfan equitable done; failed: $($script:failed -join ', ')"
[void][KulfanEquitable.Power]::SetThreadExecutionState([uint32]2147483648)
