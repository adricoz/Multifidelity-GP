# Step 2 of the Kulfan study: the other methods of the 2026-12-23 campaign (cosa\runs\launch_2026-12-23_campaign.ps1 and
# job_2026-12-23_campaign.ps1, their command lines, workers and wall limits) on the Kulfan space of step 1
# (espace_kulfan.py, half-width 0.3 through KULFAN_HALF_WIDTH), profile_v5 (9 conditions), code budget 6181.614 s,
# seeds 0..4, through run_kulfan_methode.py; each final section judged by judge_kulfan.py (map <run>\results\judge_map).
# Methods (tags): corrige = run_real_ego ego_corrige, classique = ego_classique, ego1 = ego1 (3 code workers, VPP in the
# main process, 4 processes); v2 = run_real_vpp --loop v2 (10 code + 6 VPP workers, 17 processes); montee =
# run_real_ascent (1 process, WITHOUT the NeuralFoil-confidence condition: user decision). Wall limit 1440 min (safety,
# as the campaign). Not run: ego2, ego2_import (set aside), the campaign's judge at B/2 (judge_kulfan has no --at-code-s).
# Differences from the campaign: run_kulfan_methode.py docstring, and for every v2 seed the budget B (the campaign's v2
# seed 0 was the budget-free reference run, wall 240 min).
# GATE: starts nothing until kulfan.log (step 1) holds "kulfan done; failed: " with an EMPTY failed list (case-sensitive)
# AND the five cosa\runs\*_kf03_M_s<seed> folders have results\judge.txt; a non-empty failed list closes the gate (logged,
# exit). Polls every 5 min, one log line per hour. -GateOnly [-GateLog <log>] [-RunsDir <runs folder>]: test the gate,
# print open / closed / waiting, exit (nothing started).
# Queue (the campaign's rule): at most 16 processes and 4 runs side by side, a job larger than 16 processes (v2) starts
# only when nothing else runs; a run's judge is queued when the run succeeds, one judge at a time (3 processes).
# A finished run (results\summary.txt) or judge (results\judge.txt) is skipped: relaunching resumes. Events:
# kulfan_methods.log.
#   schtasks /Create /TN "Adri kulfan methodes" /TR "powershell -NoP -EP Bypass -W Hidden -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\05_espace_kulfan\launch_kulfan_methods.ps1" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri kulfan methodes"
param([string]$GateLog = 'kulfan.log', [switch]$GateOnly, [string]$RunsDir = '..\..\cosa\runs', [string[]]$Methods = @('montee', 'corrige', 'classique', 'ego1', 'v2'),
      [int[]]$Seeds = @(0, 1, 2, 3, 4), [int]$MaxProcesses = 16, [int]$MaxRuns = 4)
Set-Location $PSScriptRoot
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'          # inherited by the python processes
$env:OMP_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'; $env:KULFAN_HALF_WIDTH = '0.3'
$python = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
$runs = (Resolve-Path $RunsDir).Path
$logs = (New-Item -ItemType Directory -Force logs).FullName
$B = '6181.614'
$P5 = 'profiles/profile_v5.json'
function Write-Log($text) { "$(Get-Date -Format s) $text" | Out-File -Append kulfan_methods.log -Encoding utf8 }
function Find-Done($name) { Get-ChildItem $runs -Directory -Filter "*_$name" | Where-Object { Test-Path "$($_.FullName)\results\summary.txt" } | Sort-Object Name | Select-Object -Last 1 }

function Get-Gate($log) {
    # 'open', 'closed' or 'waiting' (header)
    if (-not (Test-Path $log)) { return 'waiting' }
    $line = @(Get-Content $log -Encoding utf8 | Where-Object { $_ -cmatch 'kulfan done; failed: ' }) | Select-Object -Last 1
    if (-not $line) { return 'waiting' }
    if (($line -csplit 'kulfan done; failed: ', 2)[1].Trim()) { return 'closed' }
    foreach ($seed in 0..4) {
        $run = Find-Done "kf03_M_s$seed"
        if (-not $run -or -not (Test-Path "$($run.FullName)\results\judge.txt")) { return 'waiting' }
    }
    return 'open'
}

if ($GateOnly) { Get-Gate $GateLog; exit 0 }
$gate = Get-Gate $GateLog; $since = Get-Date
while ($gate -eq 'waiting') {
    if (((Get-Date) - $since).TotalMinutes -ge 60 -or -not $logged) { Write-Log "gate: waiting for step 1"; $since = Get-Date; $logged = $true }
    Start-Sleep -Seconds 300
    $gate = Get-Gate $GateLog
}
if ($gate -eq 'closed') { Write-Log 'gate closed: step 1 failed'; exit 1 }
Write-Log 'gate open: step 1 done without failure'
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace KulfanMethods -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][KulfanMethods.Power]::SetThreadExecutionState([uint32]2147483649)

function Run-Args($m, $seed, $name) {
    $common = "--search-profile $P5 --seed $seed --time-limit-min 1440 --name $name --budget-s $B"
    switch ($m) {
        'corrige'   { "ego --method ego_corrige $common --workers 3 --vpp-workers 0" }
        'classique' { "ego --method ego_classique $common --workers 3 --vpp-workers 0" }
        'ego1'      { "ego --method ego1 $common --workers 3 --vpp-workers 0" }
        'montee'    { "montee $common" }
        'v2'        { "v2 --loop v2 --search-box runs/2026-11-26_1221_section_pca_free_ixxv095 --k 10 --ixx-v-rule neutral_fibre " +
                      "--ixx-v-factor 1.0 --levels nf_llt avl --costs 1 6 --profile $P5 --radius 1.0 --min-gain 0.002 " +
                      "--screen-seed $(197583743 + $seed) --xtr 0.03 --no-xtr-fallback --vpp exact --n-design 256 64 " +
                      "--workers 10 --vpp-workers 6 $common" }
    }
}
$procs = @{ 'corrige' = 4; 'classique' = 4; 'ego1' = 4; 'montee' = 1; 'v2' = 17 }

function Judge-Job($name) { [pscustomobject]@{ Name = "judge_$name"; Run = $name; Judge = $true; Procs = 3; Then = @() } }
$jobs = @()
foreach ($seed in $Seeds) { foreach ($m in $Methods) {
    $name = "kf03_${m}_s$seed"
    $done = Find-Done $name
    if ($done) {
        Write-Log "skip run $name (finished)"
        if (-not (Test-Path "$($done.FullName)\results\judge.txt")) { $jobs += Judge-Job $name }
        continue
    }
    $jobs += [pscustomobject]@{ Name = $name; Run = $name; Judge = $false; Procs = $procs[$m]; Args = (Run-Args $m $seed $name)
                                Then = @(Judge-Job $name) }
} }

function Start-One($j) {
    if ($j.Judge) {
        $run = Find-Done $j.Run
        if (-not $run) { return $null }
        $a = "-W ignore judge_kulfan.py `"$($run.FullName)`" --map `"$($run.FullName)\results\judge_map`" --workers 2 --hours 3"
    } else { $a = "-W ignore run_kulfan_methode.py $($j.Args)" }
    $p = Start-Process $python -ArgumentList $a -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "$logs\$($j.Name).out" -RedirectStandardError "$logs\$($j.Name).err"
    $null = $p.Handle                                            # keeps the exit code readable after the process ends
    Write-Log "start $($j.Name) (pid $($p.Id), $($j.Procs) processes)"
    return $p
}

$pending = [System.Collections.ArrayList]@($jobs); $running = @{}; $script:failed = @()
while ($pending.Count -gt 0 -or $running.Count -gt 0) {
    foreach ($j in @($pending)) {
        $used = ($running.Values | ForEach-Object { $_.Job.Procs } | Measure-Object -Sum).Sum
        $nRuns = @($running.Values | Where-Object { -not $_.Job.Judge }).Count
        $judging = @($running.Values | Where-Object { $_.Job.Judge }).Count
        $fits = ($used + $j.Procs -le $MaxProcesses) -or ($running.Count -eq 0)
        if (-not $fits -or ($j.Judge -and $judging -ge 1) -or (-not $j.Judge -and $nRuns -ge $MaxRuns)) { continue }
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
Write-Log "kulfan methods done; failed: $($script:failed -join ', ')"
[void][KulfanMethods.Power]::SetThreadExecutionState([uint32]2147483648)
