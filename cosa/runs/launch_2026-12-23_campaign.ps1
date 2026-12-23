# 2026-12-23: the section-search methods compared on the REAL objective, the weighted mean speed over the conditions of
# the search profile (default profiles/profile_v5.json, 9 conditions), RIGID foil, several seeds each, at the SAME
# cumulated CODE time B (start design included), each final section judged (scripts/judge_run.py), and the section each
# run held at B/2 judged too (judge_run.py --at-code-s).
# Step 1: ONE reference run of COSA v2, seed 0, wall limit -RefWallMin (240 min), started only when no other job's
#         python process runs (alone on the machine), -V2Workers code + -V2VppWorkers VPP workers. B = its code time,
#         start design included, validation excluded (run_real_ego.reference_costs "loop_code_s", read from its
#         data/evaluations.csv), unless -BudgetS > 0 is given. It is also the --reference-run of the other methods
#         (problem, codes, start-design costs).
# Step 2: every other run (v2 seeds != 0 with --budget-s B, every seed of the other methods with budget B, wall limit
#         -WallMin as a safety), queued within -MaxProcesses processes; a job is started when its processes fit
#         (a job larger than -MaxProcesses starts only when nothing else runs). After a run: its final judge, then its
#         judge at B/2 (same map folder, so one after the other). Judges of the step-1 run go in the same queue.
# Processes per job: v2 1 + V2Workers + V2VppWorkers; ego_classique, ego_corrige, ego1, ego2 1 + Workers (VPP in the
# main process); montee, ego2_import 1; judge 1 + JudgeWorkers. Every process BelowNormal, 2 BLAS threads.
# A finished run (results/summary.txt) or judge (its .txt) is skipped: relaunching resumes the campaign.
# Status: runs\campaign_2026-12-23.status (one line, rewritten) and runs\campaign_2026-12-23.log (events, appended).
#   schtasks /Create /TN "Adri campaign 9 conditions" /TR "powershell -NoP -EP Bypass -W Hidden -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa\runs\launch_2026-12-23_campaign.ps1" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri campaign 9 conditions"
param([string[]]$Methods = @('v2', 'ego_classique', 'ego_corrige', 'ego1', 'ego2', 'montee'),
      [int[]]$Seeds = @(0, 1, 2, 3, 4), [int]$MaxProcesses = 16, [double]$BudgetS = 0, [double]$RefWallMin = 240,
      [double]$WallMin = 1440, [int]$Workers = 3, [int]$V2Workers = 10, [int]$V2VppWorkers = 6, [int]$JudgeWorkers = 2,
      [string]$SearchProfile = 'profiles/profile_v5.json', [string]$Prefix = 'c9', [string]$StartAfter = '')
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$statusFile = 'runs\campaign_2026-12-23.status'; $logFile = 'runs\campaign_2026-12-23.log'
function Set-Status($text) { "$(Get-Date -Format s) $text" | Set-Content $statusFile -Encoding utf8 }
function Write-Log($text) { "$(Get-Date -Format s) $text" | Out-File -Append $logFile -Encoding utf8 }
$job = (Resolve-Path 'runs\job_2026-12-23_campaign.ps1').Path
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
function Find-Run($name) { Get-ChildItem runs -Directory -Filter "*_$name" | Where-Object { Test-Path "$($_.FullName)\results\summary.txt" } | Sort-Object Name | Select-Object -Last 1 }

if ($StartAfter) {
    $at = if ($StartAfter -match '^\d\d:\d\d$') { [datetime]::ParseExact($StartAfter, 'HH:mm', $null) } else { [datetime]::Parse($StartAfter) }
    if ($StartAfter -match '^\d\d:\d\d$' -and $at -lt (Get-Date).AddMinutes(-1)) { $at = $at.AddDays(1) }
    Set-Status "waiting until $at"
    while ((Get-Date) -lt $at) { Start-Sleep -Seconds 60 }
}
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace CampaignRuns -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][CampaignRuns.Power]::SetThreadExecutionState([uint32]2147483649)

function Start-Job1($j) {
    $a = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$job`" $($j.Args)"
    $p = Start-Process powershell -ArgumentList $a -WindowStyle Hidden -PassThru
    try { $p.PriorityClass = 'BelowNormal' } catch {}
    Write-Log "start $($j.Name) ($($j.Procs) processes)"
    return $p
}

function Judge-Jobs($name, $budget) {
    # final judge first, its B/2 judge queued when it is done (same map folder)
    $common = "-Name $name -JudgeWorkers $JudgeWorkers"
    $mid = [pscustomobject]@{ Name = "judgeB2_$name"; Args = "-Kind judge $common -AtCodeS $([math]::Floor($budget / 2))"; Procs = 1 + $JudgeWorkers; Then = @() }
    return [pscustomobject]@{ Name = "judge_$name"; Args = "-Kind judge $common"; Procs = 1 + $JudgeWorkers; Then = @($mid) }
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

# step 1: the reference run of COSA v2, alone on the machine
$refName = "${Prefix}_v2_s0"
if (-not (Find-Run $refName)) {
    $busy = 'run_real_vpp\.py|run_real_ego\.py|run_real_ascent\.py|judge_run\.py|carte_verite\.py|banc\.py|seq\.py|harness\.py'
    while ($true) {
        $n = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match $busy).Count
        if ($n -eq 0) { break }
        Set-Status "step 1 waiting: $n python processes of other jobs"
        Start-Sleep -Seconds 60
    }
    Set-Status "step 1: reference run $refName (COSA v2, seed 0, wall $RefWallMin min)"
    $ref1 = [pscustomobject]@{ Name = $refName; Procs = 1 + $V2Workers + $V2VppWorkers; Then = @()
        Args = "-Kind run -Method v2 -Seed 0 -Name $refName -SearchProfile $SearchProfile -WallMin $RefWallMin -Workers $V2Workers -VppWorkers $V2VppWorkers" }
    $failed = Invoke-Queue @($ref1)
    if ($failed.Count -gt 0) { Set-Status "step 1 FAILED: $($failed -join ', '): campaign stopped"; [void][CampaignRuns.Power]::SetThreadExecutionState([uint32]2147483648); exit 1 }
}
$refRun = Find-Run $refName
if (-not $refRun) { Set-Status "step 1: no finished run ${refName}: campaign stopped"; exit 1 }
$reference = "runs/$($refRun.Name)"
$B = $BudgetS
if ($B -le 0) {
    $B = [double](& $python -c "import sys; sys.path.insert(0, 'scripts'); from pathlib import Path; from run_real_ego import reference_costs; import json; r = Path(sys.argv[1]); print(reference_costs(r, len(json.loads((r / 'config.json').read_text())['levels']))['loop_code_s'])" $refRun.FullName 2>$null | Select-Object -Last 1)
}
if (-not ($B -gt 0)) { Set-Status "could not read B from ${reference}: campaign stopped"; exit 1 }
Write-Log "B = $B s of code (from $(if ($BudgetS -gt 0) { '-BudgetS' } else { $reference })); reference run $reference"

# step 2: everything else, and the judges
$procs = @{ 'v2' = 1 + $V2Workers + $V2VppWorkers; 'ego_classique' = 1 + $Workers; 'ego_corrige' = 1 + $Workers
            'ego1' = 1 + $Workers; 'ego2' = 1 + $Workers; 'ego2_import' = 1; 'montee' = 1 }
$jobs = @(Judge-Jobs $refName $B)
foreach ($seed in $Seeds) { foreach ($m in $Methods) {
    if ($m -eq 'v2' -and $seed -eq 0) { continue }
    $name = "${Prefix}_${m}_s$seed"
    $w = if ($m -eq 'v2') { "-Workers $V2Workers -VppWorkers $V2VppWorkers" } else { "-Workers $Workers -VppWorkers 0" }
    $args1 = "-Kind run -Method $m -Seed $seed -Name $name -Reference $reference -SearchProfile $SearchProfile -BudgetS $B -WallMin $WallMin $w"
    if ($m -eq 'ego2_import') { $args1 += " -ImportRun $reference" }
    $jobs += [pscustomobject]@{ Name = $name; Args = $args1; Procs = $procs[$m]; Then = @(Judge-Jobs $name $B) }
} }
$failed = Invoke-Queue $jobs
Set-Status "campaign done (B = $B s); failed: $($failed -join ', ')"
Write-Log "campaign done; failed: $($failed -join ', ')"
[void][CampaignRuns.Power]::SetThreadExecutionState([uint32]2147483648)
