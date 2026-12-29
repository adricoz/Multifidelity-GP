# 2026-12-28: the current version (run_reprise.py case L, start design 60 + 2, --no-memory) on the NEW search space of
# espace_kulfan.py (10 Kulfan weights 5 + 5, z = c - c_Intens in [-0.3, 0.3]^10, acceptable = no crossing + Ixx/v
# neutral_fibre >= 1.0 x Intens + NeuralFoil confidence >= 0.9), through run_kulfan.py, on the profile of the campaign
# of 2026-12-23 (profiles/profile_v5.json, 9 conditions), seeds 0..4, same code budget and workers as the p1 runs
# (launch_sansmemoire_p1.ps1), each final section judged as in the campaign (judge_run.py through judge_kulfan.py,
# map folder <run>/results/judge_map). RIGID foil.
# PROMISE, written before the measure:
#   on each of the 5 seeds, the judged level-2 speed of the final section is at least 12.5540 kt (hand-set: the lowest
#   judged speed of the five p1_M runs of 2026-12-28, same version on the 10 PCA scores).
# Kept or not kept seed by seed, nothing tuned afterwards.
# Two waves so that at most ~12 processes run (shared machine): seeds 0, 1, 2 side by side; then seeds 3, 4 side by
# side while the judges of the first wave run one after the other; then the judges of the second wave.
# Box half-width 0.3 (KULFAN_HALF_WIDTH): chosen from mesure_largeur.py (mesures/largeur.csv, seed designs of 256 level-1
# and 16 level-2 points): level-1 code failures 0/256 at 0.1 and 0.15, 1/256 at 0.2 and 0.3, 14/256 at 0.5, 113/256
# at 1.0 (the user's first choice; its short trial left the EGO stuck); level 2: 0/16 up to 0.3, 2/16 at 0.5. 0.3 is the
# largest measured half-width before the failures take off; hand-picked on that measure, to be confirmed by the user.
# A finished run (cosa\runs\*_kf03_M_s<seed> with results\summary.txt) or judge (results\judge.txt) is skipped.
# Events: kulfan.log.
#   schtasks /Create /TN "Adri kulfan" /TR "powershell -NoP -EP Bypass -W Hidden -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\05_espace_kulfan\launch_kulfan.ps1" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri kulfan"
$waves = @(@(0, 1, 2), @(3, 4))
$nTop = 2
$searchProfile = 'profiles/profile_v5.json'
Set-Location $PSScriptRoot
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'          # inherited by the python processes
$env:KULFAN_HALF_WIDTH = '0.3'
$env:OMP_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'
$python = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
$cosa = (Resolve-Path '..\..\cosa').Path
$runs = "$cosa\runs"
$logs = (New-Item -ItemType Directory -Force logs).FullName
function Write-Log($text) { "$(Get-Date -Format s) $text" | Out-File -Append kulfan.log -Encoding utf8 }
function Find-Done($filter) { Get-ChildItem $runs -Directory -Filter $filter | Where-Object { Test-Path "$($_.FullName)\results\summary.txt" } | Sort-Object Name | Select-Object -Last 1 }
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace Kulfan -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Kulfan.Power]::SetThreadExecutionState([uint32]2147483649)
$script:failed = @()

function Start-Wave($seeds) {
    $started = @()
    foreach ($seed in $seeds) {
        $name = "kf03_M_s$seed"
        if (Find-Done "*_$name") { Write-Log "skip run $name (finished)"; continue }
        $arguments = "-W ignore run_kulfan.py --case L --n-top-speeds $nTop --no-memory --search-profile $searchProfile --seed $seed " +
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
        $name = "kf03_M_s$seed"
        $run = Find-Done "*_$name"
        if (-not $run) { continue }
        if (Test-Path "$($run.FullName)\results\judge.txt") { Write-Log "skip judge $name (done)"; continue }
        Write-Log "start judge $name"
        # the campaign's judge call (judge_run.py, map <run>\results\judge_map) through judge_kulfan.py: Kulfan decoding
        $arguments = "-W ignore judge_kulfan.py `"$($run.FullName)`" --map `"$($run.FullName)\results\judge_map`" --workers 2 --hours 3"
        $p = Start-Process $python -ArgumentList $arguments -WindowStyle Hidden -PassThru `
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
Write-Log "kulfan done; failed: $($script:failed -join ', ')"
[void][Kulfan.Power]::SetThreadExecutionState([uint32]2147483648)
