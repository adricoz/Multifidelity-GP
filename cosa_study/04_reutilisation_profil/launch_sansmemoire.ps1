# 2026-12-28: reference WITHOUT MEMORY (run_reprise.py --no-memory on case L): the effort model forgets between sections
# (seed design + the section's own code rounds). Seeds 0, 2, 4 side by side, same arguments as the L runs of 2026-12-26
# (budget, wall limit, workers, refit cap, second profile, start design 60 + 2), then their judges one after the other.
# PROMISE, written before the measure (the 0.0035 kt is the spread of the three judged L runs, taken as the bar by hand):
#   on each of the 3 seeds, the run without memory ends at a judged level-2 speed >= that of the L run of the same seed
#   minus 0.0035 kt. Kept or not kept seed by seed, nothing tuned afterwards. Reported, not promised: fixed-point rounds
#   per section, code time, wall time.
# A finished run (cosa\runs\*_r9_M_s<seed> with results\summary.txt) is skipped. Events: sansmemoire.log.
#   schtasks /Create /TN "Adri sans memoire" /TR "powershell -NoP -EP Bypass -W Hidden -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\04_reutilisation_profil\launch_sansmemoire.ps1" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri sans memoire"
$seeds = 0, 2, 4
$nTop = 2
$searchProfile = '../cosa_study/04_reutilisation_profil/profile_v5_fort.json'
Set-Location $PSScriptRoot
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'          # inherited by the python processes
$env:OMP_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'
$python = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
$runs = (Resolve-Path '..\..\cosa\runs').Path
New-Item -ItemType Directory -Force logs | Out-Null
function Write-Log($text) { "$(Get-Date -Format s) $text" | Out-File -Append sansmemoire.log -Encoding utf8 }
function Find-Done($filter) { Get-ChildItem $runs -Directory -Filter $filter | Where-Object { Test-Path "$($_.FullName)\results\summary.txt" } | Sort-Object Name | Select-Object -Last 1 }
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace SansMemoire -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][SansMemoire.Power]::SetThreadExecutionState([uint32]2147483649)

$started = @()
foreach ($seed in $seeds) {
    $name = "r9_M_s$seed"
    if (Find-Done "*_$name") { Write-Log "skip run $name (finished)"; continue }
    $arguments = "-W ignore run_reprise.py --case L --n-top-speeds $nTop --no-memory --search-profile $searchProfile --seed $seed " +
                 "--workers 3 --vpp-workers 0 --time-limit-min 360 --budget-s 6181.614 --name $name --max-refit-size 3500"
    $p = Start-Process $python -ArgumentList $arguments -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "logs\$name.out" -RedirectStandardError "logs\$name.err"
    $null = $p.Handle                                            # keeps the exit code readable after the process ends
    Write-Log "start run $name (pid $($p.Id))"
    $started += , @($name, $p)
}
$failed = @()
foreach ($s in $started) {
    $s[1].WaitForExit()
    Write-Log "end run $($s[0]) exit $($s[1].ExitCode)"
    if ($s[1].ExitCode -ne 0) { $failed += "run $($s[0])" }
}
foreach ($seed in $seeds) {
    $name = "r9_M_s$seed"
    if (-not (Find-Done "*_$name")) { continue }
    Write-Log "start judge $name"
    & powershell -NoProfile -ExecutionPolicy Bypass -File job_reprise.ps1 -Kind judge -Case L -Seed $seed -Name $name `
        -SearchProfile $searchProfile -JudgeWorkers 2
    Write-Log "end judge $name exit $LASTEXITCODE"
    if ($LASTEXITCODE -ne 0) { $failed += "judge $name" }
}
Write-Log "sans memoire done; failed: $($failed -join ', ')"
[void][SansMemoire.Power]::SetThreadExecutionState([uint32]2147483648)
