# 2026-12-22: the three reference methods on the one-condition problem of the loops' reference runs
# (2026-12-20_0721_v2_1cond_free_nf100: free domain, k 10, Ixx/v >= 1.0 x current with v = neutral fibre, RIGID exact
# VPP, TWA 80 / TWS 10.5, 2 h wall, 10 code workers + 6 VPP workers, code-time budget = the reference's loop code time):
#   ego_classique, ego_corrige (scripts/run_real_ego.py), montee (scripts/run_real_ascent.py), 3 seeds each, one run
#   after the other (a run uses up to 16 processes), seed by seed; each run's final section judged after it
#   (scripts/judge_run.py: carte_verite.py --named-json in cosa_study/01_ameliorations_cosa/carte_juge, 6 workers).
#   -SmokeOnly : the three smokes only.
#   default    : waits until the other campaigns of this machine have ended (banc.py, seq.py, harness.py,
#                carte_verite.py, run_real_vpp.py: at most 12 h), the three smokes, then the 9 runs if all passed.
# Independent of any session.
#   schtasks /Create /TN "Adri ego 1 condition" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File <this file>" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri ego 1 condition"
param([switch]$SmokeOnly)
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$status = 'runs\ego_1cond.status'
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
$ref = 'runs/2026-12-20_0721_v2_1cond_free_nf100'
$busy = 'banc\.py|seq\.py|harness\.py|carte_verite\.py|run_real_vpp\.py'
for ($i = 0; $i -lt 720 -and @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match $busy).Count -gt 0; $i++) { Start-Sleep -Seconds 60 }
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace EgoRuns -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][EgoRuns.Power]::SetThreadExecutionState([uint32]2147483649)

function Invoke-Method($method, $seed, $name, [switch]$Smoke) {
    $extra = @()
    if ($Smoke) { $extra = @('--smoke') }
    if ($method -eq 'montee') {
        & $python scripts\run_real_ascent.py --reference-run $ref --seed $seed --name $name @extra *> "runs\$name.out"
    } else {
        & $python scripts\run_real_ego.py --method $method --reference-run $ref --seed $seed --name $name @extra *> "runs\$name.out"
    }
    return $LASTEXITCODE
}

$methods = @('ego_classique', 'ego_corrige', 'montee')
$failed = 0
foreach ($m in $methods) {
    "$(Get-Date -Format s) smoke $m start" | Out-File -Append $status -Encoding utf8
    $code = Invoke-Method $m 0 "smoke_${m}_1cond" -Smoke
    "$(Get-Date -Format s) smoke $m exit $code" | Out-File -Append $status -Encoding utf8
    if ($code -ne 0) { $failed++ }
}
if ($SmokeOnly -or $failed -gt 0) {
    if ($failed -gt 0) { "$(Get-Date -Format s) $failed smoke(s) failed: long runs NOT started" | Out-File -Append $status -Encoding utf8 }
    [void][EgoRuns.Power]::SetThreadExecutionState([uint32]2147483648)
    exit
}
foreach ($seed in 0, 1, 2) {
    foreach ($m in $methods) {
        $name = "${m}_1cond_s$seed"
        "$(Get-Date -Format s) $name start" | Out-File -Append $status -Encoding utf8
        $code = Invoke-Method $m $seed $name
        "$(Get-Date -Format s) $name exit $code" | Out-File -Append $status -Encoding utf8
        $folder = Get-ChildItem runs -Directory -Filter "*_$name" | Sort-Object Name | Select-Object -Last 1
        if ($code -eq 0 -and $folder) {
            & $python scripts\judge_run.py $folder.FullName --workers 6 *> "runs\judge_$name.out"
            "$(Get-Date -Format s) judge $name exit $LASTEXITCODE" | Out-File -Append $status -Encoding utf8
        }
    }
}
"$(Get-Date -Format s) queue done" | Out-File -Append $status -Encoding utf8
[void][EgoRuns.Power]::SetThreadExecutionState([uint32]2147483648)
