# 2026-12-26: reruns of the two R runs lost on memory, beside the queue of launch_reprise.ps1 (same job script, same
# settings): r9_R_s0 died at 5259 model points (MemoryError, 6 threads x 8 GiB), r9_R_s2 was stopped by hand at 85 min
# before it got there. run_reprise.py now bounds the effort model's thread count by the free memory (case R only).
# One run at a time, each followed by its judge. Events: rerun.log; the lost runs keep their folders (_oom, _stopped).
#   schtasks /Create /TN "Adri reprise reruns" /TR "powershell -NoP -EP Bypass -W Hidden -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\04_reutilisation_profil\rerun_reprise.ps1" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri reprise reruns"
$runs = @(@('r9_R_s2', 2), @('r9_R_s0', 0))
$searchProfile = '../cosa_study/04_reutilisation_profil/profile_v5_fort.json'
Set-Location $PSScriptRoot
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
function Write-Log($text) { "$(Get-Date -Format s) $text" | Out-File -Append rerun.log -Encoding utf8 }
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace RepriseReruns -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][RepriseReruns.Power]::SetThreadExecutionState([uint32]2147483649)

$failed = @()
foreach ($r in $runs) {
    $name, $seed = $r[0], $r[1]
    foreach ($kind in 'run', 'judge') {
        Write-Log "start $kind $name"
        & powershell -NoProfile -ExecutionPolicy Bypass -File job_reprise.ps1 -Kind $kind -Case R -Seed $seed -Name $name `
            -SearchProfile $searchProfile -BudgetS 6181.614 -WallMin 360 -Workers 3 -VppWorkers 0 -NTop 2 -MaxRefit 3500 `
            -JudgeWorkers 2
        Write-Log "end $kind $name exit $LASTEXITCODE"
        if ($LASTEXITCODE -ne 0) { $failed += "$kind $name"; break }
    }
}
Write-Log "reruns done; failed: $($failed -join ', ')"
[void][RepriseReruns.Power]::SetThreadExecutionState([uint32]2147483648)
