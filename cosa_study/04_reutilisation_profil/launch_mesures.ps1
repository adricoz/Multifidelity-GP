# 2026-12-26 evening: the offline measures (no code run), one chain per scheduled task, steps one after the other.
#   -Chain ecart  : mesure_ecart.py, chronological design on the three case-L runs, then K-fold and learning curve on F seed 0
#   -Chain points : mesure_points.py on the case-L run of seed 2
# Each step writes its own log and CSV in mesures\ and skips what is already done. Events: mesures.log.
#   schtasks /Create /TN "Adri mesures ecart" /TR "powershell -NoP -EP Bypass -W Hidden -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\04_reutilisation_profil\launch_mesures.ps1 -Chain ecart" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
param([string]$Chain)
Set-Location $PSScriptRoot
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'          # inherited by the python processes
$python = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
New-Item -ItemType Directory -Force mesures | Out-Null
function Write-Log($text) { "$(Get-Date -Format s) [$Chain] $text" | Out-File -Append mesures.log -Encoding utf8 }
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace Mesures -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][Mesures.Power]::SetThreadExecutionState([uint32]2147483649)
if ($Chain -ceq 'ecart') {
    $steps = @('mesure_ecart.py --run 2026-12-26_0547_r9_L_s2 --design chrono', 'mesure_ecart.py --run 2026-12-26_0750_r9_L_s4 --design chrono',
               'mesure_ecart.py --run 2026-12-26_0105_r9_L_s0 --design chrono', 'mesure_ecart.py --run 2026-12-26_0105_r9_F_s0 --design kfold',
               'mesure_ecart.py --run 2026-12-26_0105_r9_F_s0 --design curve')
} elseif ($Chain -ceq 'points') {
    $steps = @('mesure_points.py --run 2026-12-26_0547_r9_L_s2')
} else { Write-Log "unknown chain"; exit 2 }
$failed = @()
foreach ($step in $steps) {
    Write-Log "start $step"
    $p = Start-Process $python -ArgumentList "-W ignore $step" -WindowStyle Hidden -PassThru -Wait `
        -RedirectStandardOutput "mesures\stdout_$Chain.txt" -RedirectStandardError "mesures\stderr_$Chain.txt"
    Write-Log "end $step exit $($p.ExitCode)"
    if ($p.ExitCode -ne 0) { $failed += $step }
}
Write-Log "chain done; failed: $($failed -join ' | ')"
[void][Mesures.Power]::SetThreadExecutionState([uint32]2147483648)
