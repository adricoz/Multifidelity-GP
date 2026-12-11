# 2026-11-26, Adrian ("programme le"): after the two free-domain runs of the night (task "Adri optim free modes"), the
# cross-validation of their sections with EACH SECTION'S OWN iterative FSI of bdfoil_v1 (scripts/crossval_own_fsi.py)
# on the profile without the hand-placed nodes (upwind + downwind). Waits for the runs (up to 16 h), then both runs.
#   schtasks /Create /TN "Adri crossval free modes" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File <this file>" /SC ONCE /SD 01/01/2099 /ST 23:59 /F
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
for ($i = 0; $i -lt 960 -and ((schtasks /Query /TN 'Adri optim free modes' /FO LIST | Out-String) -match 'En cours'); $i++) {
    Start-Sleep -Seconds 60 }
Add-Type -Namespace CrossVal -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][CrossVal.Power]::SetThreadExecutionState([uint32]2147483649)
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
$status = 'runs\crossval_free_modes.status'
foreach ($name in @('free_upwind_bdfoilfsi', 'free_downwind_bdfoilfsi')) {
    $run = Get-ChildItem runs -Directory -Filter "*_$name" | Sort-Object Name | Select-Object -Last 1
    if (-not $run) { "$name : no run folder" | Out-File -Append $status; continue }
    & $python scripts\crossval_own_fsi.py "runs/$($run.Name)" profiles/profile_v2_nomanual.json 6 *> "runs\crossval_$name.out"
    "$name exit $LASTEXITCODE" | Out-File -Append $status
}
[void][CrossVal.Power]::SetThreadExecutionState([uint32]2147483648)
