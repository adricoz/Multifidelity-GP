# 2026-12-18, asked by Adrian: REFERENCE run of the current version of COSA (first-order screening, no archive, no far
# sections judged by the codes) on ONE wind condition (profiles/profile_1cond.json: TWA 80 deg, TWS 10.5 kt), 2 h, to be
# compared with the new loop on the same problem. New VPP (--vpp exact), RIGID foil, free-curvature domain of 26/11,
# Ixx/v >= 1.0 x current with v = neutral fibre. Starts by itself when the short run of 18/12 has ended.
# Independent of any session.
#   schtasks /Create /TN "Adri optim ref 1 condition" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File <this file>" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri optim ref 1 condition"
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
# waits for the short run of 18/12 (same machine, 16 processes) to end
for ($i = 0; $i -lt 240 -and -not (Select-String -Path 'runs\optim_free_nf100_v5.status' -Pattern 'long run exit|smoke failed' -Quiet); $i++) { Start-Sleep -Seconds 60 }
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace OptimExact -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][OptimExact.Power]::SetThreadExecutionState([uint32]2147483649)
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
$common = @('--search-box', 'runs/2026-11-26_1221_section_pca_free_ixxv095', '--k', '10',
            '--ixx-v-rule', 'neutral_fibre', '--ixx-v-factor', '1.0',
            '--levels', 'nf_llt', 'avl', '--n-design', '256', '64', '--costs', '1', '6', '--batch', '16',
            '--search-profile', 'profiles/profile_1cond.json', '--profile', 'profiles/profile_1cond.json',
            '--local-fraction', '0.5', '--radius', '1.0', '--converge', '10', '0.01', '--restarts', '3',
            '--min-gain', '0.002', '--seed', '0', '--screen-seed', '197583743',
            '--xtr', '0.03', '--no-xtr-fallback', '--vpp', 'exact', '--workers', '10', '--vpp-workers', '6')
"$(Get-Date -Format s) smoke start" | Out-File -Append runs\optim_ref_1cond.status -Encoding utf8
& $python scripts\run_real_vpp.py @common --smoke --time-limit-min 15 --name smoke_ref_1cond *> runs\smoke_ref_1cond.out
if ($LASTEXITCODE -eq 0) {
    "$(Get-Date -Format s) smoke ok, long run start" | Out-File -Append runs\optim_ref_1cond.status -Encoding utf8
    & $python scripts\run_real_vpp.py @common --time-limit-min 120 --name ref_1cond_free_nf100 *> runs\optim_ref_1cond.out
    "$(Get-Date -Format s) long run exit $LASTEXITCODE" | Out-File -Append runs\optim_ref_1cond.status -Encoding utf8
} else {
    "$(Get-Date -Format s) smoke failed (exit $LASTEXITCODE): long run NOT started" | Out-File -Append runs\optim_ref_1cond.status -Encoding utf8
}
[void][OptimExact.Power]::SetThreadExecutionState([uint32]2147483648)
