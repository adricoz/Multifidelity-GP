# 2026-12-18, asked by Adrian: SHORT (2 h) section optimisation, for a trend only, of the Intens C-foil on the NEW VPP (--vpp exact: MDS
# exact solver, one equilibrium per wind, exact sensitivities, hull split_v3) with a RIGID foil (no --fsi, decision of
# 17/12: the FSI comes back later through the CasADi model) and the profile profile_v5 (three points of sail at a fixed angle,
# inside the domain where the VPP converges and the boat stays under 20 kt). Everything else as the run of 25/11
# (runs/launch_2026-11-25_ixxv095_fsi.ps1), except: free-curvature domain of 26/11, Ixx/v >= 1.0 x current with v = neutral fibre, profile_v5 (3 points of sail, 9 conditions). Speeds and gains are NOT comparable with earlier runs (boat, profile, FSI).
# A smoke run of the same command first: the long run starts only if the smoke ends cleanly. Independent of any session.
#   schtasks /Create /TN "Adri optim libre fibre neutre" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File <this file>" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri optim libre fibre neutre"
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace OptimExact -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][OptimExact.Power]::SetThreadExecutionState([uint32]2147483649)
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
$common = @('--search-box', 'runs/2026-11-26_1221_section_pca_free_ixxv095', '--k', '10',
            '--ixx-v-rule', 'neutral_fibre', '--ixx-v-factor', '1.0',
            '--levels', 'nf_llt', 'avl', '--n-design', '256', '64', '--costs', '1', '6', '--batch', '16',
            '--search-profile', 'profiles/profile_v5.json', '--profile', 'profiles/profile_v5.json',
            '--local-fraction', '0.5', '--radius', '1.0', '--converge', '10', '0.01', '--restarts', '3',
            '--min-gain', '0.002', '--seed', '0', '--screen-seed', '197583743',
            '--xtr', '0.03', '--no-xtr-fallback', '--vpp', 'exact', '--workers', '10', '--vpp-workers', '6')
"$(Get-Date -Format s) smoke start" | Out-File -Append runs\optim_free_nf100_v5.status -Encoding utf8
& $python scripts\run_real_vpp.py @common --smoke --time-limit-min 15 --name smoke_free_nf100_v5 *> runs\smoke_free_nf100_v5.out
if ($LASTEXITCODE -eq 0) {
    "$(Get-Date -Format s) smoke ok, long run start" | Out-File -Append runs\optim_free_nf100_v5.status -Encoding utf8
    & $python scripts\run_real_vpp.py @common --time-limit-min 120 --name vpp_exact_rigid_free_nf100_profile_v5 *> runs\optim_free_nf100_v5.out
    "$(Get-Date -Format s) long run exit $LASTEXITCODE" | Out-File -Append runs\optim_free_nf100_v5.status -Encoding utf8
} else {
    "$(Get-Date -Format s) smoke failed (exit $LASTEXITCODE): long run NOT started" | Out-File -Append runs\optim_free_nf100_v5.status -Encoding utf8
}
[void][OptimExact.Power]::SetThreadExecutionState([uint32]2147483648)
