# 2026-12-17, asked by Adrian: first night section optimisation of the Intens C-foil on the NEW VPP (--vpp exact: MDS
# exact solver, one equilibrium per wind, exact sensitivities, hull split_v3) with a RIGID foil (no --fsi, decision of
# 17/12: the FSI comes back later through the CasADi model) and the profile profile_v3 (two modes, one rectangle each,
# inside the domain where the VPP converges and the boat stays under 20 kt). Everything else as the run of 25/11
# (runs/launch_2026-11-25_ixxv095_fsi.ps1). Speeds and gains are NOT comparable with earlier runs (boat, profile, FSI).
# A smoke run of the same command first: the long run starts only if the smoke ends cleanly. Independent of any session.
#   schtasks /Create /TN "Adri optim vpp exact rigide" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File <this file>" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri optim vpp exact rigide"
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace OptimExact -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][OptimExact.Power]::SetThreadExecutionState([uint32]2147483649)
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
$common = @('--search-box', 'runs/2026-11-11_1054_section_pca_convex_ixxv095', '--k', '10',
            '--levels', 'nf_llt', 'avl', '--n-design', '256', '64', '--costs', '1', '6', '--batch', '16',
            '--search-profile', 'profiles/profile_v3.json', '--profile', 'profiles/profile_v3.json',
            '--local-fraction', '0.5', '--radius', '1.0', '--converge', '10', '0.01', '--restarts', '3',
            '--min-gain', '0.002', '--seed', '0', '--screen-seed', '197583743',
            '--xtr', '0.03', '--no-xtr-fallback', '--vpp', 'exact', '--workers', '10', '--vpp-workers', '6')
"$(Get-Date -Format s) smoke start" | Out-File -Append runs\optim_vpp_exact_rigid.status -Encoding utf8
& $python scripts\run_real_vpp.py @common --smoke --time-limit-min 15 --name smoke_vpp_exact_rigid *> runs\smoke_vpp_exact_rigid.out
if ($LASTEXITCODE -eq 0) {
    "$(Get-Date -Format s) smoke ok, long run start" | Out-File -Append runs\optim_vpp_exact_rigid.status -Encoding utf8
    & $python scripts\run_real_vpp.py @common --time-limit-min 600 --name vpp_exact_rigid_profile_v3_k10 *> runs\optim_vpp_exact_rigid.out
    "$(Get-Date -Format s) long run exit $LASTEXITCODE" | Out-File -Append runs\optim_vpp_exact_rigid.status -Encoding utf8
} else {
    "$(Get-Date -Format s) smoke failed (exit $LASTEXITCODE): long run NOT started" | Out-File -Append runs\optim_vpp_exact_rigid.status -Encoding utf8
}
[void][OptimExact.Power]::SetThreadExecutionState([uint32]2147483648)
