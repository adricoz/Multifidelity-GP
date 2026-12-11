# 2026-11-25, asked by Adrian: night section optimisation of the Intens C-foil WITH the flexible foil (--fsi: the
# deformation correction of the production FSI RS, scaled by Ixx(current) / Ixx). Same problem and settings as the
# no-CFD run of 12/11 (runs/launch_2026-11-12_ixxv095_nocfd.ps1: Ixx/v >= 0.95 only, PCA k 10 of the 16-weight Kulfan
# family, nf_llt + avl at xtr 3 %, profile_v2, seeds, design sizes, 3 restarts), plus --fsi, compared with the rigid
# best section of 12/11. Fewer workers (shared machine, <= ~16 processes, BelowNormal). Waits for the foilopt test of
# the afternoon, then a smoke run of the same command (--smoke): the long run starts only if the smoke ends cleanly.
#   schtasks /Create /TN "Adri optim ixxv095 fsi" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File <this file>" /SC ONCE /SD 01/01/2099 /ST 23:59 /F
#   schtasks /Run /TN "Adri optim ixxv095 fsi"
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
for ($i = 0; $i -lt 180 -and ((schtasks /Query /TN 'Adri foilopt su3_v3_sections_prix_2tours' /FO LIST | Out-String) -match 'En cours'); $i++) {
    Start-Sleep -Seconds 60 }
Add-Type -Namespace OptimFsi -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][OptimFsi.Power]::SetThreadExecutionState([uint32]2147483649)
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
$common = @('--search-box', 'runs/2026-11-11_1054_section_pca_convex_ixxv095', '--k', '10',
            '--levels', 'nf_llt', 'avl', '--n-design', '256', '64', '--costs', '1', '6', '--batch', '16',
            '--search-profile', 'profiles/profile_v2.json', '--profile', 'profiles/profile_v2.json',
            '--local-fraction', '0.5', '--radius', '1.0', '--converge', '10', '0.01', '--restarts', '3',
            '--min-gain', '0.002', '--sensitivity-median', '3', '--seed', '0', '--screen-seed', '197583743',
            '--xtr', '0.03', '--no-xtr-fallback', '--fsi', '--workers', '10', '--vpp-workers', '6',
            '--compare', 'runs/2026-11-12_1118_ixxv095_rigid_xtr003_k10_nocfd/results/best_section.json')
& $python scripts\run_real_vpp.py @common --smoke --time-limit-min 15 --name smoke_ixxv095_fsi *> runs\smoke_ixxv095_fsi.out
if ($LASTEXITCODE -eq 0) {
    & $python scripts\run_real_vpp.py @common --time-limit-min 690 --name ixxv095_rigidcodes_fsi_k10 *> runs\optim_ixxv095_fsi.out
    "long run exit $LASTEXITCODE" | Out-File -Append runs\optim_ixxv095_fsi.status
} else {
    "smoke failed (exit $LASTEXITCODE): long run NOT started" | Out-File -Append runs\optim_ixxv095_fsi.status
}
[void][OptimFsi.Power]::SetThreadExecutionState([uint32]2147483648)
