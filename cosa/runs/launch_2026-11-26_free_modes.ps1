# 2026-11-26, plan B asked by Adrian: section optimisation of the Intens C-foil in the FREE section domain (no curvature
# rule, runs/2026-11-26_1221_section_pca_free_ixxv095, Ixx/v >= 0.95, PCA k 10 = 99.84 % of the variance), one run per
# mode of profile_v2 without the hand-placed nodes (upwind: 16 nodes; downwind + downwind_tail: 20 nodes), the FSI of
# bdfoil_v1 (iterative, at the incumbent's states, refreshed at every new incumbent) and the XFOIL cavitation check
# (sigma + Cpmin p20 >= 0 at every state, FSI, true speed), xtr 3 % with the 5 % fallback. Then the cross-validation:
# every run's profile analysis on the three profiles (upwind, downwind, both), the downwind run comparing the upwind best.
# Other settings as the runs of 12/11 and 25/11.
#   schtasks /Create /TN "Adri optim free modes" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File <this file>" /SC ONCE /SD 01/01/2099 /ST 23:59 /F
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
Add-Type -Namespace OptimFree -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][OptimFree.Power]::SetThreadExecutionState([uint32]2147483649)
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
$status = 'runs\optim_free_modes.status'
$profiles = @('profiles/profile_v2_upwind.json', 'profiles/profile_v2_downwind.json', 'profiles/profile_v2_nomanual.json')
$common = @('--search-box', 'runs/2026-11-26_1221_section_pca_free_ixxv095', '--k', '10',
            '--levels', 'nf_llt', 'avl', '--n-design', '256', '64', '--costs', '1', '6', '--batch', '16',
            '--local-fraction', '0.5', '--radius', '1.0', '--converge', '10', '0.01', '--restarts', '3',
            '--min-gain', '0.002', '--sensitivity-median', '3', '--seed', '0', '--xtr', '0.03',
            '--fsi', '--fsi-model', 'bdfoil', '--fsi-workers', '4', '--cavitation-margin', '0',
            '--workers', '8', '--vpp-workers', '6', '--time-limit-min', '330', '--profile') + $profiles
$earlier = @('runs/2026-11-25_1957_ixxv095_rigidcodes_fsi_k10/results/best_section.json',
             'runs/2026-11-12_1118_ixxv095_rigid_xtr003_k10_nocfd/results/best_section.json')
& $python scripts\run_real_vpp.py @common --search-profile profiles/profile_v2_upwind.json --screen-seed 4242001 `
    --compare @earlier --name free_upwind_bdfoilfsi *> runs\optim_free_upwind.out
"upwind exit $LASTEXITCODE" | Out-File -Append $status
$up = Get-ChildItem runs -Directory -Filter '*_free_upwind_bdfoilfsi' | Sort-Object Name | Select-Object -Last 1
$compare = $earlier
if ($up -and (Test-Path "runs/$($up.Name)/results/best_section.json")) { $compare = $earlier + "runs/$($up.Name)/results/best_section.json" }
& $python scripts\run_real_vpp.py @common --search-profile profiles/profile_v2_downwind.json --screen-seed 4242002 `
    --compare @compare --name free_downwind_bdfoilfsi *> runs\optim_free_downwind.out
"downwind exit $LASTEXITCODE" | Out-File -Append $status
[void][OptimFree.Power]::SetThreadExecutionState([uint32]2147483648)
