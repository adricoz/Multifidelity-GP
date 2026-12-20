# 2026-12-18, lot F of plan_boucle_v2.md: the NEW loop (--loop v2) on the one-condition problem of the reference run
# 2026-12-18_1313_ref_1cond_free_nf100 (same domain, constraint, start design sizes, seeds, workers, 2 h): new VPP,
# RIGID foil, free-curvature domain of 26/11, Ixx/v >= 1.0 x current with v = neutral fibre.
#   -SmokeOnly : a small end-to-end check with few processes (start design 30 + 8), runs beside the truth map.
#   default    : waits for the truth map to end (16 processes at most on this machine), then smoke, then the 2 h run.
# Independent of any session.
#   schtasks /Create /TN "Adri optim v2 1 condition" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File <this file>" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri optim v2 1 condition"
param([switch]$SmokeOnly)
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$status = 'runs\optim_v2_1cond.status'
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
$common = @('--loop', 'v2', '--search-box', 'runs/2026-11-26_1221_section_pca_free_ixxv095', '--k', '10',
            '--ixx-v-rule', 'neutral_fibre', '--ixx-v-factor', '1.0',
            '--levels', 'nf_llt', 'avl', '--costs', '1', '6',
            '--search-profile', 'profiles/profile_1cond.json', '--profile', 'profiles/profile_1cond.json',
            '--radius', '1.0', '--min-gain', '0.002', '--seed', '0', '--screen-seed', '197583743',
            '--xtr', '0.03', '--no-xtr-fallback', '--vpp', 'exact')
if ($SmokeOnly) {
    "$(Get-Date -Format s) early smoke start" | Out-File -Append $status -Encoding utf8
    & $python scripts\run_real_vpp.py @common --n-design 30 8 --workers 3 --vpp-workers 2 --smoke --name smoke_v2_early *> runs\smoke_v2_early.out
    "$(Get-Date -Format s) early smoke exit $LASTEXITCODE" | Out-File -Append $status -Encoding utf8
    exit
}
# waits for the truth map (cosa_study/01_ameliorations_cosa, 9 processes) to end: at most 40 h
$map = '..\cosa_study\01_ameliorations_cosa\carte_verite.launcher.log'
for ($i = 0; $i -lt 2400 -and -not ((Get-Content $map -Tail 1) -match ' end$'); $i++) { Start-Sleep -Seconds 60 }
schtasks /Run /TN 'Adri keep-awake' | Out-Null
Add-Type -Namespace OptimV2 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][OptimV2.Power]::SetThreadExecutionState([uint32]2147483649)
$full = $common + @('--n-design', '256', '64', '--workers', '10', '--vpp-workers', '6')
# the benchmark (cosa_study/01_ameliorations_cosa/benchmark) starts no new job meanwhile, and its running jobs end first
$cap = '..\cosa_study\01_ameliorations_cosa\benchmark\max_workers.txt'
'0' | Out-File $cap -Encoding ascii
for ($i = 0; $i -lt 90 -and @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match 'harness\.py').Count -gt 0; $i++) { Start-Sleep -Seconds 60 }
"$(Get-Date -Format s) smoke start" | Out-File -Append $status -Encoding utf8
# small start design: the smoke (4 min limit) must reach the loop (20/12: with the full design it had no iteration)
& $python scripts\run_real_vpp.py @common --n-design 30 8 --workers 10 --vpp-workers 6 --smoke --name smoke_v2_1cond *> runs\smoke_v2_1cond.out
if ($LASTEXITCODE -eq 0) {
    "$(Get-Date -Format s) smoke ok, long run start" | Out-File -Append $status -Encoding utf8
    & $python scripts\run_real_vpp.py @full --time-limit-min 120 --name v2_1cond_free_nf100 *> runs\optim_v2_1cond.out
    "$(Get-Date -Format s) long run exit $LASTEXITCODE" | Out-File -Append $status -Encoding utf8
} else {
    "$(Get-Date -Format s) smoke failed (exit $LASTEXITCODE): long run NOT started" | Out-File -Append $status -Encoding utf8
}
Remove-Item $cap -ErrorAction SilentlyContinue
[void][OptimV2.Power]::SetThreadExecutionState([uint32]2147483648)
