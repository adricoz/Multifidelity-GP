# 2026-12-23: the loop v2 on the one-condition problem, seeds 0-2, start design in the archive (default since 22/12),
# same settings as 2026-12-20_0721_v2_1cond_free_nf100 (launch_2026-12-18_v2_1cond.ps1), to stand beside the 3-seed
# runs of launch_2026-12-22_ego_1cond.ps1. One run at a time (16 processes), each followed by the same judge
# (judge_run.py, map in the run's results/judge_map). RIGID foil. A finished run or judge is skipped.
#   schtasks /Create /TN "Adri v2 1cond seeds" /TR "powershell -NoP -EP Bypass -W Hidden -File <this file>" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri v2 1cond seeds"
param([int[]]$Seeds = @(0, 1, 2))
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$status = 'runs\v2_1cond_seeds.status'
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
schtasks /Run /TN 'Adri keep-awake' | Out-Null
function Write-Status($msg) { "$(Get-Date -Format s) $msg" | Out-File -Append $status -Encoding utf8 }
foreach ($s in $Seeds) {
    $name = "v2r2_1cond_s$s"
    $run = Get-ChildItem runs -Directory -Filter "*_$name" | Where-Object { Test-Path "$($_.FullName)\results\summary.txt" } | Select-Object -Last 1
    if (-not $run) {
        Write-Status "$name run start"
        & $python scripts\run_real_vpp.py --loop v2 --search-box runs/2026-11-26_1221_section_pca_free_ixxv095 --k 10 `
            --ixx-v-rule neutral_fibre --ixx-v-factor 1.0 --levels nf_llt avl --costs 1 6 `
            --search-profile profiles/profile_1cond.json --profile profiles/profile_1cond.json `
            --radius 1.0 --min-gain 0.002 --seed $s --screen-seed (197583743 + $s) --xtr 0.03 --no-xtr-fallback --vpp exact `
            --n-design 256 64 --workers 10 --vpp-workers 6 --time-limit-min 120 --name $name *> "runs\$name.out"
        Write-Status "$name run exit $LASTEXITCODE"
        $run = Get-ChildItem runs -Directory -Filter "*_$name" | Where-Object { Test-Path "$($_.FullName)\results\summary.txt" } | Select-Object -Last 1
    }
    if ($run -and -not (Test-Path "$($run.FullName)\results\judge.txt")) {
        & $python -W ignore scripts\judge_run.py $run.FullName --map "$($run.FullName)\results\judge_map" --workers 6 --hours 2 *> "runs\judge_$name.out"
        Write-Status "$name judge exit $LASTEXITCODE"
    }
}
Write-Status "FINISHED"
