# One job of launch_2026-12-23_campaign.ps1, BelowNormal, 2 BLAS threads (inherited by the python processes).
#   -Kind run   : the run <Name> of method -Method (skipped if a run folder *_<Name> with results/summary.txt exists)
#   -Kind judge : the judge of that run (scripts/judge_run.py, map folder <run>/results/judge_map; skipped if its judge
#                 file exists); -AtCodeS > 0: the section held at that code time (judge_at_code_<T>s.txt)
# Exit codes: the python exit code; 3 = run folder not found.
param([string]$Kind, [string]$Method, [int]$Seed, [string]$Name, [string]$Reference = '', [string]$SearchProfile = '',
      [double]$BudgetS = 0, [double]$WallMin = 1440, [int]$Workers = 3, [int]$VppWorkers = 0, [int]$JudgeWorkers = 2,
      [double]$AtCodeS = 0, [string]$ImportRun = '')
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:OMP_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
function Find-Run { Get-ChildItem runs -Directory -Filter "*_$Name" | Where-Object { Test-Path "$($_.FullName)\results\summary.txt" } | Sort-Object Name | Select-Object -Last 1 }

if ($Kind -eq 'run') {
    if (Find-Run) { exit 0 }
    $budget = @(); if ($BudgetS -gt 0) { $budget = @('--budget-s', "$BudgetS") }
    if ($Method -eq 'v2') {
        # the settings of launch_2026-12-23_v2_1cond_seeds.ps1, on the search profile
        & $python -W ignore scripts\run_real_vpp.py --loop v2 --search-box runs/2026-11-26_1221_section_pca_free_ixxv095 `
            --k 10 --ixx-v-rule neutral_fibre --ixx-v-factor 1.0 --levels nf_llt avl --costs 1 6 `
            --search-profile $SearchProfile --profile $SearchProfile --radius 1.0 --min-gain 0.002 --seed $Seed `
            --screen-seed (197583743 + $Seed) --xtr 0.03 --no-xtr-fallback --vpp exact --n-design 256 64 `
            --workers $Workers --vpp-workers $VppWorkers --time-limit-min $WallMin --name $Name @budget *> "runs\$Name.out"
    } elseif ($Method -eq 'montee') {
        & $python -W ignore scripts\run_real_ascent.py --reference-run $Reference --search-profile $SearchProfile `
            --seed $Seed --time-limit-min $WallMin --name $Name @budget *> "runs\$Name.out"
    } else {
        $import = @(); if ($Method -eq 'ego2_import') { $import = @('--import-run', $ImportRun) }
        & $python -W ignore scripts\run_real_ego.py --method $Method --reference-run $Reference --search-profile $SearchProfile `
            --seed $Seed --workers $Workers --vpp-workers $VppWorkers --time-limit-min $WallMin --name $Name @budget @import `
            *> "runs\$Name.out"
    }
    exit $LASTEXITCODE
}

$run = Find-Run
if (-not $run) { exit 3 }
if ($AtCodeS -gt 0) {
    if (Test-Path "$($run.FullName)\results\judge_at_code_$([math]::Round($AtCodeS))s.txt") { exit 0 }
    & $python -W ignore scripts\judge_run.py $run.FullName --map "$($run.FullName)\results\judge_map" --workers $JudgeWorkers `
        --hours 3 --at-code-s $AtCodeS *> "runs\judge_mid_$Name.out"
} else {
    if (Test-Path "$($run.FullName)\results\judge.txt") { exit 0 }
    & $python -W ignore scripts\judge_run.py $run.FullName --map "$($run.FullName)\results\judge_map" --workers $JudgeWorkers `
        --hours 3 *> "runs\judge_$Name.out"
}
exit $LASTEXITCODE
