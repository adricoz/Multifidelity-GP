# One job of launch_reprise.ps1, BelowNormal, 2 BLAS threads (inherited by the python processes).
#   -Kind run   : run_reprise.py case -Case, run <Name> (skipped if a run folder cosa\runs\*_<Name> with results\summary.txt
#                 exists); case R resumes the finished campaign run *_c9_ego_corrige_s<Seed> (never the _loadbias ones)
#   -Kind judge : judge_reprise.py of that run under -SearchProfile (skipped if its results\judge.txt exists)
# Console output: logs\<Name>.out, logs\judge_<Name>.out. Exit codes: the python exit code; 3 = run folder not found.
param([string]$Kind, [string]$Case, [int]$Seed, [string]$Name, [string]$SearchProfile = '',
      [double]$BudgetS = 6181.614, [double]$WallMin = 360, [int]$Workers = 3, [int]$VppWorkers = 0, [int]$NTop = 2,
      [int]$JudgeWorkers = 2, [int]$MaxRefit = 3500)
Set-Location $PSScriptRoot
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:OMP_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'; $env:MKL_NUM_THREADS = '2'
$python = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
$runs = (Resolve-Path '..\..\cosa\runs').Path
New-Item -ItemType Directory -Force logs | Out-Null
function Find-Done($filter) { Get-ChildItem $runs -Directory -Filter $filter | Where-Object { Test-Path "$($_.FullName)\results\summary.txt" } | Sort-Object Name | Select-Object -Last 1 }

if ($Kind -eq 'run') {
    if (Find-Done "*_$Name") { exit 0 }
    $resume = @()
    if ($Case -eq 'R') {
        $source = Find-Done "*_c9_ego_corrige_s$Seed"
        if (-not $source) { exit 3 }
        $resume = @('--resume-from', "runs/$($source.Name)", '--n-top-speeds', "$NTop")
    } elseif ($Case -eq 'L') {
        $resume = @('--n-top-speeds', "$NTop")
    }
    & $python -W ignore run_reprise.py --case $Case @resume --search-profile $SearchProfile --seed $Seed `
        --workers $Workers --vpp-workers $VppWorkers --time-limit-min $WallMin --budget-s $BudgetS --name $Name --max-refit-size $MaxRefit `
        *> "logs\$Name.out"
    exit $LASTEXITCODE
}

$run = Find-Done "*_$Name"
if (-not $run) { exit 3 }
if (Test-Path "$($run.FullName)\results\judge.txt") { exit 0 }
& $python -W ignore judge_reprise.py $run.FullName --profile $SearchProfile --workers $JudgeWorkers --hours 3 `
    *> "logs\judge_$Name.out"
exit $LASTEXITCODE
