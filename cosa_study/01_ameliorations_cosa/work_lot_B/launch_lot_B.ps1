# Executes the whole verifications_boucle_cosa.ipynb (part A from its cache work_point_fixe\results, parts B1 and B2
# from work_lot_B\results when present), independent of any Claude session, below-normal priority (inherited).
# Launch:  schtasks /Run /TN "Adri cosa lot B notebook"
# Logs:    work_lot_B\launcher.log, work_lot_B\console.log, work_lot_B\vpp\run.log (progress of parts B)
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:PYTHONIOENCODING = 'utf-8'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start" | Out-File -Append 'work_lot_B\launcher.log' -Encoding utf8
& $py -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=venv-mds --ExecutePreprocessor.timeout=-1 verifications_boucle_cosa.ipynb *>> 'work_lot_B\console.log'
"$(Get-Date -Format s) end, exit $LASTEXITCODE" | Out-File -Append 'work_lot_B\launcher.log' -Encoding utf8
# keep-awake is shared: end it only when no other "Adri" job is running (another long job may rely on it)
$others = schtasks /Query /FO CSV /NH | ConvertFrom-Csv -Header Name, Next, Status |
    Where-Object { $_.Name -like '\Adri*' -and $_.Name -notin '\Adri keep-awake', '\Adri cosa lot B notebook' -and $_.Status -match 'cours|Running' }
if (-not $others) { schtasks /End /TN 'Adri keep-awake' | Out-Null; "$(Get-Date -Format s) keep-awake ended" | Out-File -Append 'work_lot_B\launcher.log' -Encoding utf8 }
else { "$(Get-Date -Format s) keep-awake left running for: $($others.Name -join ', ')" | Out-File -Append 'work_lot_B\launcher.log' -Encoding utf8 }
