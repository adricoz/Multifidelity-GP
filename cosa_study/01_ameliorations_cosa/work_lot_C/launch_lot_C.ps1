# Executes the whole verifications_boucle_cosa.ipynb (part A from work_point_fixe\results, parts B from
# work_lot_B\results, part C computes or reads work_lot_C\results), below-normal priority (inherited).
# Logs: work_lot_C\launcher.log, work_lot_C\console.log. keep-awake is shared: started here, never ended here.
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:PYTHONIOENCODING = 'utf-8'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start" | Out-File -Append 'work_lot_C\launcher.log' -Encoding utf8
& $py -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=venv-mds --ExecutePreprocessor.timeout=-1 verifications_boucle_cosa.ipynb *>> 'work_lot_C\console.log'
"$(Get-Date -Format s) end, exit $LASTEXITCODE" | Out-File -Append 'work_lot_C\launcher.log' -Encoding utf8
