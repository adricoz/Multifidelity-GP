# Executes verifications_boucle_cosa.ipynb (part A: fixed point VPP <-> codes), independent of any Claude session.
# About 1 h 30, 8 code processes + 4 VPP processes, below-normal priority (inherited by the children).
# Launch:  schtasks /Run /TN "Adri cosa point fixe"
# Logs:    point_fixe.launcher.log, point_fixe.console.log, work_point_fixe\codes\run.log (progress)
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:PYTHONIOENCODING = 'utf-8'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start" | Out-File -Append 'point_fixe.launcher.log' -Encoding utf8
& $py -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=venv-mds --ExecutePreprocessor.timeout=-1 verifications_boucle_cosa.ipynb *>> 'point_fixe.console.log'
"$(Get-Date -Format s) end, exit $LASTEXITCODE" | Out-File -Append 'point_fixe.launcher.log' -Encoding utf8
schtasks /End /TN 'Adri keep-awake' | Out-Null
