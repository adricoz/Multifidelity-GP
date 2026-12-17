# Executes validite_delta_v.ipynb (first and second order of COSA's Delta V), independent of any Claude session.
# About 50 min, 6 VPP processes, low priority. The notebook is written back with its outputs, errors included.
# Launch:  schtasks /Run /TN "Adri cosa delta v"      Log:  validite_delta_v.launcher.log, validite_delta_v.console.log
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:PYTHONIOENCODING = 'utf-8'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start" | Out-File -Append 'validite_delta_v.launcher.log' -Encoding utf8
& $py -m nbconvert --to notebook --execute --inplace --allow-errors --ExecutePreprocessor.kernel_name=venv-mds --ExecutePreprocessor.timeout=-1 validite_delta_v.ipynb *>> 'validite_delta_v.console.log'
"$(Get-Date -Format s) end, exit $LASTEXITCODE" | Out-File -Append 'validite_delta_v.launcher.log' -Encoding utf8
