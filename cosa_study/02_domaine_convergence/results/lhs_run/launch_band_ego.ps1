# Global EGO restricted to a band of alpha0, one level of fidelity (see band_ego.py), independent of any Claude session.
# Waits for the coupled ascent to end if one is running (same machine), starts the keep-awake task, then the search
# (which starts and stops its own VPP workers). Everything is written in the run folder.
# Launch:  schtasks /Run /TN "Adri cosa band ego"     Stop:  create <run folder>\queue\STOP
param([string]$Run = 'results\band_ego_2026-12-03', [int]$Sections = 220, [double]$Hours = 1.5, [string]$Profile = 'profile_v2')
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
New-Item -ItemType Directory -Force $Run | Out-Null
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'coupled_ascent|night_worker' }) { Start-Sleep 20 }
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start, $Sections sections" | Out-File -Append "$Run\launcher.log" -Encoding utf8
& $py 'results\lhs_run\band_ego.py' $Run --sections $Sections --hours $Hours --profile $Profile *>> "$Run\console.log"
"$(Get-Date -Format s) end, exit $LASTEXITCODE" | Out-File -Append "$Run\launcher.log" -Encoding utf8
