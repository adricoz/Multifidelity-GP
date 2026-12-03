# Short local EGO around the end of the best coupled ascent (band_ego.py --around), one level of fidelity: the chain.
# Independent of any Claude session. Waits for the run folder $After to be finished (its launcher.log says "end"),
# so that the machine runs one search at a time, then starts the keep-awake task and the search.
# Launch:  schtasks /Run /TN "Adri cosa local ego"     Stop:  create <run folder>\queue\STOP
param([string]$Run = 'results\local_ego_2026-12-03', [string]$After = 'results\band_ego_2026-12-03',
      [string]$Around = 'results\coupled_ascent_2026-12-03_1100,results\coupled_ascent_2026-12-03_e00096',
      [double]$Radius = 0.4, [int]$Sections = 100, [int]$Initial = 16, [double]$Hours = 1.0, [string]$Profile = 'profile_v2')
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
New-Item -ItemType Directory -Force $Run | Out-Null
while (-not ((Test-Path "$After\launcher.log") -and (Select-String -Path "$After\launcher.log" -Pattern ' end' -Quiet))) { Start-Sleep 20 }
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start, $Sections sections, radius $Radius" | Out-File -Append "$Run\launcher.log" -Encoding utf8
& $py 'results\lhs_run\band_ego.py' $Run --around $Around --radius $Radius --band none --sections $Sections --initial $Initial --hours $Hours --profile $Profile *>> "$Run\console.log"
"$(Get-Date -Format s) end, exit $LASTEXITCODE" | Out-File -Append "$Run\launcher.log" -Encoding utf8
