# Coupled ascent of the profile gain (see coupled_ascent.py), independent of any Claude session.
# Starts the keep-awake task, then the ascent (which starts and stops its own VPP workers). Everything is written in
# the run folder. Launch:  schtasks /Run /TN "Adri cosa coupled ascent"     Stop:  create <run folder>\queue\STOP
param([string]$Run = 'results\coupled_ascent_2026-12-03_e00096', [double]$Hours = 1.1, [string]$Profile = 'profile_v2',
      [string]$Start = 'results\night_search_2026-12-02\evaluations.csv:e00096')      # '' = start from MC2
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
New-Item -ItemType Directory -Force $Run | Out-Null
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start, $Hours h" | Out-File -Append "$Run\launcher.log" -Encoding utf8
$extra = if ($Start) { @('--start', $Start) } else { @() }
& $py 'results\lhs_run\coupled_ascent.py' $Run --hours $Hours --profile $Profile @extra *>> "$Run\console.log"
"$(Get-Date -Format s) end, exit $LASTEXITCODE" | Out-File -Append "$Run\launcher.log" -Encoding utf8
