# Night search of the best section for a COSA profile (see night_search.py), independent of any Claude session.
# Starts the keep-awake task, the VPP workers (each one restarted if it dies) and the search (restarted if it dies,
# it reads evaluations.csv and goes on), until the hour $Until. Everything is written in the run folder.
# Launch:  schtasks /Run /TN "Adri cosa night search"      Stop:  create the file <run folder>\queue\STOP
param([string]$Run = 'results\night_search_2026-12-02', [string]$Until = '07:00', [int]$Workers = 4, [int]$Aero = 3,
      [string]$Profile = 'profile_v2')
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
$deadline = [datetime]::Today.Add([timespan]::Parse($Until))
if ($deadline -lt (Get-Date)) { $deadline = $deadline.AddDays(1) }
New-Item -ItemType Directory -Force "$Run\queue" | Out-Null
Remove-Item "$Run\queue\STOP" -ErrorAction SilentlyContinue
Get-ChildItem "$Run\queue" -File | Remove-Item -Force          # jobs of an interrupted run: they are asked again
$log = "$Run\launcher.log"
"$(Get-Date -Format s) start, until $deadline, $Workers workers x $Aero aero processes" | Out-File -Append $log -Encoding utf8
schtasks /Run /TN 'Adri keep-awake' | Out-Null
$stop = (Join-Path (Resolve-Path $Run).Path 'queue\STOP')
foreach ($k in 0..($Workers - 1)) {
    # each worker in its own loop: restarted when it dies, until the STOP file exists
    $loop = "while (-not (Test-Path '$stop')) { & '$py' 'results\lhs_run\night_worker.py' '$Run' $k $Aero '$Profile' *>> '$Run\worker_$k.log'; Start-Sleep 10 }"
    Start-Process -WindowStyle Hidden -FilePath powershell -ArgumentList '-NoProfile', '-Command', $loop -WorkingDirectory (Get-Location).Path
}
$tries = 0
while ((Get-Date) -lt $deadline.AddMinutes(-10) -and $tries -lt 8 -and -not (Test-Path $stop)) {
    $tries++
    $hours = ($deadline - (Get-Date)).TotalHours
    "$(Get-Date -Format s) search started (try $tries), $([math]::Round($hours, 2)) h left" | Out-File -Append $log -Encoding utf8
    & $py 'results\lhs_run\night_search.py' $Run --hours $hours --workers $Workers --profile $Profile *>> "$Run\search_console.log"
    "$(Get-Date -Format s) search ended, exit $LASTEXITCODE" | Out-File -Append $log -Encoding utf8
    Start-Sleep 20
}
Set-Content $stop 'stop'
Start-Sleep 90
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'night_worker' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
"$(Get-Date -Format s) end" | Out-File -Append $log -Encoding utf8
