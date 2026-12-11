# 2026-12-01, COSA study part 17: Latin hypercube of 1000 admissible sections, TWA 45, TWS 6-15 kt (about 7 h).
# Waits for the task "Adri cosa path" (part 16) to end, then computes. Independent of any Claude session.
# Re-run after an interruption (power cut...): schtasks /Run /TN "Adri cosa lhs" -> only the missing sections are computed.
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$log = 'results\lhs_run\lhs.log'
"$(Get-Date -Format s) waiting for 'Adri cosa path'" | Out-File -Append $log -Encoding utf8
for ($i = 0; $i -lt 480 -and ((schtasks /Query /TN 'Adri cosa path' /FO LIST | Out-String) -match 'En cours|Running'); $i++) {
    Start-Sleep -Seconds 60 }
schtasks /Run /TN 'Adri keep-awake' | Out-Null
"$(Get-Date -Format s) start" | Out-File -Append $log -Encoding utf8
& '..\..\.venv-mds\Scripts\python.exe' 'results\lhs_run\run_lhs.py' *>> 'results\lhs_run\lhs_python.log'
"$(Get-Date -Format s) exit $LASTEXITCODE" | Out-File -Append $log -Encoding utf8
