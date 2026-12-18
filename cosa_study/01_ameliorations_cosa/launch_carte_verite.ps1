# Truth map by the codes (carte_verite.py): 36 h of new sections, 8 code processes + the main one, below-normal
# priority (inherited by the children). Independent of any session; resumes what is in carte_verite\ and restarts the
# script (resuming) if it stops with an error, until the 36 h are over.
#   schtasks /Create /TN "Adri cosa carte verite" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File <this file>" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
#   schtasks /Run /TN "Adri cosa carte verite"
# Logs: carte_verite.launcher.log, carte_verite.console.log, carte_verite\status.txt (one line per section)
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\01_ameliorations_cosa'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$env:PYTHONIOENCODING = 'utf-8'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
schtasks /Run /TN 'Adri keep-awake' | Out-Null
$deadline = (Get-Date).AddHours(36)
"$(Get-Date -Format s) start, no new section after $(Get-Date $deadline -Format s)" | Out-File -Append 'carte_verite.launcher.log' -Encoding utf8
for ($try = 1; $try -le 20; $try++) {
    $hours = [math]::Round(($deadline - (Get-Date)).TotalHours, 3)
    if ($hours -le 0) { break }
    # cmd for the redirection: plain UTF-8 bytes, appended (PowerShell 5.1 would write UTF-16)
    cmd /c "`"$py`" carte_verite.py carte_verite --hours $hours --workers 8 >> carte_verite.console.log 2>&1"
    $code = $LASTEXITCODE
    "$(Get-Date -Format s) script exit $code (try $try)" | Out-File -Append 'carte_verite.launcher.log' -Encoding utf8
    if ($code -eq 0) { break }
    Start-Sleep -Seconds 60
}
"$(Get-Date -Format s) end" | Out-File -Append 'carte_verite.launcher.log' -Encoding utf8
