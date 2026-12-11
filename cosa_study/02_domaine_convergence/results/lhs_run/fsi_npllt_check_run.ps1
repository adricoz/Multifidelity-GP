# Detached run of fsi_npllt_check.py (36 single-equilibrium states x 3 legs, 4 workers BelowNormal), started by the
# scheduled task "Adri fsi npllt" next to "Adri keep-awake" (rule of 12/11: long jobs never wait on the session).
Set-Location $PSScriptRoot
"$(Get-Date -Format s) start" | Out-File -Append -Encoding utf8 fsi_npllt_check\status.txt
& ..\..\..\..\.venv-mds\Scripts\python.exe fsi_npllt_check.py *> fsi_npllt_check\console.log
"$(Get-Date -Format s) exit $LASTEXITCODE" | Out-File -Append -Encoding utf8 fsi_npllt_check\status.txt
