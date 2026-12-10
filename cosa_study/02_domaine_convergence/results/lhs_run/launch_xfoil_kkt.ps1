# KKT certificate of the 04/12 optimum with the chain NPLLT x XFOIL (xfoil_kkt.py): $Parts processes compute the
# perturbed sections, then one process assembles the certificate. Independent of any Claude session.
# Launch:  powershell -File launch_xfoil_kkt.ps1      Output: <Run>\xfoil_kkt\certificate.json, console logs beside it
param([string]$Run = 'results\exact_ascent_2026-12-04', [int]$Parts = 4)
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
$env:NUMBA_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '1'
$out = "$Run\xfoil_kkt"
New-Item -ItemType Directory -Force $out | Out-Null
"$(Get-Date -Format s) start: $Parts parts" | Out-File -Append "$out\launcher.log" -Encoding utf8
$jobs = foreach ($k in 0..($Parts - 1)) {
    Start-Process -FilePath $py -WindowStyle Hidden -PassThru -RedirectStandardOutput "$out\console_$k.log" -RedirectStandardError "$out\console_err_$k.log" `
        -ArgumentList @('results\lhs_run\xfoil_kkt.py', $Run, $k, $Parts)
}
$jobs | Wait-Process
"$(Get-Date -Format s) parts done" | Out-File -Append "$out\launcher.log" -Encoding utf8
Start-Process -FilePath $py -WindowStyle Hidden -Wait -RedirectStandardOutput "$out\console_assemble.log" -RedirectStandardError "$out\console_err_assemble.log" `
    -ArgumentList @('results\lhs_run\xfoil_kkt.py', $Run, 'assemble')
"$(Get-Date -Format s) end" | Out-File -Append "$out\launcher.log" -Encoding utf8
