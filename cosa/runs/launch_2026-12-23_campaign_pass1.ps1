# 2026-12-23: first pass of the campaign (launch_2026-12-23_campaign.ps1): seeds 0-2 of every method, started by itself
# once the reference task (run c9_v2_s0 and its two judges) has finished. Seeds 3-4 later = the launcher with its
# default seeds (finished runs and judges are skipped). A wrapper because an array parameter does not pass through
# `powershell -File`.
#   schtasks /Create /TN "Adri campaign pass 1" /TR "powershell -NoP -EP Bypass -W Hidden -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa\runs\launch_2026-12-23_campaign_pass1.ps1" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
$status = "$PSScriptRoot\campaign_2026-12-23.status"
while ($true) {
    $line = Get-Content $status -ErrorAction SilentlyContinue | Select-Object -Last 1
    if ($line -cmatch 'FAILED|stopped') { exit 1 }          # no reference run: nothing to compare with
    if ($line -cmatch 'campaign done') { break }
    Start-Sleep -Seconds 60
}
& "$PSScriptRoot\launch_2026-12-23_campaign.ps1" -Seeds 0, 1, 2
