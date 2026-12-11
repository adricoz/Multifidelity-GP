# Multi-start comparison of the two searches, one run after the other, independent of any Claude session:
#   the EGO in the alpha0 band (band_ego.py) with several seeds, and the coupled gradient ascent (coupled_ascent.py)
#   from several admissible sections of the random cloud. Same budget of sections for every run.
# First, the combo: the EGO in the band given by the first gradients of the ascent from MC2 alone (band_ego.py
#   --band_from); its budget is the common one minus the sections these gradients cost.
# Second, the two-level EGO of the night of 02/12 (night_search.py: the law, then the chain) with the same equilibrium
#   rule and the same budget as the others; its starting data (MC2 and the random sections with the rule "fastest")
#   are computed first if they do not exist (profile_fastest.py).
# A run whose folder already holds a finished log is skipped, so the task can be started again after a stop.
# Launch:  schtasks /Run /TN "Adri cosa multistart"     Stop:  create results\multistart_STOP (the current run finishes)
param([int[]]$Seeds = @(1, 2, 3), [string[]]$Starts = @('e00033', 'e00004', 'e00003'), [int]$Sections = 220,
      [string]$Day = '2026-12-03', [string]$Profile = 'profile_v2', [double]$Loss = 0.05, [int]$GradientSections = 45,
      [string]$StartFile = 'results\night_search_2026-12-02\evaluations.csv')     # the scores of the cloud sections (ids e00000..)
Set-Location 'C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa_study\02_domaine_convergence'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$py = (Resolve-Path '..\..\.venv-mds\Scripts\python.exe').Path
$log = 'results\multistart.log'
Remove-Item 'results\multistart_STOP' -ErrorAction SilentlyContinue
schtasks /Run /TN 'Adri keep-awake' | Out-Null
$runs = @()
$runs += , @("results\band_ego_${Day}_combo", 'band_ego.py', @('--band_from', "results\coupled_ascent_${Day}_1100", '--loss', $Loss.ToString([cultureinfo]::InvariantCulture),
                                                              '--sections', ($Sections - $GradientSections), '--hours', 2), 'search.log')
$runs += , @("results\night_search_${Day}_fastest", 'night_search.py', @('--profile_file', "results\profile_${Profile}_nf_llt_fastest.csv", '--rule', 'fastest',
                                                                    '--sections', $Sections, '--hours', 3), 'search.log')
# alternate the two methods, so that a stop leaves as many runs of each
for ($k = 0; $k -lt [math]::Max($Seeds.Count, $Starts.Count); $k++) {
    if ($k -lt $Seeds.Count) { $runs += , @("results\band_ego_${Day}_seed$($Seeds[$k])", 'band_ego.py', @('--seed', $Seeds[$k], '--sections', $Sections, '--hours', 2), 'search.log') }
    if ($k -lt $Starts.Count) { $runs += , @("results\coupled_ascent_${Day}_$($Starts[$k])", 'coupled_ascent.py', @('--start', "${StartFile}:$($Starts[$k])", '--sections', $Sections, '--hours', 2), 'ascent.log') }
}
foreach ($run in $runs) {
    if (Test-Path 'results\multistart_STOP') { break }
    $folder, $script, $options, $logName = $run
    if ((Test-Path "$folder\$logName") -and (Select-String -Path "$folder\$logName" -Pattern ' end: ' -Quiet)) { continue }
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'coupled_ascent|night_worker|band_ego' }) { Start-Sleep 20 }
    New-Item -ItemType Directory -Force $folder | Out-Null
    if ($script -eq 'night_search.py' -and -not (Test-Path "results\profile_${Profile}_nf_llt_fastest.csv")) {
        "$(Get-Date -Format s) start profile_fastest" | Out-File -Append $log -Encoding utf8
        & $py 'results\lhs_run\profile_fastest.py' $Profile *>> 'results\profile_fastest_console.log'
    }
    "$(Get-Date -Format s) start $folder" | Out-File -Append $log -Encoding utf8
    & $py "results\lhs_run\$script" $folder --profile $Profile @options *>> "$folder\console.log"
    "$(Get-Date -Format s) end $folder, exit $LASTEXITCODE" | Out-File -Append $log -Encoding utf8
}
"$(Get-Date -Format s) all done" | Out-File -Append $log -Encoding utf8
