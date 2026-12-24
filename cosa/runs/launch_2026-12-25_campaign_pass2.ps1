# 2026-12-25: second pass of the campaign of launch_2026-12-23_campaign.ps1 (it skips what is finished):
#   - seeds 3 and 4 of every method;
#   - ego_classique and ego_corrige seed 1 again: their first runs (folders *_s1_loadbias) were charged 1.7-1.8 times
#     the usual code time per level-1 run (machine slowed between 14:50 and 17:35 on 24/12, cause not identified) and
#     spent the whole budget in their start design;
#   - ego2_import (annex: EGO 2 on the force model imported from the reference run), every seed.
# Array parameters do not pass through "powershell -File", hence this wrapper.
#   schtasks /Create /TN "Adri campaign pass 2" /TR "powershell -NoP -EP Bypass -W Hidden -File C:\Users\SIM\Desktop\Code-Adri\Multifidelity-GP-Clean\cosa\runs\launch_2026-12-25_campaign_pass2.ps1" /SC ONCE /SD 01/01/2099 /ST 00:00 /IT /F
& "$PSScriptRoot\launch_2026-12-23_campaign.ps1" -Methods v2, ego_classique, ego_corrige, ego1, ego2, montee, ego2_import
