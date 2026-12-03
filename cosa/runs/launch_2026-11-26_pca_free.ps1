# 2026-11-26, asked by Adrian (plan B): the FREE section domain (no curvature rule: upper surface not forced convex,
# no lower sign zones), Ixx/v >= 0.95, then its PCA, search box (k 10) and validation against the convex domain of 11/11.
#   schtasks /Create /TN "Adri pca free" /TR "powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File <this file>" /SC ONCE /SD 01/01/2099 /ST 23:59 /F
Set-Location (Split-Path $PSScriptRoot -Parent)
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$python = (Resolve-Path '..\.venv-mds\Scripts\python.exe').Path
$status = 'runs\pca_free.status'
& $python scripts\build_section_pca.py --ixx-v-factor 0.95 --free-curvature --name section_pca_free_ixxv095 *> runs\pca_free_build.out
"pca exit $LASTEXITCODE" | Out-File -Append $status
$run = (Get-ChildItem runs -Directory -Filter '*_section_pca_free_ixxv095' | Sort-Object Name | Select-Object -Last 1).Name
"run $run" | Out-File -Append $status
& $python scripts\build_search_box.py --pca-run "runs/$run" --k 10 *> runs\pca_free_box.out
"box exit $LASTEXITCODE" | Out-File -Append $status
& $python scripts\validate_section_pca.py --pca-run "runs/$run" --compare runs/2026-11-11_1054_section_pca_convex_ixxv095 --k 10 *> runs\pca_free_validate.out
"validate exit $LASTEXITCODE" | Out-File -Append $status
