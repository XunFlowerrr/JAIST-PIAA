$root = 'D:\PINWA\PROJECT\JAIST-PIAA'
Set-Location $root
$env:PYTHONUTF8 = "1"          # กัน UnicodeEncodeError ตอน redirect print ไทยลงไฟล์
$env:PYTHONIOENCODING = "utf-8"
$py  = "$root\.venv\Scripts\python.exe"
$log = "$root\output\logs\final_compare.log"
New-Item -ItemType Directory -Force "$root\output\logs" | Out-Null
"" | Set-Content $log
function Log($m){ Add-Content $log "$(Get-Date -Format 'HH:mm:ss')  $m" }
function Run($label,[string[]]$a){ Log "=== $label ==="; & $py @a *>> $log; if($LASTEXITCODE -ne 0){Log "$label FAILED $LASTEXITCODE"; exit 1}; Log "=== $label DONE ===" }

# exp1 เต็ม (6 conditions) ด้วย StandardScaler downstream — CLIP + VLM-LT15
Run "exp1 CLIP" @("$root\src\experiments\exp1_main.py","--data_dir","$root\Dataset\maked","--features","$root\clip_features.npz","--n_train_list","10,25,50,100","--out_prefix","exp1")
Run "exp1 VLM-LT15" @("$root\src\experiments\exp1_main.py","--data_dir","$root\Dataset\maked","--features","$root\vlm_LT15.npz","--n_train_list","10,25,50,100","--out_prefix","exp1_vlm")
Run "exp1 Qwen2-vision" @("$root\src\experiments\exp1_main.py","--data_dir","$root\Dataset\maked","--features","$root\qwen2vl_features.npz","--n_train_list","10,25,50,100","--out_prefix","exp1_qwen2")

# Wilcoxon Hybrid vs Direct (ใหม่ ใต้ StandardScaler)
Run "wilcoxon CLIP" @("$root\src\experiments\wilcoxon_hybrid_vs_direct.py","--per_user","$root\output\exp1_per_user.csv","--label","CLIP")
Run "wilcoxon VLM" @("$root\src\experiments\wilcoxon_hybrid_vs_direct.py","--per_user","$root\output\exp1_vlm_per_user.csv","--label","VLM")

Log "=== ALL DONE ==="
