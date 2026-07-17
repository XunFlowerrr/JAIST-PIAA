$root = 'D:\PINWA\PROJECT\JAIST-PIAA'
Set-Location $root
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
$py  = "$root\.venv\Scripts\python.exe"
$log = "$root\output\logs\finetune_clip.log"
New-Item -ItemType Directory -Force "$root\output\logs" | Out-Null
"" | Set-Content $log
function Log($m){ Add-Content $log "$(Get-Date -Format 'HH:mm:ss')  $m" }
function Run($label,[string[]]$a){ Log "=== $label ==="; & $py @a *>> $log; if($LASTEXITCODE -ne 0){Log "$label FAILED $LASTEXITCODE"; exit 1}; Log "=== $label DONE ===" }

Run "finetune CLIP -> emotion" @("$root\src\data\finetune_clip.py","--target","emotion","--images_dir","$root\Dataset\sample","--ratings_csv","$root\Dataset\maked\ratings.csv","--out","$root\clip_ft_emotion.npz","--epochs","8","--batch_size","12")
Run "finetune CLIP -> overall" @("$root\src\data\finetune_clip.py","--target","overall","--images_dir","$root\Dataset\sample","--ratings_csv","$root\Dataset\maked\ratings.csv","--out","$root\clip_ft_overall.npz","--epochs","8","--batch_size","12")

Run "exp1 CLIP-ft-emotion" @("$root\src\experiments\exp1_main.py","--data_dir","$root\Dataset\maked","--features","$root\clip_ft_emotion.npz","--n_train_list","10,25,50,100","--out_prefix","exp1_clipft_emo")
Run "exp1 CLIP-ft-overall" @("$root\src\experiments\exp1_main.py","--data_dir","$root\Dataset\maked","--features","$root\clip_ft_overall.npz","--n_train_list","10,25,50,100","--out_prefix","exp1_clipft_ovr")

Log "=== ALL DONE ==="
