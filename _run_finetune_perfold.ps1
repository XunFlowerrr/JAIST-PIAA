$root = 'D:\PINWA\PROJECT\JAIST-PIAA'
Set-Location $root
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
$py  = "$root\.venv\Scripts\python.exe"
$status = "$root\output\logs\perfold_status.log"
New-Item -ItemType Directory -Force "$root\output\logs" | Out-Null
"" | Set-Content $status
function Mark($m){ Add-Content $status "$(Get-Date -Format 'MM-dd HH:mm:ss')  $m" }

function FT($fold,$tgt){
  $out = "$root\clip_ftpf_${tgt}_fold${fold}.npz"
  if(Test-Path $out){ Mark "SKIP ft $tgt fold$fold (exists)"; return }
  Mark "START ft $tgt fold$fold"
  & $py "$root\src\data\finetune_clip_perfold.py" --fold $fold --target $tgt --out $out --epochs 8 --batch_size 12 > "$root\output\logs\ft_${tgt}_fold${fold}.txt" 2>&1
  if($LASTEXITCODE -ne 0){ Mark "FAIL ft $tgt fold$fold ($LASTEXITCODE)"; exit 1 }
  Mark "DONE ft $tgt fold$fold"
}

function PIAA($tgt,$prefix){
  Mark "START piaa $tgt"
  & $py "$root\src\experiments\exp1_perfold.py" --data_dir "$root\Dataset\maked" --features_pattern "clip_ftpf_${tgt}_fold{fold}.npz" --n_train_list "10,25,50,100" --out_prefix $prefix > "$root\output\logs\piaa_${tgt}.txt" 2>&1
  if($LASTEXITCODE -ne 0){ Mark "FAIL piaa $tgt ($LASTEXITCODE)"; exit 1 }
  Mark "DONE piaa $tgt"
}

# overall ก่อน (headline) แล้ว emotion
foreach($f in 1..5){ FT $f "overall" }
PIAA "overall" "exp1_ftpf_ovr"
foreach($f in 1..5){ FT $f "emotion" }
PIAA "emotion" "exp1_ftpf_emo"

Mark "ALL DONE"
