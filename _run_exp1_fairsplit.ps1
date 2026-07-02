$root = 'D:\PINWA\PROJECT\JAIST-PIAA'
Set-Location $root
$py   = "$root\.venv\Scripts\python.exe"
$log  = "$root\output\exp1_fairsplit.log"
$err  = "$root\output\exp1_fairsplit.err"

New-Item -ItemType Directory -Force "$root\output" | Out-Null
"" | Set-Content $log
"" | Set-Content $err

function Log($msg) {
    Add-Content -Path $log -Value "$(Get-Date -Format 'HH:mm:ss')  $msg"
}

function Run($label, [string[]]$a) {
    Log "=== $label ==="
    & $py @a 2>>$err
    if ($LASTEXITCODE -ne 0) { Log "$label FAILED (exit $LASTEXITCODE)"; exit 1 }
    Log "=== $label DONE ==="
}

Run "CLIP (fair split)" @(
    "$root\src\experiments\exp1_main.py",
    "--data_dir", "$root\Dataset\maked",
    "--features", "$root\clip_features.npz",
    "--n_train_list", "10,25,50,100",
    "--out_prefix", "exp1"
)

Run "Qwen2 (fair split)" @(
    "$root\src\experiments\exp1_main.py",
    "--data_dir", "$root\Dataset\maked",
    "--features", "$root\qwen2vl_features.npz",
    "--n_train_list", "10,25,50,100",
    "--out_prefix", "exp1_qwen2"
)

Run "Aggregate" @(
    "$root\src\experiments\aggregate_final.py",
    "--exp1_csv", "$root\output\exp1_summary.csv",
    "--exp1_qwen2_csv", "$root\output\exp1_qwen2_summary.csv"
)

Log "=== ALL DONE ==="
