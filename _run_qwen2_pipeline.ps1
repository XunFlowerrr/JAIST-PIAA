$root = 'D:\PINWA\PROJECT\JAIST-PIAA'
$py   = "$root\.venv\Scripts\python.exe"
$log  = "$root\output\qwen2_pipeline.log"
$err  = "$root\output\qwen2_pipeline.err"

New-Item -ItemType Directory -Force "$root\output" | Out-Null
"" | Set-Content $log
"" | Set-Content $err

function Log($msg) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $msg"
    Add-Content -Path $log -Value $line
}

function Run($step, [string[]]$cmdArgs) {
    Log "=== STEP $step ==="
    # รัน python แล้วส่ง stdout ต่อ + stderr ไป .err
    & $py @cmdArgs 2>>$err
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Log "STEP $step FAILED (exit $code)"
        exit 1
    }
    Log "=== STEP $step DONE ==="
}

Run "1/3: Extract Qwen2-VL features" @(
    "$root\code\data\extract_qwen2vl_features.py",
    "--images_dir", "$root\Dataset\sample",
    "--ratings_csv", "$root\Dataset\maked\ratings.csv",
    "--out", "$root\qwen2vl_features.npz",
    "--batch_size", "4"
)

Run "2/3: Ridge PIAA Qwen2-VL" @(
    "$root\code\experiments\exp1_main.py",
    "--data_dir", "$root\Dataset\maked",
    "--features", "$root\qwen2vl_features.npz",
    "--n_train_list", "10,25,50,100",
    "--out_prefix", "exp1_qwen2"
)

Run "3/3: Aggregate" @(
    "$root\code\experiments\aggregate_final.py",
    "--exp1_csv", "$root\output\exp1_summary.csv",
    "--exp1_qwen2_csv", "$root\output\exp1_qwen2_summary.csv"
)

Log "=== ALL DONE ==="
