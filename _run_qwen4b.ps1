# =============================================================================
# SPEC งานที่ 1: Qwen3-VL-4B replication (ตาม Ryu & Yanaka arXiv:2604.11374)
# =============================================================================
# ⚠️ ต้องรันบนเครื่อง RTX 5090 เท่านั้น — 4B fp16 ใช้ ~8-9 GB
#    (RTX 2080 8GB ไม่พอ: เหลือว่างจริง ~6.2 GB → ตรวจสอบแล้ว 2026-07-17)
#
# รันคำสั่งเดียวจบทั้ง 1.1 → 1.4:
#     powershell -ExecutionPolicy Bypass -File _run_qwen4b.ps1
#
# resume ได้: ถ้า vlm4b_features.npz มีอยู่แล้วจะข้ามขั้น extract (ขั้นที่แพงสุด)
# เวลาที่คาด: extract ~15-18 ชม. (8B ใช้ ~30 ชม.) + sweep ~1 ชม. + exp1 ~10 นาที
#
# หลักการที่ยึด: fair split + dedup + StandardScaler + leak-free, n_folds=5
#                ไม่เขียนทับไฟล์เดิม (ทุก output เป็นชื่อ vlm4b_* ใหม่หมด)
# =============================================================================
$root = 'D:\PINWA\PROJECT\JAIST-PIAA'
Set-Location $root
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
$py = "$root\.venv\Scripts\python.exe"

New-Item -ItemType Directory -Force "$root\output\logs" | Out-Null
$log = "$root\output\logs\qwen4b.log"
"" | Set-Content $log

function Log($m) {
    $line = "$(Get-Date -Format 'MM-dd HH:mm:ss')  $m"
    Add-Content $log $line
    Write-Host $line
}
function Run($label, [string[]]$a) {
    Log "=== START $label ==="
    $t0 = Get-Date
    & $py @a *>> $log
    if ($LASTEXITCODE -ne 0) { Log "!! $label FAILED (exit $LASTEXITCODE) — หยุด"; exit 1 }
    Log "=== DONE $label (ใช้เวลา $([math]::Round(((Get-Date)-$t0).TotalMinutes,1)) นาที) ==="
}

# --- ตรวจ GPU ก่อน กันรันแล้วพังตอนโหลดโมเดล -------------------------------
$freeMB = (nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1)
Log "GPU free = $freeMB MiB"
if ([int]$freeMB -lt 12000) {
    Log "!! VRAM ว่าง $freeMB MiB — 4B fp16 ต้องการ ~9-10 GB ขึ้นไป"
    Log "   เครื่องนี้น่าจะไม่ใช่ 5090 → หยุดก่อนเสียเวลา (แก้เลข 12000 ถ้ามั่นใจ)"
    exit 1
}

# --- 1.1 Extract features ทุก layer (LT+LV) รอบเดียว -----------------------
# config เดียวกับ 8B เป๊ะ เปลี่ยนแค่ model
if (Test-Path "$root\vlm4b_features.npz") {
    Log "SKIP 1.1 extract (vlm4b_features.npz มีอยู่แล้ว)"
} else {
    Run "1.1 extract Qwen3-VL-4B (ทุก layer, LT+LV)" @(
        "$root\src\data\extract_vlm_features.py",
        "--images_dir", "$root\Dataset\sample",
        "--ratings_csv", "$root\Dataset\maked\ratings.csv",
        "--model", "Qwen/Qwen3-VL-4B-Instruct",
        "--prompt", "Assess the aesthetics of this image.",
        "--save_layers", "all",
        "--out", "$root\vlm4b_features.npz"
    )
}

# --- 1.2 Sweep layer หา LT/LV ที่ดีสุดบน XPASS-Vis --------------------------
# อย่าเชื่อว่า LT15 (ของเปเปอร์/ของ 8B) จะดีสุดกับ 4B — sweep เองเสมอ
Run "1.2 layer sweep (LT+LV ทุก layer, n_train=100)" @(
    "$root\src\experiments\vlm_layer_sweep.py",
    "--vlm", "$root\vlm4b_features.npz",
    "--data_dir", "$root\Dataset\maked",
    "--n_train", "100",
    "--types", "LT,LV",
    "--layers", "all",
    "--out", "vlm4b_layer_sweep.csv"
)

# --- เลือก best (type, layer) จากผล sweep โดยอัตโนมัติ ----------------------
$best = & $py -c @"
import pandas as pd
d = pd.read_csv(r'$root\output\vlm4b_layer_sweep.csv').sort_values('CCC', ascending=False)
print(d.iloc[0]['type'], int(d.iloc[0]['layer']))
"@
$bt, $bl = $best.Trim().Split(" ")
Log "best layer จาก sweep: type=$bt layer=$bl  (เทียบ 8B ของเรา = LT15, เปเปอร์ = LT mid-late)"

Run "1.2b สกัด best layer → vlm4b_${bt}${bl}.npz" @(
    "$root\src\data\select_vlm_layer.py",
    "--vlm", "$root\vlm4b_features.npz",
    "--type", $bt, "--layer", $bl,
    "--out", "$root\vlm4b_${bt}${bl}.npz"
)

# --- 1.3 Full pipeline: Direct + Hybrid ที่ n=10/25/50/100 ------------------
Run "1.3 exp1 Qwen3-VL-4B (Direct+Hybrid, 4 support sizes)" @(
    "$root\src\experiments\exp1_main.py",
    "--data_dir", "$root\Dataset\maked",
    "--features", "$root\vlm4b_${bt}${bl}.npz",
    "--n_train_list", "10,25,50,100",
    "--out_prefix", "exp1_vlm4b"
)

Run "1.3b Wilcoxon Hybrid vs Direct" @(
    "$root\src\experiments\wilcoxon_hybrid_vs_direct.py",
    "--per_user", "$root\output\exp1_vlm4b_per_user.csv",
    "--label", "VLM4B"
)

# --- 1.4 เพิ่มแถว 4B เข้าตารางหลัก -----------------------------------------
Run "1.4 update master_comparison_full.csv" @(
    "$root\src\experiments\update_master_comparison.py",
    "--summary", "$root\output\exp1_vlm4b_summary.csv",
    "--model", "Ridge-Qwen3-VL-4B-$bt$bl"
)

Log "=== ALL DONE ==="
Log "ผลที่ได้: vlm4b_layer_sweep.csv / exp1_vlm4b_{summary,per_user}.csv /"
Log "          wilcoxon_VLM4B_ccc.csv / master_comparison_full.csv (เพิ่มแถว 4B)"
Log ""
Log "ขั้นต่อไป (ทำเองหลังดูผล): เทียบ 4B vs 8B ในตารางหลัก —"
Log "  ถ้า 4B ใกล้เคียง/ดีกว่า 8B = finding ที่ดี (โมเดลเล็กในตระกูลเดียวกันสู้ได้ = ประหยัด compute)"
Log "  และเช็คว่า best layer ตรงกับเปเปอร์ (LT mid-late) + ตรงกับ 8B ของเรา (LT15) ไหม"
