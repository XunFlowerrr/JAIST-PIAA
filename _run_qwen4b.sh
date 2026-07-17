#!/usr/bin/env bash
# =============================================================================
# SPEC งานที่ 1: Qwen3-VL-4B replication (ตาม Ryu & Yanaka arXiv:2604.11374)
# =============================================================================
# ⚠️ ต้องรันบนเครื่อง RTX 5090 เท่านั้น — 4B fp16 ใช้ ~8-9 GB
#    (RTX 2080 8GB ไม่พอ: เหลือว่างจริง ~6.2 GB)
#
# รันคำสั่งเดียวจบทั้ง 1.1 → 1.4:
#     chmod +x _run_qwen4b.sh
#     ./_run_qwen4b.sh
#
# resume ได้: ถ้า vlm4b_features.npz มีอยู่แล้วจะข้ามขั้น extract (ขั้นที่แพงสุด)
#
# หลักการที่ยึด: fair split + dedup + StandardScaler + leak-free, n_folds=5
#                ไม่เขียนทับไฟล์เดิม (ทุก output เป็นชื่อ vlm4b_* ใหม่หมด)
# =============================================================================

# หา root path จาก directory ของตัวสคริปต์เอง
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
root="$DIR"
cd "$root" || exit 1

export PYTHONUTF8="1"
export PYTHONIOENCODING="utf-8"

# ตรวจหา Python interpreter
py="$root/.venv/bin/python"
if [ ! -f "$py" ]; then
    if command -v python3 &> /dev/null; then
        py="python3"
    else
        py="python"
    fi
fi

mkdir -p "$root/output/logs"
log="$root/output/logs/qwen4b.log"
echo "" > "$log"

log_msg() {
    local line="$(date +'%m-%d %H:%M:%S')  $1"
    echo "$line" >> "$log"
    echo "$line"
}

run_task() {
    local label="$1"
    shift
    log_msg "=== START $label ==="
    local t0=$(date +%s)
    
    # รันสคริปต์ Python และโยน output ทั้งหมดเข้า log file
    $py "$@" >> "$log" 2>&1
    local status=$?
    
    if [ $status -ne 0 ]; then
        log_msg "!! $label FAILED (exit $status) — หยุด"
        exit 1
    fi
    
    local t1=$(date +%s)
    local dt_sec=$((t1 - t0))
    local dt_min=$($py -c "print(round($dt_sec / 60.0, 1))")
    log_msg "=== DONE $label (ใช้เวลา $dt_min นาที) ==="
}

# --- ตรวจ GPU ก่อน กันรันแล้วพังตอนโหลดโมเดล -------------------------------
if command -v nvidia-smi &> /dev/null; then
    freeMB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d '[[:space:]]')
    log_msg "GPU free = $freeMB MiB"
    if [ -n "$freeMB" ] && [ "$freeMB" -lt 12000 ]; then
        log_msg "!! VRAM ว่าง $freeMB MiB — 4B fp16 ต้องการ ~9-10 GB ขึ้นไป"
        log_msg "   เครื่องนี้น่าจะไม่ใช่ 5090 → หยุดก่อนเสียเวลา (แก้เลข 12000 ถ้ามั่นใจ)"
        exit 1
    fi
else
    log_msg "WARNING: ไม่พบคำสั่ง nvidia-smi — ข้ามการตรวจ GPU VRAM (ระวังโมเดลโหลดไม่สำเร็จ)"
fi

# --- 1.0 (Optional) Pre-cache model ----------------------------------------
# $py "$root/src/data/download_models.py" --models Qwen/Qwen3-VL-4B-Instruct

# --- 1.1 Extract features ทุก layer (LT+LV) รอบเดียว -----------------------
# config เดียวกับ 8B เป๊ะ เปลี่ยนแค่ model
# ผ่าน --workers 6 และ --prefetch 8 เพื่อจูนเข้ากับ CPU 8 Cores + L4
if [ -f "$root/vlm4b_features.npz" ]; then
    log_msg "SKIP 1.1 extract (vlm4b_features.npz มีอยู่แล้ว)"
else
    run_task "1.1 extract Qwen3-VL-4B (ทุก layer, LT+LV)" \
        "$root/src/data/extract_vlm_features.py" \
        "--images_dir" "$root/Dataset/sample" \
        "--ratings_csv" "$root/Dataset/maked/ratings.csv" \
        "--model" "Qwen/Qwen3-VL-4B-Instruct" \
        "--prompt" "Assess the aesthetics of this image." \
        "--save_layers" "all" \
        "--out" "$root/vlm4b_features.npz" \
        "--workers" "6" \
        "--prefetch" "8"
fi

# --- 1.2 Sweep layer หา LT/LV ที่ดีสุดบน XPASS-Vis --------------------------
# อย่าเชื่อว่า LT15 (ของเปเปอร์/ของ 8B) จะดีสุดกับ 4B — sweep เองเสมอ
# เช็คหากมีไฟล์ผล sweep เดิมเพื่อข้าม ไม่ให้ error จาก vlm_layer_sweep.py
if [ -f "$root/output/vlm4b_layer_sweep.csv" ]; then
    log_msg "SKIP 1.2 layer sweep (vlm4b_layer_sweep.csv มีอยู่แล้ว)"
else
    run_task "1.2 layer sweep (LT+LV ทุก layer, n_train=100)" \
        "$root/src/experiments/vlm_layer_sweep.py" \
        "--vlm" "$root/vlm4b_features.npz" \
        "--data_dir" "$root/Dataset/maked" \
        "--n_train" "100" \
        "--types" "LT,LV" \
        "--layers" "all" \
        "--out" "vlm4b_layer_sweep.csv"
fi

# --- เลือก best (type, layer) จากผล sweep โดยอัตโนมัติ ----------------------
best_out=$($py -c "import pandas as pd; d = pd.read_csv('$root/output/vlm4b_layer_sweep.csv').sort_values('CCC', ascending=False); print(d.iloc[0]['type'], int(d.iloc[0]['layer']))")
read -r bt bl <<< "$best_out"
log_msg "best layer จาก sweep: type=$bt layer=$bl  (เทียบ 8B ของเรา = LT15, เปเปอร์ = LT mid-late)"

run_task "1.2b สกัด best layer → vlm4b_${bt}${bl}.npz" \
    "$root/src/data/select_vlm_layer.py" \
    "--vlm" "$root/vlm4b_features.npz" \
    "--type" "$bt" \
    "--layer" "$bl" \
    "--out" "$root/vlm4b_${bt}${bl}.npz"

# --- 1.3 Full pipeline: Direct + Hybrid ที่ n=10/25/50/100 ------------------
run_task "1.3 exp1 Qwen3-VL-4B (Direct+Hybrid, 4 support sizes)" \
    "$root/src/experiments/exp1_main.py" \
    "--data_dir" "$root/Dataset/maked" \
    "--features" "$root/vlm4b_${bt}${bl}.npz" \
    "--n_train_list" "10,25,50,100" \
    "--out_prefix" "exp1_vlm4b"

run_task "1.3b Wilcoxon Hybrid vs Direct" \
    "$root/src/experiments/wilcoxon_hybrid_vs_direct.py" \
    "--per_user" "$root/output/exp1_vlm4b_per_user.csv" \
    "--label" "VLM4B"

# --- 1.4 เพิ่มแถว 4B เข้าตารางหลัก -----------------------------------------
run_task "1.4 update master_comparison_full.csv" \
    "$root/src/experiments/update_master_comparison.py" \
    "--summary" "$root/output/exp1_vlm4b_summary.csv" \
    "--model" "Ridge-Qwen3-VL-4B-$bt$bl"

log_msg "=== ALL DONE ==="
log_msg "ผลที่ได้: vlm4b_layer_sweep.csv / exp1_vlm4b_{summary,per_user}.csv /"
log_msg "          wilcoxon_VLM4B_ccc.csv / master_comparison_full.csv (เพิ่มแถว 4B)"
log_msg ""
log_msg "ขั้นต่อไป (ทำเองหลังดูผล): เทียบ 4B vs 8B ในตารางหลัก —"
log_msg "  ถ้า 4B ใกล้เคียง/ดีกว่า 8B = finding ที่ดี (โมเดลเล็กในตระกูลเดียวกันสู้ได้ = ประหยัด compute)"
log_msg "  และเช็คว่า best layer ตรงกับเปเปอร์ (LT mid-late) + ตรงกับ 8B ของเรา (LT15) ไหม"
