# File Inventory — .npz features และ .ps1 runner

> อัปเดต 2026-07-17 — เอกสารนี้บอกว่าไฟล์ feature (.npz) และสคริปต์รัน (.ps1) แต่ละตัว
> คืออะไร ใครใช้ สร้างใหม่ยังไง และตัวไหน "อย่าใช้" (เวอร์ชันที่มี leak)

---

## 1. ไฟล์ .npz (feature files)

**นโยบายใหม่ (2026-07-17):** commit `.npz` ขึ้น repo ให้หมด **ยกเว้น `vlm_features.npz`**
→ ไม่ต้อง zip ส่ง Drive อีก และไฟล์ไม่หายเงียบแบบที่เกิดกับ `clip_features.npz`

| | ขนาด | commit ได้ไหม |
|---|---|---|
| GitHub hard limit | 100 MB/ไฟล์ | เกินแล้ว push ไม่ผ่าน |
| GitHub warning | 50 MB/ไฟล์ | ผ่าน แต่มี warning |
| `vlm_features.npz` | **3.5 GB** | ❌ เกิน hard limit 35 เท่า → ยัง ignore |
| `vlm_LT15.npz` | 61 MB | ✅ (เกิน warning แต่ผ่าน) |
| ที่เหลือทั้งหมด | ≤ 18 MB | ✅ |

รวมที่ commit ~285 MB → repo ยังเล็กกว่าลิมิตที่ GitHub แนะนำ (1 GB) มาก

⚠️ **`vlm_features.npz` เป็นไฟล์เดียวที่ยังไม่มี backup ใน git** — เป็นผลของ GPU ~30 ชม.
**ห้ามลบเด็ดขาด** ถ้าหายต้องรัน 5090 ใหม่ 30 ชม. (ตัวกลั่นแล้ว `vlm_LT15.npz` อยู่ใน repo
→ ถ้าหายจริง งาน exp1 ยังรอด เสียแค่ความสามารถ sweep layer ใหม่)

| ไฟล์ | ขนาด | shape | คืออะไร | สคริปต์ที่ใช้ |
|---|---|---|---|---|
| `clip_features.npz` | 12 MB | [6526, 512] | **CLIP ViT-B/16 frozen** (baseline หลัก) — L2-normalized ตอน extract | `exp1_main.py`, `exp3_emotion_help.py`, `emotion_help_cases.py`, `exp075_personal_pipeline.py`, `direct_baseline_stdscaler.py` |
| `vlm_features.npz` | 3.68 GB | LT/LV × 37 layers | **Qwen3-VL-8B ดิบ ทุก layer** (LT=text tokens, LV=image tokens) — ของแพงสุด ใช้ GPU ~30 ชม. | `vlm_layer_sweep.py`, `select_vlm_layer.py` |
| `vlm_LT15.npz` | 64 MB | [6526, 4096] | สกัดจาก `vlm_features.npz` เอา LT layer 15 (ชั้นที่เปเปอร์ Ryu & Yanaka ใช้) | `exp1_main.py` (แถว Qwen3-VL-8B) |
| `clip_ftpf_overall_fold{1..5}.npz` | 5 × 18.6 MB | [6526, 768] | **CLIP fine-tune → overall แบบ leak-free ต่อ fold** (ชุดสะอาด) | `exp1_perfold.py` |
| `clip_ftpf_emotion_fold{1..5}.npz` | 5 × 18.6 MB | [6526, 768] | **CLIP fine-tune → emotion แบบ leak-free ต่อ fold** (ชุดสะอาด = backbone ที่ดีที่สุด CCC 0.400) | `exp1_perfold.py`, `exp2_trait_mediation.py` |
| `clip_ft_emotion.npz` | 18.6 MB | [6526, 768] | ⚠️ **เวอร์ชัน screen = มี data leak (Bug 4)** อย่าใช้ในตารางหลัก | `_run_finetune_clip.ps1` |
| `clip_ft_overall.npz` | 18.6 MB | [6526, 768] | ⚠️ **เวอร์ชัน screen = มี data leak (Bug 4)** อย่าใช้ในตารางหลัก | `_run_finetune_clip.ps1` |
| `traits.npz` | 3.7 KB | [129, 115] | user traits (demographic/interest/Big-5) 129 คน | `exp2_trait_mediation.py` |

### ทำไม frozen 512 มิติ แต่ fine-tuned 768 มิติ (ทั้งที่เป็น ViT-B/16 เหมือนกัน)

ไม่ใช่คนละ backbone — เป็นการ **ดึง feature คนละจุด** ของโมเดลเดียวกัน:

- `extract_clip_features.py` ใช้ `CLIPModel.get_image_features()` → ผ่าน **projection head** ที่ CLIP
  ใช้จับคู่ภาพกับข้อความ → ออกมา **512 มิติ**
- `finetune_clip*.py` ใช้ `CLIPVisionModel` → เอา hidden state ของ vision encoder ตรงๆ
  **ไม่ผ่าน projection head** → ออกมา **768 มิติ** (ตอน fine-tune ต่อหัวทำนายเอง projection เดิมไม่จำเป็น)

### ⚠️ เวอร์ชัน leak vs leak-free (Bug 4 — อย่าสับสน)

| ชุด | ไฟล์ | ผลที่ออกมา | ใช้ได้ไหม |
|---|---|---|---|
| screen (leak) | `clip_ft_*.npz` | `output/exp1_clipft_*_summary.csv` — art Hybrid 0.516 (เฟ้อ ~+0.09) | ❌ ใช้เป็น **leakage ablation** เท่านั้น |
| per-fold (สะอาด) | `clip_ftpf_*_fold{k}.npz` | `output/exp1_ftpf_*_summary.csv` — art Hybrid 0.478 | ✅ **ใช้ตัวนี้ในตารางหลัก** |

`clip_ft_*.npz` เก็บไว้เพราะตัวเลขจากมันคือ paper finding ชิ้นที่ 3 ("leakage ablation −0.09"
= หลักฐาน methodological rigor) ไม่ได้ตายทิ้ง แต่ **ห้ามหลุดเข้าตารางผลหลัก**

### วิธีสร้างใหม่ (ถ้าไฟล์หาย)

```powershell
# clip_features.npz — เร็ว (~15-30 นาที, CPU ก็ได้)
python src/data/extract_clip_features.py --images_dir Dataset/sample `
  --ratings_csv Dataset/maked/ratings.csv --out clip_features.npz

# qwen2vl_features.npz — ต้อง GPU
python src/data/extract_qwen2vl_features.py --images_dir Dataset/sample `
  --ratings_csv Dataset/maked/ratings.csv --out qwen2vl_features.npz --batch_size 4

# vlm_LT15.npz — สกัดจาก vlm_features.npz (ไม่ต้อง GPU)
python src/data/select_vlm_layer.py --vlm vlm_features.npz --type LT --layer 15 --out vlm_LT15.npz

# vlm_features.npz — แพงมาก (~30 ชม. บน RTX 5090) อย่าลบเด็ดขาด
# clip_ftpf_*, clip_ft_* — ดู _run_finetune_perfold.ps1 / _run_finetune_clip.ps1
```

### ไฟล์ที่ยังขาดอยู่

- `qwen2vl_features.npz` — **หายจากเครื่อง** (ถูกลบไปตอนไหนไม่ทราบ, gitignore → กู้ไม่ได้)
  ตัวเลข Qwen2-vision ในตารางหลัก (Direct 0.321 / Hybrid 0.357) มาจากไฟล์นี้
  ผลเก็บไว้ครบใน `output/exp1_qwen2_*.csv` แล้ว แต่ถ้าจะ **rerun ต้อง extract ใหม่** (ต้อง GPU)

---

## 2. ไฟล์ .ps1 (runner scripts)

| ไฟล์ | สถานะ | ทำอะไร |
|---|---|---|
| `_run_final_compare.ps1` | ✅ **ใช้อยู่ — driver หลัก** | exp1 ครบ 3 backbone (CLIP / VLM-LT15 / Qwen2) + Wilcoxon Hybrid vs Direct |
| `_run_finetune_perfold.ps1` | ✅ **ใช้อยู่ — ชุด leak-free** | fine-tune CLIP ต่อ fold (overall + emotion) → `exp1_perfold.py` มี resume (skip fold ที่ทำแล้ว) |
| `_run_finetune_clip.ps1` | ⚠️ **เก็บไว้เฉพาะ leakage ablation** | สร้าง `clip_ft_*.npz` เวอร์ชัน screen ที่มี leak — ไม่ใช่ pipeline ปกติ |

### ที่ลบไปแล้ว (2026-07-17)

| ไฟล์ | เหตุผลที่ลบ |
|---|---|
| `_run_exp1_fairsplit.ps1` | ถูก `_run_final_compare.ps1` ครอบทุก step แล้ว ส่วนที่เหลือคือ `aggregate_final.py` → `final_comparison.csv` ซึ่งเป็น **n_folds=1** ถูกแทนที่ด้วย `master_comparison_full.csv` (n_folds=5) |
| `_run_qwen2_pipeline.ps1` | **พัง** — ชี้ path `code\data\...` / `code\experiments\...` ซึ่งไม่มีแล้ว (โค้ดย้ายไป `src/` ตั้งแต่ 2 ก.ค.) คำสั่ง extract Qwen2 ที่ถูกต้องอยู่ใน docstring ของ `src/data/extract_qwen2vl_features.py` |
| `code/` (ทั้งโฟลเดอร์) | เหลือแต่ `__pycache__/*.pyc` 2 ไฟล์ ไม่มี `.py` เลย — ซากตอนย้ายไป `src/` |

ทั้งหมดอยู่ใน git history กู้คืนได้ด้วย `git checkout <commit> -- <path>`

---

## 3. หมายเหตุเรื่อง path

สคริปต์ทั้งหมด **hardcode ว่า .npz อยู่ที่ project root** (เช่น `PROJ / "clip_features.npz"`,
`"$root\clip_features.npz"`) → **อย่าย้าย .npz เข้าโฟลเดอร์ย่อย** โดยไม่แก้สคริปต์ทุกตัวพร้อมกัน
