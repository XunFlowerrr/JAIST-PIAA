# วิธีรัน VLM feature extraction (สำหรับเครื่อง GPU แรงๆ เช่น RTX 5090)

สกริปต์นี้ดึง hidden features จาก Qwen3-VL ตามเปเปอร์
**Ryu & Yanaka 2026 — "What Do VLMs Encode for PIAA?" (arXiv:2604.11374)**
เพื่อเอาไปเทียบกับ CLIP / ICI / MIR บนชุดข้อมูล XPASS-Vis

## สิ่งที่ต้องมี
- GPU (VRAM ≥ 12GB สำหรับ 4B; RTX 5090 32GB สบายๆ รัน 8B ได้)
- โฟลเดอร์ `Dataset/` ของ XPASS-Vis (ไม่ได้อยู่ใน git — ต้องก็อปมาวางที่ root ของ repo)
  - `Dataset/sample/` (รูป art/fashion/scenery)
  - `Dataset/maked/ratings.csv`

## ติดตั้ง
```bash
git clone https://github.com/pinwap/JAIST-PIAA.git
cd JAIST-PIAA
# วาง Dataset/ ที่นี่
uv venv && uv pip install "transformers>=4.57" accelerate torch torchvision pillow tqdm pandas numpy
```

## รัน (ครั้งเดียวพอ)
```bash
python src/data/extract_vlm_features.py \
  --images_dir Dataset/sample \
  --ratings_csv Dataset/maked/ratings.csv \
  --out vlm_features.npz \
  --model Qwen/Qwen3-VL-4B-Instruct
```

> **เช็ค model id ก่อน:** ยืนยันชื่อ repo บน HuggingFace ให้ตรง
> (`Qwen/Qwen3-VL-4B-Instruct` หรือ `-8B-`, `-2B-`). ถ้าอยากได้ผลดีสุดและ VRAM พอ
> ใช้ `--model Qwen/Qwen3-VL-8B-Instruct` ได้เลย

## ได้อะไรกลับมา
ไฟล์เดียว `vlm_features.npz` (~1–3 GB) — เก็บ avg-pool ของ **ทุก layer** ทั้ง
- `LT` = text tokens (เปเปอร์ใช้ layer 15 เป็นผลหลัก)
- `LV` = image tokens

→ ส่งไฟล์นี้กลับมา (ผ่าน Google Drive) แล้วเราจะ sweep เลือก layer ที่ดีสุดเองในเครื่อง
**ไม่ต้องรัน VLM ซ้ำ** เว้นแต่จะเปลี่ยนขนาดโมเดล (2B/4B/8B) หรือเปลี่ยน prompt

## เวลาโดยประมาณ (RTX 5090)
- download โมเดล 4B: ~8GB (ครั้งแรกครั้งเดียว)
- extract 6,526 รูป: **~20–40 นาที** (4B) / ~40–60 นาที (8B)
- รวม ≈ 30–50 นาที
