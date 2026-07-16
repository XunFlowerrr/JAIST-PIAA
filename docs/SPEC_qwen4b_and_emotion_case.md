# SPEC สำหรับ Claude Code — Qwen3-VL-4B replication + Emotion-Help Case Analysis

เป้าหมาย venue: **ACII 2027** (top-tier ของสาขา affective computing)
โฟลเดอร์ผลลัพธ์: D:\Pin\STUDY\0CU\แลกเปลี่ยน\JAIST Internship2025\PIAA_project\output
Repo: github.com/pinwap/JAIST-PIAA (branch master)

หมายเหตุสำคัญก่อนเริ่ม:
- เปเปอร์ Ryu & Yanaka (arXiv:2604.11374) ใช้ **Qwen3-VL** (ไม่ใช่ Qwen2) variant 2B/4B/8B
- เปเปอร์พบว่า 2B/4B/8B ดีสุดคนละ attribute — ไม่ใช่ 4B ดีสุดแบบเหมารวม
- เปเปอร์ทดสอบบน AADB dataset ไม่ใช่ XPASS-Vis → layer ที่ดีสุดของเขาอาจไม่ตรงเรา ต้อง sweep เองเสมอ
- โค้ดเปเปอร์: https://github.com/ynklab/vlm-latent-piaa (ดูอ้างอิงได้ แต่ dataset เราต่าง)

================================================================
## งานที่ 1: Replicate Qwen3-VL-4B ตามเปเปอร์เป๊ะ
================================================================

ตอนนี้เรามี Qwen3-VL-8B แล้ว (vlm_features.npz, 37 layers, LT+LV, 4096-dim)
เพิ่ม 4B เพื่อ replicate เปเปอร์ให้ตรง (เปเปอร์ชู 4B ในหลาย attribute)

### 1.1 Extract features จาก Qwen3-VL-4B
ใช้ config เดียวกับ 8B ที่ทำสำเร็จแล้ว เปลี่ยนแค่ model:
- model: Qwen3-VL-4B-Instruct
- prompt: "Assess the aesthetics of this image."
- เก็บ hidden states ทุก layer (LT = text tokens, LV = image tokens) ใน 1 run
- avg-pool text tokens ต่อ layer
- output: vlm4b_features.npz (โครงเดียวกับ vlm_features.npz)

ต้องใช้ RTX 5090 (4B ~ 8-9GB, 2080 อาจไม่พอถ้ารวม overhead)
บันทึกเวลารันไว้ (เทียบกับ 8B ที่ใช้ ~30 ชม.)

### 1.2 Sweep layer หา LT ที่ดีสุดบน XPASS-Vis
- รัน Direct Ridge + StandardScaler ทุก layer (LT และ LV แยกกัน)
- fair split เดียวกับ ICI/MIR, dedup แล้ว, n_train=100
- วัด CCC และ SROCC
- output: vlm4b_layer_sweep.csv
- เทียบว่า best layer ของ 4B ตรงกับเปเปอร์ (LT mid-late) และตรงกับ 8B ของเราไหม

### 1.3 รัน full Hybrid pipeline ด้วย 4B best-layer
- ทั้ง Direct และ Hybrid ที่ n_train=10/25/50/100
- แบ่ง domain (art/fashion/landscape) + avg
- output: exp1_vlm4b_summary.csv + exp1_vlm4b_per_user.csv
- Wilcoxon Hybrid vs Direct: wilcoxon_VLM4B_ccc.csv

### 1.4 อัปเดตตารางหลัก
เพิ่มแถว Qwen3-VL-4B เข้า master_comparison_full.csv
เทียบ 4B vs 8B: ถ้า 4B ใกล้เคียงหรือดีกว่า 8B → เป็น finding ที่ดี
(สอดคล้องเปเปอร์ว่าโมเดลเล็กในตระกูลเดียวกันสู้ได้ = ประหยัด compute)

================================================================
## งานที่ 2: Emotion-Help Case Analysis (อาจารย์แนะนำ)
================================================================

คำถาม: emotion-mediation ช่วย CLIP "เมื่อไหร่" (positive case) และ
"ไม่ช่วย/ทำให้แย่ลง" (negative case) เมื่อไหร่?
เปลี่ยนจาก "รายงานค่าเฉลี่ย +0.073" เป็น "เข้าใจกลไก"

ใช้ข้อมูลที่มีแล้ว: exp1_per_user.csv (CLIP frozen, มี Direct/Hybrid ต่อ user ต่อ fold ต่อ domain)

### 2.1 สร้างตัวแปร delta ต่อ user
- delta_u = Hybrid_CCC(u) − Direct_CCC(u) ที่ n_train=100
- แบ่ง users เป็น 2 กลุ่ม: positive (delta>0, emotion ช่วย) / negative (delta≤0, emotion ไม่ช่วย)
- รายงาน: กี่ % เป็น positive, การกระจายของ delta (histogram)

### 2.2 หาว่าอะไรทำนาย positive vs negative (ทำ correlation)
สำหรับแต่ละ user คำนวณ feature เหล่านี้ แล้ว correlate กับ delta_u:
- (a) emo_r ต่อ user = ความแม่นการทายอารมณ์ของ user นั้น
  → สมมติฐานหลัก: emotion ช่วยเมื่อทายอารมณ์แม่น
- (b) variance ของ aesthetic rating ของ user (คนที่ให้คะแนนกระจาย vs เกาะกลุ่ม)
- (c) Direct_CCC(u) เอง → สมมติฐาน: emotion ช่วยคนที่ Direct อ่อน (มีที่ให้เสริม)
- (d) จำนวน rating ที่ไม่ซ้ำของ user (ถ้าต่างกัน)

output: emotion_help_analysis.csv (ต่อ user: delta, emo_r, rating_var, direct_ccc, ...)
+ correlation table: emotion_help_correlations.csv
+ scatter plots: delta vs แต่ละตัวแปร (บันทึกเป็น .png)

### 2.3 แยกตาม domain และ emotion ที่เสถียร (จาก RQ4)
- จาก RQ4 เรารู้: amused เสถียรสุด (0.570), nostalgic ผันผวนสุด (0.138)
- ดูว่า delta เป็นบวกมากในภาพ domain ไหน / ที่กระตุ้น emotion ไหน
- สมมติฐาน: emotion ช่วยมากในภาพที่กระตุ้นอารมณ์ที่ทายได้เสถียร
- output: emotion_help_by_domain.csv

### 2.4 Case study เชิงคุณภาพ (สำหรับ paper interpretability)
- เลือก 3 ภาพที่ emotion ช่วยชัดสุด (Hybrid >> Direct)
- เลือก 3 ภาพที่ emotion ทำให้แย่ลงชัดสุด (Hybrid << Direct)
- สำหรับแต่ละภาพ รายงาน: stimulus_id, domain, อารมณ์ที่ทาย vs จริง, คะแนนที่ทาย vs จริง
- output: emotion_help_case_studies.csv (+ ระบุ path รูปเพื่อเอาไปแปะใน paper)

================================================================
## หลักการที่ต้องยึด (สำคัญ)
================================================================
- อย่าเขียนทับไฟล์เดิม สร้างไฟล์ใหม่เสมอ
- ทุกตัวเลขต้องผ่าน: fair split + dedup + StandardScaler + leak-free
- ระบุ n_folds เสมอ (Ridge เฉลี่ย 5 folds แล้วหรือยัง)
- ถ้าเจอความไม่สอดคล้องกับตัวเลขเก่า ให้ flag ไว้ อย่าเงียบ
- ผลทุกอย่าง commit ขึ้น GitHub + อัปเดต docs/METHODOLOGY_LOG.md

================================================================
## ลำดับความสำคัญ (ถ้าเวลาจำกัด)
================================================================
1. งานที่ 2 (Emotion-Help Analysis) ก่อน — ใช้ข้อมูลที่มีแล้ว ไม่ต้อง GPU ตอบคำถามอาจารย์ตรง
2. งานที่ 1 (Qwen3-VL-4B) — ต้องยืม GPU ทำเมื่อว่าง
