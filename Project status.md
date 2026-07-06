# สถานะโปรเจค Emotion-Mediated PIAA (อัปเดตล่าสุด)

## หัวข้อ
ทาย personalized aesthetic score ผ่าน 9 aesthetic emotions เป็นตัวกลาง
ข้อมูล: XPASS-Vis (6,526 รูป × 129 users × 3 domains: art/fashion/landscape)

## ผลที่ได้แล้ว (CCC เฉลี่ย 3 domains, เทียบ ICI baseline = 0.423)

| Exp | สิ่งที่ทำ | ผล |
|---|---|---|
| exp0 | GT emotions (9 ตัว) → ridge → overall score | full9=0.833, core7(ตัด like/beautiful)=0.720 |
| exp05 | decompose: personal vs shared(LOO population) emotion | P-oracle=0.720, S-oracle=0.328, S-global=0.278 |
| exp075 | pilot 1 fold: CLIP features → 4 conditions | Direct=0.285, Pop-emo=0.314, Pers-emo=0.328, Delta=0.373 |
| exp1 | full 5-fold, 6 conditions, support sweep 10/25/50/100 | **เสร็จ** (fair split: CLIP-Hybrid=0.339, Qwen2-Hybrid=0.335, ICI=0.409, MIR=0.411, P-oracle=0.724) |

## สถานะล่าสุด (session 2026-07-02)
- **exp1 บน fair split**: exp1_main อ่าน per-user train_PIAA/test_PIAA ของพี่ (ภาพชุดเดียวกับ ICI/MIR) → apples-to-apples. ผลใน `output/final_comparison.csv`
- **Wilcoxon Hybrid vs Direct**: emotion-mediation ชนะ *** (p<.001) ทุก domain ที่ support≥25; median Δ +0.04 CCC; Qwen2 ได้ประโยชน์มากกว่า CLIP → robust ข้าม backbone. ผลใน `output/wilcoxon_*.csv`
- **Qwen2 (vision-encoder) ≈ CLIP** ไม่ดีกว่า → เพราะยังไม่ตรงเปเปอร์ Ryu&Yanaka
- **VLM extraction ตามเปเปอร์**: `src/data/extract_vlm_features.py` (Qwen3-VL, LT15, avg-pool, prompt "Assess the aesthetics of this image.", เก็บทุก layer) + push GitHub + คู่มือ `RUN_VLM_EXTRACTION.md`

## VLM vs CLIP (session 2026-07-03) — vlm_features.npz จาก Qwen3-VL 8B (เพื่อนรัน RTX 5090)
- **แก้สำคัญ**: exp1_main ตอนนี้ dedup rating ซ้ำ test-retest (~5%, ทุก user) → 100/50 unique เป๊ะ; `new_ridge` = **StandardScaler+RidgeCV** (VLM 4096-dim ถ้าไม่ scale CCC พังเหลือ 0.006)
- Layer sweep (`vlm_layer_sweep.py`): **LT (text tokens) > LV (image tokens)** ทุก layer; LT flat ~0.376 CCC layer 15-35; LT15 (เปเปอร์) = 0.376 ≈ best → ตรงเปเปอร์
- **ตารางรวม `output/master_comparison.csv` (n=100, CCC / SROCC):**

| backbone | Direct | Hybrid (emotion-med) |
|---|---|---|
| CLIP | 0.293 / 0.399 | 0.366 / 0.425 |
| Qwen2-vision | 0.321 / 0.386 | 0.357 / 0.393 |
| **VLM-LT15 (Qwen3-8B)** | **0.376** / 0.413 | **0.382** / 0.404 |
| ICI (personalized) | – | 0.414 / 0.457 |
| MIR (personalized) | – | 0.420 / 0.459 |
| P-oracle (ceiling) | | 0.725 / 0.759 |

- **Key finding (publishable)**: VLM Direct (0.376) ≈ CLIP Hybrid (0.366) — VLM ฝัง aesthetic-emotion signal ไว้ในตัวแล้ว. emotion-mediation ช่วย CLIP มหาศาล (Wilcoxon r=0.82, +0.073 CCC) แต่ช่วย VLM แทบไม่ได้ (r=0.19, +0.006) → **สองวิธี redundant กัน** (คนละเส้นทางสู่สัญญาณเดียวกัน). ตัดสิน task4 = **POSITIVE** (VLM ดีกว่า CLIP >0.02) แต่ gap หด เมื่อ CLIP มี emotion-mediation
- ICI/MIR (personalized เต็ม) ยังนำ (~0.41-0.42) แต่ VLM-Hybrid (0.382) ใกล้ + เรียบง่ายกว่ามาก
## Fine-tune CLIP (session 2026-07-04) — leakage-free per-fold
- **leak ablation**: global screen เฟ้อ ~0.09 CCC (target เฉลี่ยรวม test users) → ทำ per-fold ใหม่ (target = general users เท่านั้น, เทรน GIAA images ตาม protocol พี่)
- **ผล rigorous (n=100 CCC): CLIP-ft overall Direct 0.368 / Hybrid 0.387** (vs screen 0.462/0.477)
- **redundancy pattern สะอาดมาก** — emotion-mediation gain (Hybrid−Direct): frozen 0.073 → CLIP-ft 0.019 → VLM 0.006 (monotonic ↓ เมื่อ backbone aesthetic-aware ขึ้น)
- backbone converge: CLIP-ft 0.387 ≈ VLM 0.382 (คนละวิธีอัด aesthetic signal เข้า backbone) ทั้งคู่ยังต่ำกว่า ICI/MIR 0.41-0.42
- **ครบแล้ว (final rigorous, n=100 CCC Hybrid):** CLIP-ft **emotion 0.400** > CLIP-ft overall 0.387 > VLM 0.382 > frozen 0.366
  - CLIP-ft emotion = backbone ดีสุดของเรา (SROCC 0.450 สูงกว่าทุกตัว รวม ICI 0.457 เกือบเท่า) — เพราะ backbone ที่เข้ารหัส emotion ช่วย emotion-mediation pathway
<<<<<<< HEAD
  - ใกล้ ICI/MIR (0.414/0.420) แล้ว gap แค่ ~0.015-0.02 ด้วย feature+Ridge ง่ายๆ
=======
  - ใกล้ ICI/MIR (0.409/0.411 — เฉลี่ย 5 folds ที่ถูกต้อง; เลข 0.414/0.420 ที่เคยพูดมาจากสคริปต์บั๊กที่เก็บแค่ fold ล่าสุด) gap แค่ ~0.01 ด้วย feature+Ridge ง่ายๆ
>>>>>>> 0e25ae319099b306722a6b9e330aa2e4962281be
  - mediation gain: frozen 0.073 → ft-emo 0.014 / ft-ovr 0.019 → VLM 0.006 (redundancy สม่ำเสมอ)
  - ไฟล์: `output/master_comparison.csv`, `output/exp1_ftpf_{ovr,emo}_*`

## Noise-ceiling analysis (2026-07-04) — ใช้ rating ซ้ำ 4,509 คู่ (test-retest)
- **overall score test-retest CCC = 0.693** (SROCC 0.684; ให้คะแนนเดิมเป๊ะแค่ 44%, ±1 = 84%)
- **P-oracle (0.725) > test-retest (0.693)** → oracle เฟ้อจาก shared same-session variance (อารมณ์+คะแนนถูกถามพร้อมกัน แชร์ mood/noise ชั่วขณะ) — เพดานที่แฟร์จริงต่ำกว่า 0.725
- emotions test-retest CCC เฉลี่ย 0.62 (0.58-0.67) — ตัวอารมณ์เองก็ noisy
- **คอขวดจริง: emotion prediction r = 0.27** (Delta, n=100) ขณะที่ GT emotions→score ได้ 0.72
- mediation gain โตตาม support: n=10 +0.007 → n=100 +0.071 (ต้องมีข้อมูลพอถึงเรียน residual ได้)

## Exp2: Trait-conditioned mediation (2026-07-05) — NEGATIVE finding ที่แข็งแรง
- ไอเดีย: เรียนจาก general users 104 คนว่า traits (115d เดียวกับ MIR/ICI) ปรับอารมณ์จากประชากรยังไง → zero-shot personalization
- **รอบแรก (RidgeCV LOO ระดับแถว) = บั๊ก**: alpha เล็กเกิน → memorize user → Trait-zero 0.124 แย่กว่า Pop-zero 0.314 (บทเรียน: CV ต้อง group ตาม user)
- **รอบสอง (GroupKFold ตาม user + PCA-20)**: CV เลือก alpha 1e6-1e7 (shrink สุด) ทุก fold-domain = **ข้อมูล traits ไม่มี signal ข้าม user เลย** → Trait-Delta ≡ Delta, Trait-Hybrid ≡ Hybrid เป๊ะ; Trait-zero 0.231 < Pop-zero 0.314 (สูตรส่วนตัวจาก traits แพ้สูตรประชากร)
- **สรุป: individual emotion perception ทำนายจาก demographic/interest/VAIAK traits ไม่ได้ — ต้องวัดจาก rating ของคนนั้นเอง** สอดคล้อง RQ3 (correlation อ่อน) และ ICI/MIR ที่ใช้ traits ก็นำเราแค่ ~0.015
- **Practical finding**: Pop-zero (0.314) ชนะ Hybrid n=10 (0.201) และ ≈ n=25 (0.311) → cold-start ต่ำกว่า ~25-50 ภาพ ใช้สูตรประชากรดีกว่า personalize
- ไฟล์: `output/exp2_trait_{summary,per_user}.csv`, `src/experiments/exp2_trait_mediation.py`, `src/data/build_traits.py`, `traits.npz`

## Key finding
gap ใหญ่ P-oracle(0.72) vs S-oracle(0.33) = personalization มาจาก
"การรับรู้อารมณ์เฉพาะตัว" มากกว่า "การให้น้ำหนักอารมณ์ต่างกัน"

## ไฟล์โค้ด (อยู่ใน data/ และ experiments/)
xpass_loader.py, exp0_sanity_check.py, exp05_decompose.py,
extract_clip_features.py, exp075_personal_pipeline.py, exp1_main.py

## งานด่วน (ก่อนพรีเซนต์ 16 มิ.ย.)
1. รัน exp1 ให้จบ (5 folds × 6 conditions × 4 support sizes)
2. interpretability: GT weights (จาก exp0) vs TIPI Big-5 personality
3. ทำสไลด์ Canva ภาษาอังกฤษ

## venue เป้าหมาย
IEEE Access (มี deadline ยืดหยุ่น, internship 2 เดือน ทำต่อได้ถ้าไม่จบ)

## Feedback จาก Hayashi-san (พรีเซนต์ 16 มิ.ย. ผ่านแล้ว, ไฟเขียวให้ทำต่อ)
- core7 ควรเป็น **primary analysis** ไม่ใช่ secondary check — เพราะ "Liked it"/"Found it beautiful"
  เป็น supplementary canonical markers ที่เพิ่มเข้ามาใน XPASS-Vis เท่านั้น
  ไม่ได้อยู่ใน 7 higher-order factors ดั้งเดิมของ AESTHEMOS (Schindler et al. 2017)
  → full9 รายงานเป็น secondary/upper-bound reference เท่านั้น
- พี่ (Sia-san?) จะส่งโค้ด ICI baseline มาให้ทีหลัง → รอ implement บน split เดียวกับเรา
  เพื่อเทียบแบบ apples-to-apples (ตอนนี้ใช้ตัวเลข 0.423 จาก Table 5 ของ paper เฉยๆ)

## งานด่วนถัดไป
1. แก้ paper framing: core7 = primary, full9 = secondary (กระทบ RQ2, Exp1 ทุกตาราง)
2. รอโค้ด ICI จากพี่ → รันบน 5-fold split เดียวกับ exp1_main.py
3. Interpretability: GT weights (จาก exp0, ใช้ core7) vs TIPI Big-5 — ยังไม่ได้ทำ
4. Cross-domain consistency ของ personal formula (RQ4) — ยังไม่ได้ทำ