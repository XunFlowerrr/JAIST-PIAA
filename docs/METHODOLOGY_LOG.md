# บันทึกการทดลองแบบละเอียด — Emotion-Mediated PIAA + VLM/Fine-tune comparison

เอกสารนี้อธิบายทุกสเต็ปที่ทำ ตั้งแต่การออกแบบ ปัญหาที่เจอ วิธีแก้ การวิเคราะห์
คำถามที่เกิดขึ้น และการทดลองที่ออกแบบเพื่อตอบคำถาม — เขียนให้เข้าใจเหมือนทำเอง

---

## 0. บริบท & เป้าหมาย

**โจทย์:** Personalized Image Aesthetic Assessment (PIAA) — ทำนายว่า *user คนนี้* จะให้
คะแนนความสวยของภาพนี้เท่าไร (ต่างจาก GIAA ที่ทำนายค่าเฉลี่ยคนทั่วไป)

**สมมติฐานหลักของเรา (emotion-mediation):** ความชอบเชิงสุนทรีย์ส่วนบุคคลเกิดผ่าน
"อารมณ์ที่ภาพกระตุ้น" (9 aesthetic emotions) → ถ้าโมเดลอารมณ์ของแต่ละคนได้ ก็ทำนาย
คะแนนได้ดีขึ้น

**ข้อมูล:** XPASS-Vis — 6,526 ภาพ × 129 users × 3 domains (art/fashion/scenery),
87,836 ratings. แต่ละ rating มี overall (0-6) + 9 emotions (0-4)

**ตัวละคร 3 ฝ่ายที่ต้องเทียบ:**
1. **วิธีของเรา** = CLIP features → Ridge → (Direct: รูป→คะแนน) หรือ (Hybrid: รูป→อารมณ์→คะแนน)
2. **Baseline ของพี่ Hayashi** = ICI / MIR (personalized ด้วย user-traits + interaction, ไม่ใช่ emotion)
3. **VLM (Ryu & Yanaka 2026)** = ใช้ hidden state ของ vision-language model แทน CLIP

---

## 1. ทำ split ให้เทียบกับพี่ได้จริง (apples-to-apples)

### ปัญหา
โค้ดเดิม `split_target_user()` สุ่ม train/test ต่อ user ด้วย `seed=42` — จำนวนตรง (100/50)
แต่ **ภาพคนละชุด** กับที่ ICI/MIR ใช้ (ไฟล์ `train_PIAA.txt`/`test_PIAA.txt` ของพี่)
→ เทียบตัวเลขไม่ยุติธรรม

### การวิเคราะห์ก่อนแก้
ตรวจไฟล์ split ของพี่พบว่า format คือ `user_id<TAB>sample_file` และมี:
- `train_PIAA.txt` = 100 ภาพ/user, `test_PIAA.txt` = 50 ภาพ/user (เจาะจงภาพ)
- ปัญหา: split ใช้ **ชื่อไฟล์** (sample_file) แต่ feature เราคีย์ด้วย **stimulus_id**

ตรวจ mapping: `sample_id` (=stimulus_id) unique ทั้ง dataset (6526), และ
`sample_file ↔ sample_id` เป็น 1:1 สมบูรณ์ (join ได้ 100% ทุก genre) → map ได้สะอาด

### วิธีแก้ (โค้ด `xpass_loader.py`)
เพิ่มฟังก์ชัน `load_piaa_image_splits()`:
```python
# อ่าน train_PIAA.txt/test_PIAA.txt แต่ละ fold/genre
# แต่ละบรรทัด: uid<TAB>sample_file → map sample_file เป็น stimulus_id
per_user.setdefault(int(uid), {"train":[], "test":[]})[split_name].append(sid)
# domain เราใช้ art/fashion/landscape แต่โฟลเดอร์ split ใช้ scenery → map landscape→scenery
```
คืน `dict[fold][domain][user] = {"train":[sids], "test":[sids]}`

ใน `exp1_main.py` แก้ `eval_user` ให้รับ `train_ids/test_ids` เจาะจง แทนการสุ่ม:
```python
tr_ids = [s for s in train_ids if s in agg.index][:n_train]  # ภาพชุดเดียวกับ ICI/MIR
te_ids = [s for s in test_ids  if s in agg.index]
```

### ผลลัพธ์การตรวจสอบ
ยืนยัน fold1/art/user10: test = 50 ภาพ unique ตรงกับไฟล์พี่เป๊ะ, train/test disjoint,
มี feature ครบทุกภาพ, ไม่มี user หายข้าม fold

---

## 2. พิสูจน์ว่า emotion-mediation ได้ผลจริง (Wilcoxon paired test)

### คำถาม
Hybrid (ผ่านอารมณ์) ดีกว่า Direct (รูป→คะแนนตรงๆ) จริงไหม และที่ support size ไหน?

### ทำไมต้อง paired test
Hybrid กับ Direct วัดบน **user เดียวกัน + ภาพ test ชุดเดียวกัน** → จับคู่ได้ →
Wilcoxon signed-rank (ไม่ต้อง assume normal, ทน outlier)

### โค้ด `wilcoxon_hybrid_vs_direct.py`
```python
# pivot ให้ 1 แถว = 1 (fold,domain,user,n_train), คอลัมน์ = setting
piv = df.pivot_table(index=key, columns="setting", values="ccc")
delta = piv["Hybrid"] - piv["Direct"]       # ต่อคู่
wilcoxon(delta)                              # p-value
effect_r = Z / sqrt(N)                       # effect size
```

### ผล (CLIP, ทุก domain)
| support | median Δ | % ที่ Hybrid ชนะ | effect r | นัยสำคัญ |
|---|---|---|---|---|
| n=10 | +0.007 | 68% | 0.36 | *** |
| n=25 | +0.057 | 84% | 0.70 | *** |
| n=100 | +0.071 | 92% | 0.82 | *** |

**สรุป:** emotion-mediation ช่วยชัดที่ support≥25, effect ใหญ่มาก (r>0.8 ที่ n=100)

---

## 3. เทียบ VLM (Ryu & Yanaka) — การออกแบบให้รันครั้งเดียวคุ้มที่สุด

### อ่านเปเปอร์ (arXiv:2604.11374) — config จริง
- Model: **Qwen3-VL** (2B/4B/8B) — ไม่ใช่ Qwen2
- Layer: **LT₁₅** = language decoder layer 15, **text tokens**
- Pooling: **average pooling** over tokens
- Prompt: **"Assess the aesthetics of this image."**
- Downstream: **StandardScaler + RidgeCV** (สำคัญมาก — ดูปัญหาข้างล่าง)
- Metric: Spearman ρ (= SROCC)

### การออกแบบ extraction ให้รันครั้งเดียว
เพราะต้องฝากเพื่อนรันบน RTX 5090 (แพง/นัดยาก) → ออกแบบให้ **forward รอบเดียว เก็บทุก layer**
ทั้ง LT (text tokens) และ LV (image tokens) เพื่อ sweep เลือก layer ในเครื่องเราเองภายหลัง

### โค้ด `extract_vlm_features.py` (หัวใจ = แยก image vs text token)
```python
out = model(**inp, output_hidden_states=True)   # ได้ hidden ทุก layer
ids = inp["input_ids"][0]
img_mask = ids == img_token_id                   # ตำแหน่ง token ของรูป
for L in layers:
    h = hs[L][0]                                  # [seq, hidden]
    LT.append(h[~img_mask].mean(0))               # avg text tokens
    LV.append(h[img_mask].mean(0))                # avg image tokens
# บันทึก LT/LV [N, n_layers, H] — sweep layer ทีหลังด้วย select_vlm_layer.py
```
ผลจากเพื่อน: `vlm_features.npz` = Qwen3-VL-8B, LT/LV shape (6526, **37 layers**, **4096**)

### ปัญหาที่เจอระหว่างเขียน extraction
1. **`model.visual` ไม่มี** ใน transformers 5.x → ย้ายเป็น `model.model.visual`
2. **output เป็น `BaseModelOutputWithPooling`** ไม่ใช่ tensor → ต้องใช้ `.pooler_output`
3. **นับ token ต่อรูปผิด** (ใช้ prod แทน sum ของ T×H×W) → แก้เป็น per-image sum

### ⚠️ ปัญหาใหญ่สุด: StandardScaler
sweep ครั้งแรกได้ **CCC ≈ 0.006** แต่ SROCC ≈ 0.38 (ranking okay แต่ scale พัง)
→ วินิจฉัย: feature 4096-dim + L2-norm → RidgeCV เลือก alpha ใหญ่ → prediction หด →
variance ต่ำ → CCC (ซึ่งลงโทษ mean/variance mismatch) พังทั้งที่ ranking ยังดี
→ **แก้ตามเปเปอร์: ใช้ StandardScaler** → CCC เด้งกลับเป็น 0.376 ทันที

### ผล VLM layer sweep (Direct + StandardScaler)
- **LT (text) ชนะ LV (image) ทุก layer** → ตรงเปเปอร์
- LT flat ~0.376 CCC ตั้งแต่ layer 15-35, LT15 (เปเปอร์) ≈ best

### Finding สำคัญ (เทียบใต้ downstream เดียวกัน StandardScaler+Ridge)
| backbone | Direct CCC | Hybrid CCC |
|---|---|---|
| CLIP | 0.293 | 0.366 |
| **Qwen3-VL-8B LT15** | **0.376** | 0.382 |

**VLM Direct (0.376) ≈ CLIP Hybrid (0.366)** → VLM ฝัง aesthetic-emotion signal มาในตัวแล้ว
Wilcoxon: emotion-mediation ช่วย CLIP มหาศาล (r=0.82) แต่ช่วย VLM แทบไม่ได้ (r=0.19)
→ **สองวิธี redundant กัน** (คนละเส้นทางสู่สัญญาณเดียวกัน)

---

## 4. ปัญหา data quality: rating ซ้ำ (test-retest)

### การค้นพบ (โดยบังเอิญจาก error)
ตอนรัน VLM sweep เจอ `ValueError: inconsistent samples [100, 106]` → train มี 100 id
แต่ y ได้ 106 → user บางคนมี rating ซ้ำ stimulus เดียวกัน

### วิเคราะห์ขนาดปัญหา
- **4,509 คู่ (user,stimulus) ถูก rate 2 ครั้ง — เกิดกับทุก 129 users (~5% ของ ratings)**
- นี่คือ test-retest ของ XPASS (ตั้งใจให้มี reliability check)

### ผลกระทบ & แก้
`exp1_main.py` เดิมใช้ `set_index` → พอ index ซ้ำ `.loc[100 ids]` คืน >100 แถวเงียบๆ
→ เทรนเกิน 100 รูป (ผล exp1 ที่รายงานคลาดนิดหน่อย)
**แก้:** dedup ด้วย groupby mean ก่อนเลือก train/test → ได้ 100/50 unique เป๊ะ
```python
agg = df_u.groupby(df_u["stimulus_id"].astype(str))[["overall"]+CORE7].mean()
```

---

## 5. Fine-tune CLIP + การทดลอง data leakage (ablation)

### สมมติฐาน
ถ้า VLM เก่งเพราะ "ฝัง emotion มาในตัว" → ถ้าเรา fine-tune CLIP ให้ทำนาย aesthetic
(population) น่าจะได้ feature ที่ emotion-aware แบบเดียวกัน → ปิด gap ได้

### เวอร์ชัน screen (global) — และปัญหา leakage
เทรน CLIP ทำนาย target = **เฉลี่ยทุก user บนทุกภาพ** → ได้ผลแรงมาก (Hybrid 0.477)
**แต่มี leakage:** feature ถูกเทรนให้ทำนาย "ค่าเฉลี่ยของภาพ test" มาแล้ว (รวม rating ของ
target user เองด้วย) → ตอน PIAA เอาภาพเดิมมาทดสอบ = รู้คำตอบบางส่วน

### 🔬 การวิเคราะห์ leakage อย่างละเอียด (ablation เชิงเหตุผล)
ตรวจ overlap: **GIAA train images ซ้อน PIAA test images 941/1039** →
*แต่นี่คือ protocol ปกติ* — พี่ (ICI/MIR) ก็ GIAA-pretrain บนภาพพวกนี้ด้วย การเห็นภาพ
พร้อม label ของ **general users** = transfer learning ปกติ ไม่ใช่ leak

**leak จริง = การเอา rating ของ target user มาเฉลี่ยเป็น target** (self-leak ~1/129 ต่อ user)
→ เล็ก แต่ต้องตัดออกให้สะอาดเพื่อเทียบพี่ได้อย่างไม่มีข้อกังขา

### เวอร์ชัน rigorous (per-fold, กำลังรัน)
`finetune_clip_perfold.py`:
- target ต่อภาพ = **เฉลี่ยเฉพาะ general users ของ fold นั้น** (ตัด target/test users ออก)
- เทรนบน **GIAA train images** เท่านั้น (ตาม protocol พี่)
- extract feature ครบ 6526 ภาพ (inference — ไม่ leak) → PIAA ต่อ fold

### โค้ดหลัก (fine-tune)
```python
class CLIPRegressor:  # CLIP vision encoder + linear head → target (9 emotion หรือ 1 overall)
    feat = vision(px).pooler_output   # 768-dim
    return head(feat)                 # ทำนาย target
# train ด้วย MSE, AdamW lr=1e-5, fp16; เก็บ best บน val; แล้ว extract pooler_output ทุกภาพ
```
`exp1_perfold.py` = เหมือน exp1 แต่โหลด feature คนละไฟล์ต่อ fold (เพราะ backbone
fine-tune แยกต่อ fold) แล้ว eval เฉพาะ target users ของ fold นั้น

### ผล screen (มี leak — เป็นตัวชี้ทิศ; เลข rigorous กำลังรัน)
| backbone | Direct | Hybrid |
|---|---|---|
| CLIP frozen | 0.293 | 0.366 |
| CLIP-ft emotion | 0.444 | 0.454 |
| CLIP-ft overall | 0.462 | 0.477 |

**Pattern สม่ำเสมอ 3 มุม:** ยิ่ง backbone เก่ง (frozen→VLM→fine-tuned) emotion-mediation
ยิ่งช่วยน้อยลง (Δ Hybrid−Direct: +0.073 → +0.006 → +0.015) → ตอกย้ำ redundancy finding

---

## 6. ปัญหา engineering ที่เจอตลอดทาง (และวิธีแก้)

| ปัญหา | อาการ | วิธีแก้ |
|---|---|---|
| Detached job ตายตอน session teardown | monitor/bash bg ตาย | ใช้ `Start-Process` (OS-level detach) |
| print ไทย crash ตอน redirect | `UnicodeEncodeError cp1252` | ตั้ง `PYTHONUTF8=1` |
| output เขียนผิดที่ | CWD ไม่ใช่ project root → ผลตกใน src/output | เขียนด้วย `Path(__file__).parents[2]/"output"` |
| PowerShell orchestration ข้าม step | FT ไม่รันเลย จบใน 3 วิ | เปลี่ยนไปใช้ **Python subprocess driver** |
| log มี null bytes | อ่านไม่ได้ตอน teardown | driver เขียน status file เอง (Add-Content สะอาด) |

---

## สรุปตารางรวม (n=100)

```
                    Direct CCC   Hybrid CCC   (SROCC Hybrid)
CLIP frozen           0.293        0.366        0.425
CLIP-ft (screen)      0.462        0.477        0.514   ← มี leak, รอเลข rigorous
Qwen3-VL-8B LT15      0.376        0.382        0.404
ICI (พี่, personalized)  –          0.414        0.457
MIR (พี่, personalized)  –          0.420        0.459
P-oracle (เพดานอารมณ์)              0.725        0.759
```

## Story ที่ร้อยได้ (สำหรับ paper)
1. **Emotion = แกน personalization** (P-oracle 0.72 vs S-oracle 0.33; Wilcoxon r=0.82)
2. **VLM ฝัง emotion signal มาแล้ว** → Direct ≈ CLIP Hybrid, mediation ซ้ำซ้อน
3. **Fine-tune backbone ก็ให้ผลเดียวกัน** → ยิ่ง backbone เก่ง mediation ยิ่งช่วยน้อย
→ พิสูจน์ thesis จาก 3 ทิศทางที่สอดคล้องกัน

---

## Emotion-Help Case Analysis (2026-07-07) — "เมื่อไหร่ emotion ช่วย" (สำหรับ ACII)
เปลี่ยนจาก "รายงานค่าเฉลี่ย +0.073" เป็นเข้าใจกลไก. หน่วย = (fold,domain,user) ที่ n=100,
delta = Hybrid_CCC − Direct_CCC. ข้อมูล: exp1_per_user.csv (CLIP frozen).

**2.1** 387 units, **91.7% positive** (emotion ช่วย), delta mean +0.073 (−0.072 ถึง +0.259)

**2.2 correlation delta vs feature (Spearman):**
- **emo_r → delta = +0.30 (p=1e-9)** ← ตัวทำนายแข็งสุด: emotion ช่วยเมื่อทายอารมณ์แม่น (สมมติฐานหลัก ยืนยัน)
- direct_ccc → delta = +0.17 (p=8e-4) — **ขัดสมมติฐาน** (คาดว่าลบ) → FLAG แล้วตรวจ partial:
  - partial(delta,direct_ccc | emo_r) = **−0.04** (หายเกลี้ยง) ; partial(delta,emo_r | direct_ccc) = **+0.26** (ยังแข็ง)
  - emo_r↔direct_ccc = +0.66 → direct_ccc เป็น **confound** ผ่าน emo_r; **emo_r คือกลไกจริงตัวเดียว**
- rating_var (+0.05), n_unique (+0.00) — ไม่ทำนาย

**2.3 by domain:** landscape +0.084 > art +0.073 > fashion +0.063 ; fashion emo_r ต่ำสุด (0.18)
→ สอดคล้อง: domain ที่ทายอารมณ์ยาก (fashion) emotion ช่วยน้อยสุด. เชื่อม RQ4 (amused เสถียร 0.57 / nostalgic ผันผวน 0.14)

**2.4 case studies** (emotion_help_case_studies.csv): ภาพที่ emotion ช่วยสุด = fashion ที่ทายอารมณ์เด่นได้;
ภาพที่ emotion แย่สุด = mean_emo_err สูง (ทายอารมณ์พลาด) → ตอกย้ำกลไก emo_r

**Mechanism สรุป (1 ประโยค):** emotion-mediation ช่วยตามสัดส่วน "ความแม่นการทายอารมณ์" (emo_r) เท่านั้น —
ไม่เกี่ยวกับความกระจายคะแนนหรือจำนวน rating. Output: emotion_help_{analysis,correlations,by_domain,perimage,case_studies}.csv + hist/scatter PNG

---

## Housekeeping: จัดระเบียบไฟล์ .npz / .ps1 (2026-07-17)

**ปัญหาที่เจอ:** `clip_features.npz` (CLIP frozen — baseline หลักของทั้งโปรเจกต์) และ
`qwen2vl_features.npz` **หายไปจากเครื่อง** ทั้งคู่อยู่ใน `.gitignore` (`*.npz`) → กู้จาก git ไม่ได้
ผลกระทบ: `exp3_emotion_help.py:135` โหลด `clip_features.npz` แบบบังคับ ไม่มี fallback
→ งาน Emotion-Help (priority 1 ของ SPEC) **rerun ไม่ได้** จนกว่าจะ extract ใหม่
ตัวเลขที่รันไว้แล้วใน `output/emotion_help_*.csv` (2026-07-09) ยังใช้ได้ ไม่กระทบ

**แก้:** extract `clip_features.npz` ใหม่จาก `Dataset/sample` (รูปครบ 13,058 ไฟล์)
สคริปต์ deterministic (CLIP frozen + `.eval()`, ไม่มี random) → ต้องได้ค่าเดิมเป๊ะ
ตรวจสอบโดยเทียบ CCC กับ `master_comparison_full.csv` (Direct avg 0.2927 / Hybrid avg 0.3658)

**ยังค้าง:** `qwen2vl_features.npz` ยังไม่ extract ใหม่ (ต้องใช้ GPU) — ตัวเลข Qwen2-vision
ในตารางหลักยังอยู่ครบใน `output/exp1_qwen2_*.csv` แต่ reproduce ไม่ได้จนกว่าจะ extract

**ลบทิ้ง (ตายจริง ยืนยันแล้ว):**
- `_run_exp1_fairsplit.ps1` — `_run_final_compare.ps1` ครอบหมดแล้ว; step ที่เหลือ (`aggregate_final.py`
  → `final_comparison.csv`) เป็น n_folds=1 ถูกแทนด้วย `master_comparison_full.csv` (n_folds=5)
- `_run_qwen2_pipeline.ps1` — ชี้ path `code\...` ที่ไม่มีแล้ว (โค้ดย้ายไป `src/`)
- `code/` — เหลือแต่ `__pycache__`, ไม่มี `.py` เลย

**เก็บไว้ (ตัดสินใจแล้ว):** `clip_ft_{emotion,overall}.npz` + `_run_finetune_clip.ps1` เป็นเวอร์ชัน
screen ที่มี leak (Bug 4) แต่เป็นหลักฐานของ paper finding #3 (leakage ablation −0.09) → เก็บ
แต่ mark ชัดใน `docs/FILE_INVENTORY.md` ว่าห้ามใช้ในตารางหลัก (ใช้ `clip_ftpf_*` แทน)

**เอกสารใหม่:** `docs/FILE_INVENTORY.md` — .npz/.ps1 ทุกไฟล์คืออะไร ใครใช้ สร้างใหม่ยังไง
รวมคำอธิบายว่าทำไม frozen = 512 มิติ แต่ fine-tuned = 768 มิติ (projection head vs vision hidden state
ของ ViT-B/16 ตัวเดียวกัน ไม่ใช่คนละ backbone)
