# Emotion-Mediated PIAA — เอกสารสรุปโปรเจกต์ฉบับเต็ม (Handoff)

> เอกสารนี้เขียนไว้เพื่อเปิดแชทใหม่แล้วเล่าต่อได้ทันที ครอบคลุมทุกอย่าง:
> เป้าหมายงาน, pipeline, ทุกการทดลอง, ทุก bug ที่แก้, ผลลัพธ์จริง (verified),
> ขั้นตอนต่อไป, เปเปอร์ที่ต้องอ่าน, และสไตล์การทำงาน/สื่อสารของเจ้าของงาน

---

## 0. คนที่เกี่ยวข้อง (สำคัญ — อย่าสับสน)

| คน | บทบาท |
|---|---|
| **Pinwa** | เจ้าของงาน นักศึกษาป.ตรีปี 4 มา research internship 2 เดือนที่ JAIST |
| **Hiyoshi-san** | อาจารย์ที่ปรึกษา/supervisor ที่ JAIST (คนแนะนำเปเปอร์ ให้ทิศทาง) |
| **Takato Hayashi (Hayashi-san)** | นักศึกษาปริญญาเอกที่ JAIST **เจ้าของ dataset XPASS-Vis และเจ้าของ baseline ICI/MIR** ที่เราเอามาเทียบ |

**หมายเหตุ:** ในตาราง baseline ICI/MIR ให้เครดิต **Hayashi-san** (เขาเป็นเจ้าของ)
ส่วน Hiyoshi-san คือ supervisor ที่ให้คำแนะนำ ในสไลด์เก่าเคยเขียนสลับกันบ้าง ระวังจุดนี้

---

## 1. เป้าหมายและภาพรวมงาน

**หัวข้อ:** Emotion-Mediated Personalized Image Aesthetic Assessment (PIAA)

**ทำอะไร:** ทำนายว่า "คนคนหนึ่งโดยเฉพาะ" จะให้คะแนนความสวยของภาพเท่าไหร่
โดยไม่ทายตรงๆ แต่**ทายผ่านอารมณ์เป็นตัวกลางก่อน** เพื่อให้โมเดลอธิบายตัวเองได้ (XAI)

**เป้าหมายการตีพิมพ์:** เดิมตั้ง IEEE Access — แต่จากผลที่ได้อาจ aim สูงกว่านั้นได้ (ดูหัวข้อ 9)
Pinwa **ไม่รีบ** ตีพิมพ์ ทำต่อจากไทยหลัง internship จบได้

**Identity ของ paper (สำคัญ):** เป้าหมายไม่ใช่ "ชนะ ICI/MIR" แต่คือ
> "อธิบายว่า personalization ในการตัดสินความสวยมาจากไหน (การรับรู้อารมณ์ต่างกัน ไม่ใช่การให้น้ำหนักต่างกัน),
> พิสูจน์ว่ามันเป็น trait ที่คงที่ข้าม domain, และแสดงว่าความเข้าใจนี้แปลงเป็น pipeline
> ที่ interpretable + data-efficient ได้จริง โดยเฉพาะตอนข้อมูลน้อย"

---

## 2. Pipeline (โครงสร้างหลัก 2 ขั้น)

```
ภาพ → [Backbone: CLIP หรือ VLM] → embedding vector
     → ทำนาย emotion 7 มิติ (core7)
     → [Ridge Regression ต่อ user = สูตรส่วนตัว 7 น้ำหนัก]
     → คะแนนความสวย (aesthetic score)
```

**Stage 1** = ภาพ → อารมณ์ (นี่คือ **คอขวด**, ตอนนี้ทายได้แค่ emo_r = 0.272)
**Stage 2** = อารมณ์ → คะแนนความสวย ผ่าน Ridge ต่อ user (ทำงานได้ดีแล้ว: GT emotion → score = 0.72)

**2 โหมดที่เทียบกันเสมอ:**
- **Direct** = ภาพ → คะแนนตรงๆ (ไม่ผ่านอารมณ์)
- **Hybrid** = ภาพ → อารมณ์ → คะแนน (ผ่านอารมณ์)

**การ deploy จริง:** user ใหม่ให้คะแนน ~100 ภาพ → finetune จาก pretrain model
(ต้องมี GIAA model + pretrain model พร้อมก่อน ไม่เทรนใหม่จากศูนย์เพราะ dataset เล็กไป)
5-fold user-level split ใช้เพื่อ **evaluate** เท่านั้น ไม่ใช่ deploy — user แต่ละคนใน 129 คนเป็น test พอดี 1 ครั้ง

---

## 3. Dataset: XPASS-Vis

| รายการ | ค่า |
|---|---|
| จำนวนภาพ | 6,526 |
| จำนวน user (หลัง QC) | 129 (คัดจาก ~140 ด้วย test-retest consistency) |
| Domain | 3 อย่าง: art / fashion / landscape |
| Interactions | 87,836 |
| Aesthetic scale | 0–6 |
| Emotion | 9 มิติจาก AESTHEMOS (core7 = ตัด Like/Beautiful เหลือ 7) |
| ไฟล์ split ของ Hayashi-san | train_PIAA.txt / test_PIAA.txt (ระบุภาพเจาะจงต่อ user) |

**จุดพิเศษของ dataset:** คนกลุ่มเดียวกันให้คะแนน emotion ครบทุก interaction ข้าม 3 domain
→ นี่คือ **moat** ของงาน (dataset อื่นไม่มี) ทำให้ decomposition และ cross-domain analysis เป็นไปได้

---

## 4. คำถามวิจัยและ finding หลัก

### RQ หลัก 2 ข้อ
1. Emotion mediation ช่วยให้ทาย aesthetic แม่นขึ้นไหม? → **ช่วย** (Hybrid > Direct, พิสูจน์ด้วย Wilcoxon)
2. ความต่างระหว่างบุคคลมาจาก "รู้สึกต่างกัน" หรือ "ให้น้ำหนักต่างกัน"? → **รู้สึกต่างกัน (88%)**

### exp05 Decomposition (finding แข็งสุดอันหนึ่ง)
| oracle | CCC | แปลว่า |
|---|---|---|
| P-oracle (personal emotion) | 0.720 | ถ้ารู้อารมณ์ส่วนตัวจริง ทายได้แค่ไหน = เพดาน |
| S-oracle (population emotion) | 0.328 | ถ้ารู้แค่อารมณ์เฉลี่ยประชากร |
| S-global | 0.278 | |

**ช่องว่าง P−S = 0.39** → personalization ~88% มาจาก "รับรู้อารมณ์ต่างกัน" ไม่ใช่ "ให้น้ำหนักต่างกัน (12%)"

### RQ3: personality × สูตรอารมณ์
3 คู่ p<0.05 (impressed×Conscientiousness, motivated×Openness, sad×Agreeableness)
แต่ **ไม่มีคู่ไหนรอด Bonferroni** (0.05/35=0.00143) → **null result อย่างซื่อสัตย์**
สรุป: สูตรอารมณ์ส่วนตัว ทำนายจากบุคลิกภาพ Big-5 ไม่ได้แบบมีนัยสำคัญ

### RQ4: สูตรอารมณ์คงที่ข้าม domain ไหม (finding แข็งสุด)
same-user weight correlation: art-fashion 0.776, art-landscape 0.786, fashion-landscape 0.805
เทียบ random-pair baseline: 0.655 / 0.654 / 0.682 → **p<0.0001 ทุกคู่**
(baseline สูง 0.66 เพราะมี shared human taste พื้นฐาน ไม่ใช่ 0)
**ข้อยกเว้น:** nostalgia weight ใน art สูงกว่า domain อื่นชัด (Art +0.116 > Landscape +0.052 > Fashion −0.005, Mann-Whitney U p<0.0001)
— ระวัง: นี่คือ **น้ำหนักในสูตร (formula weight)** ไม่ใช่คะแนนอารมณ์ดิบ ต้อง frame ให้ชัด
Permutation convergence: พิสูจน์แล้วว่า n=2000 รอบพอ (diff 2000 vs 5000 = 0.001)

### Noise ceiling (finding ใหม่ น่าตีพิมพ์)
human self-agreement (จาก test-retest 4,509 คู่) CCC = **0.693**
ต่ำกว่า P-oracle 0.725 → P-oracle **เฟ้อ** เพราะอารมณ์กับคะแนนถูกถามพร้อมกัน แชร์ noise ชั่วขณะ
→ เพดานจริงที่ระบบแตะได้ ≤ 0.69 ไม่ใช่ 0.72

### exp2: trait-conditioned emotion (negative result ที่เข้มงวด)
เทรนบน general users 104 คน: emotion_u = pop_emotion + g(traits, image)
รอบ 1 มี bug (CV ไม่ group by user → memorize user identity, ได้ 0.124)
รอบ 2 แก้ด้วย GroupKFold + PCA-20 → **CV เลือก alpha สูงสุด (max shrink) ทั้ง 15 fold-domains**
= traits ไม่มีข้อมูลถ่ายโอนข้ามคนได้เลย → Trait-Hybrid ≡ Hybrid เป๊ะ
**สรุป:** การรับรู้อารมณ์ส่วนตัว ทำนายจาก demographic/interest/personality ไม่ได้ ต้องวัดจาก rating ของคนนั้นเอง
**Cold-start finding:** สูตรประชากร (n=0, CCC 0.314) ชนะ personalization ที่ n=10 (0.201), เสมอที่ n=25
→ ระบบจริงควรใช้สูตรประชากรจนกว่าจะเก็บได้ ~25-50 ภาพ

---

## 5. ผลการทดลองหลัก (ตัวเลข verified, leak-free, n_train=100)

### ตารางหลัก — เทียบทุก backbone (CCC เฉลี่ยข้าม domain)
| Backbone | Direct CCC | Hybrid CCC | emotion ช่วย |
|---|---|---|---|
| CLIP frozen | 0.293 | 0.366 | +0.073 |
| **CLIP-ft emotion ★** | 0.386 | 0.400 | +0.014 |
| CLIP-ft overall | 0.368 | 0.387 | +0.019 |
| Qwen2-vision | 0.321 | 0.357 | +0.036 |
| Qwen3-VL-8B | 0.376 | 0.382 | +0.006 |
| ICI (Hayashi-san) | – | 0.409 | (ใช้ traits ไม่ใช่ emotion) |
| MIR (Hayashi-san) | – | 0.411 | (ใช้ traits ไม่ใช่ emotion) |
| P-oracle (เพดาน) | – | 0.725 | |

★ = backbone ที่ดีที่สุดของเรา
**HEADLINE (redundancy pattern):** ยิ่ง backbone เก่งขึ้น emotion-mediation ยิ่งช่วยน้อยลงอย่างเป็นระบบ
(frozen 0.073 → ft-emo 0.014 → ft-ovr 0.019 → VLM 0.006) พิสูจน์จาก 4 backbone อิสระ
**finding 2:** CLIP-ft emotion (0.400) > Qwen3 (0.382) = โมเดลเล็กที่ fine-tune ชนะโมเดลยักษ์ที่ frozen

### ตาราง fair-split แบ่ง domain (frozen CLIP)
| Model | art | fashion | landscape | avg |
|---|---|---|---|---|
| P-oracle | 0.725 | 0.715 | 0.734 | 0.725 |
| ICI (Hayashi-san) | 0.480 | 0.315 | 0.430 | 0.409 |
| MIR (Hayashi-san) | 0.484 | 0.313 | 0.435 | 0.411 |
| CLIP Hybrid | 0.456 | 0.264 | 0.377 | 0.366 |
| CLIP Direct | 0.384 | 0.202 | 0.292 | 0.293 |

### StandardScaler ablation (หลักฐานว่าทำไมต้องใช้)
| Backbone | Preprocessing | CCC | SROCC |
|---|---|---|---|
| Qwen3-VL-8B (4096d) | L2-norm | **0.006** | 0.385 |
| Qwen3-VL-8B (4096d) | StandardScaler | **0.376** | 0.413 |
| CLIP (512d) | L2-norm | 0.301 | 0.413 |
| CLIP (512d) | StandardScaler | 0.293 | 0.399 |

จุดสำคัญ: CLIP (512 มิติ) แทบไม่เปลี่ยน, มีแต่ VLM (4096 มิติ) ที่พัง → เป็นปัญหาเรื่องมิติสูง

### Wilcoxon (Hybrid vs Direct, all domains) — ชุด final
**CLIP:**
| n | median Δ | Hybrid win % | effect r |
|---|---|---|---|
| 10 | +0.007 | 68.0% | 0.36 |
| 25 | +0.057 | 84.0% | 0.70 |
| 50 | +0.067 | 89.9% | 0.79 |
| 100 | +0.071 | 91.7% | 0.82 |

**Qwen2-vision:**
| n | median Δ | Hybrid win % | effect r |
|---|---|---|---|
| 10 | +0.001 | 68.0% | 0.38 |
| 25 | +0.053 | 78.3% | 0.62 |
| 50 | +0.058 | 79.3% | 0.64 |
| 100 | +0.049 | 80.1% | 0.62 |

**Qwen3-VL (VLM):** ที่ n=100 median แค่ +0.007, win 59.4%, r 0.19 → emotion แทบไม่ช่วย = หลักฐาน redundancy

ทุกแถว significant (p<0.05). Pattern: emotion แทบไม่ช่วยที่ n=10 แต่ช่วยชัดตั้งแต่ n≥25
CLIP ได้ประโยชน์จาก emotion มากกว่า Qwen2/Qwen3 เพราะ Direct ของ CLIP อ่อนกว่า มีที่ให้เสริม
⚠️ **หมายเหตุ:** เคยมีตัวเลข Wilcoxon ชุดเก่า (ก่อนแก้ dedup/scaler, CLIP n=100 = +0.038/71.3%) — **อย่าใช้** ใช้ชุด final ข้างบน

---

## 6. Bug ทั้งหมดที่เจอและแก้ (เรียงตามลำดับ)

### Bug 1: Fair split ไม่ตรงกับ Hayashi-san
- ปัญหา: โค้ดเดิมสุ่ม train/test (seed=42) → จำนวนตรง (100/50) แต่ภาพคนละชุดกับ ICI/MIR
- แก้: เขียน `load_piaa_image_splits()` อ่าน train_PIAA.txt/test_PIAA.txt ตรงๆ (validate sample_file↔stimulus_id 1:1, join 100%)
- Bug ซ้อน: output เขียนไปที่ relative path ผิดโฟลเดอร์ (CWD) → แก้เป็น project-root fix path
- สัญญาณจับได้: ตัวเลข "เหมือนเดิมเป๊ะ" หลังแก้ = สัญญาณว่าแก้ไม่ถูก apply

### Bug 2: Duplicate rating (dedup)
- ปัญหา: user ให้คะแนนภาพเดิมซ้ำ (test-retest) 4,509 คู่ ทุก 129 คน (~5%) → .loc คืน 101 แถวแทน 100 เงียบๆ
- นี่คือ test-retest reliability ที่ dataset ตั้งใจออกแบบ (ใช้คัด ~140→129 คน)
- แก้: `groupby(['user_id','stimulus_id']).mean()` ก่อนทำอย่างอื่น (ไม่ทิ้งข้อมูล เฉลี่ยแทน)
- ไม่แน่ใจว่า Hayashi-san dedup เหมือนกันไหม → log เป็น limitation, ผลต่าง <0.005

### Bug 3: StandardScaler (VLM CCC collapse)
- ปัญหา: VLM 4096 มิติ + L2-norm → CCC พังเหลือ 0.006 แต่ SROCC ยัง 0.38
- สาเหตุ: มิติสูง + L2-norm ทำให้แต่ละค่าเล็กจิ๋ว → Ridge shrink หนัก → variance collapse (ranking รอด, scale พัง)
- แก้: StandardScaler (per-feature mean 0 std 1) ตามที่ Ryu & Yanaka ระบุ → CCC กลับมา 0.376
- CLIP (512d) แทบไม่กระทบ (0.301→0.293) — นี่คือเหตุผลว่าทำไม "critical สำหรับ VLM, trivial สำหรับ CLIP"

### Bug 4: Data leakage ตอน fine-tune CLIP
- ปัญหา: เวอร์ชัน screen ใช้ population avg ทุก 129 คน (รวม test users) เป็น target → เฟ้อ ~+0.09 CCC
- screen Hybrid 0.477 vs rigorous 0.387
- แก้: per-fold, target = เฉลี่ย general users เท่านั้น (104 คน), เทรนบน GIAA images ตาม protocol Hayashi-san
- GIAA/PIAA-test image overlap (941/1039) **ไม่ใช่ leak** (transfer learning จาก user อื่น)
- leak = เอา rating ของ target user เองมาปนใน target
- **บทเรียน:** leak ≠ "เคยเห็นรูป" แต่ = "เคยเห็นคำตอบของคนที่จะทดสอบ"
- ⚠️ ไฟล์ 2 เวอร์ชัน: `exp1_clipft_*` = screen (leak, art Hybrid 0.516) / `exp1_ftpf_*` = leak-free (art Hybrid 0.478) → **ใช้ ftpf**

### Bug 5: exp2 CV bug (round 1)
- ปัญหา: RidgeCV เลือก alpha โดยที่ rating คนเดียวกันอยู่ทั้ง train/val → memorize user identity
- แก้: GroupKFold by user + PCA-20

---

## 7. รายละเอียดเทคนิคที่เข้าใจแล้ว (สำหรับตอบคำถาม)

- **Ridge = L2 penalty** (λ×Σw², หด w ไม่เป็น 0), **Lasso = L1** (|w|, ตัด feature เป็น 0 ได้). "Lasso ropes features out"
- **ทำไมตัด penalty ออกไม่ได้:** feature 4096 > sample 100 → matrix singular แก้ไม่ได้ ต้องมี penalty. แก้ที่ data prep (StandardScaler) ไม่ใช่ถอด penalty
- **L2-normalization (per-row, ต่อภาพ) vs StandardScaler (per-column, ต่อ feature)** — คนละแกน
- **VLM layer extraction:** ภาพ+prompt → tokenize → image/text tokens → ไหลผ่าน layers → จับ hidden state ที่ layer 15 → เก็บเฉพาะ text tokens (มี concept กลั่นแล้ว, ทิ้ง image tokens) → avg-pool → 4096-dim
- **CCC vs SROCC:** CCC สนใจทั้งค่า+ranking (ลงโทษ variance collapse), SROCC สนใจแค่ ranking
- **CLIP fine-tune = ปลดล็อกชั่วคราวครั้งเดียว → เทรน → freeze กลับ** ตอนใช้จริง frozen เหมือนเดิม
- **Statistical test selection:** paired vs independent × parametric vs non-parametric. Wilcoxon = paired non-parametric (ไม่สมมติ normal, ทน outlier). มีมาตั้งแต่ 1945 อ้างเป็น general stat ได้
- **Loss ≠ metric ≠ statistical test:** loss=train-time, metric=evaluate, stat test=เช็คว่าต่างจริงไหม
- **Loss เลือกจาก output type:** MSE (ต่อเนื่อง default) / MAE (outlier) / Cross-entropy (categorical) / EMD (distribution/ordinal เช่น NIMA) / Ranking / Contrastive. เริ่ม default ก่อน หา loss ดีกว่าจาก Methods section ของ paper ในสาขาแคบ
- **emo_r = 0.272** = Pearson corr ระหว่างอารมณ์ทายกับจริง = คอขวดหลัก
- **ICI/MIR ใช้ user-traits ไม่ใช่ emotion** → วางแถวแยก อย่าใส่คอลัมน์ Hybrid

---

## 8. Config ของ Ryu & Yanaka (arXiv 2604.11374) — VLM reference

| ประเด็น | เปเปอร์ | ที่เราทำ |
|---|---|---|
| Model | Qwen3-VL 2B/4B/8B (4B ดีสุด) | Qwen3-VL-8B (ไม่ตาม 4B) |
| ชั้น | LT15 (LLM decoder layer 15) | LT15 ✓ (sweep แล้ว plateau 15-35) |
| Pooling | average pooling text tokens | avg-pool ✓ |
| Prompt | "Assess the aesthetics of this image." | ✓ |
| Downstream | Ridge + StandardScaler | ✓ |
| Metric | Spearman ρ (SROCC) | เราใช้ CCC เป็นหลักด้วย |

เราออกแบบ extract ให้เก็บทุก layer (LT+LV) รอบเดียว → sweep เลือก layer เองได้ไม่ต้องยืม GPU ซ้ำ
LT (text tokens) ชนะ LV (image tokens) ทุก layer → ตรงเปเปอร์

---

## 9. ขั้นตอนต่อไป + แผนตีพิมพ์

### paper มี 7 ชิ้นแล้ว
1. Emotion = แกน personalization (P vs S oracle + Wilcoxon r=0.82)
2. Redundancy monotonic 4 backbones
3. Leakage ablation −0.09 (methodological rigor)
4. Ridge ง่ายๆ เกือบแตะ ICI/MIR
5. Noise ceiling (P-oracle เฟ้อ vs self-agreement 0.693)
6. Traits ทำนาย emotion perception ไม่ได้ (rigorous negative)
7. Cold-start crossover ~25 ภาพ
+ RQ3 (null, honest) + RQ4 (cross-domain, แข็งสุด)

### การทดลองที่ยังทำได้ (เรียงตามคุ้ม)
1. **Cold-start analysis** — กี่ ratings ก่อน personal ชนะ population (มีผลเบื้องต้นแล้ว)
2. **Noise ceiling analysis** — ใช้ test-retest 4,509 คู่ (เกือบเสร็จ)
3. **Trait-conditioned emotion** — ทำแล้วเป็น negative (exp2)
4. CLIP-ft-emotion + traits concat ใน Hybrid — อาจดัน 0.400 → 0.42-0.45
5. fine-tune Qwen (แพง ทำถ้ามีเวลา)
6. active selection ว่าให้ user rate ภาพไหนก่อน (future work)

### ประเมินเพดานแบบไม่ขายฝัน
- เต็มที่ ~0.37-0.40 ยังไม่แซง ICI ด้วย linear pipeline (ล็อกด้วย image-only S-oracle 0.328)
- จะแซงได้ต้องทาย **personal emotion** ซึ่งต้องข้อมูลเกินรูป (traits/history) = future work เกิน scope
- **คำแนะนำ:** หยุดไล่ acc เมื่อ ablation จบ เทเวลาให้ paper quality

### เรื่อง venue — อัปเดตหลังประชุม (สำคัญ)
**อาจารย์แนะนำให้ลอง ACII หรือ ACM Multimedia หรือ challenge top-tier**
Pinwa อยากดันให้สุด (ถ้าไม่ผ่านก็ได้ comment มาปรับแล้วยื่นที่ต่ำลง = venue laddering)

**เป้าหมายหลักตอนนี้: ACII 2027** (top-tier ของสาขา affective computing, IEEE co-sponsored)

**Timing สำคัญ (ณ ก.ค. 2026):**
- ACII 2026 main track ปิดไปแล้ว (27 มี.ค. 2026)
- ACM MM 2026 ปิดไปแล้ว (1 เม.ย. 2026)
- → เล็งรอบ 2027 ทั้งคู่ มีเวลาเตรียม ~6-9 เดือน (ดีกับงานที่ไม่รีบ)

**กฎ venue laddering:** ห้าม double-submit พร้อมกัน, ต้องรอผลที่แรกก่อน (2-4 เดือน)
ลำดับ: ACII/ACM MM 2027 → ICMI/venue กลุ่มเดียวกัน → IEEE Access (safety net)

**ให้อาจารย์ (Hiyoshi-san) + Hayashi-san เป็น co-author และช่วย review ก่อน submit**
ระวัง ACM MM: ชอบงาน multimodal โดยเนื้อแท้ ต้อง frame image+emotion+traits เป็น multimodal ให้ชัด

### Experiment ที่อาจารย์แนะนำ (กำลังจะทำ)
"in which case emotion helps CLIP: positive vs negative case"
= เจาะว่า emotion-mediation ช่วยเมื่อไหร่ ไม่ช่วยเมื่อไหร่ (เปลี่ยนจากค่าเฉลี่ยเป็นเข้าใจกลไก)
spec เขียนไว้ใน SPEC_qwen4b_and_emotion_case.md — สมมติฐานหลัก: emotion ช่วยเมื่อทายอารมณ์แม่น (emo_r สูง)
+ ทำ Qwen3-VL-4B replication ตามเปเปอร์เป๊ะ (เปเปอร์ใช้ Qwen3 ไม่ใช่ Qwen2, variant 4B — 2B/4B/8B ดีคนละ attribute)

### เปเปอร์ที่ต้องอ่าน
| เปเปอร์ | ทำไม |
|---|---|
| Ryu & Yanaka arXiv:2604.11374 | VLM config (อ่านแล้ว) |
| Liu & Wagemans arXiv:2603.18108 | interpretable IAA + residual → justify Hybrid (ก่อนเขียน method) |
| Lan et al. HNEF 2024 | related work — emotion เป็น auxiliary ไม่ใช่ mediator |
| Iigaya et al. 2021 NHB | justify linear formula |
| LoRA arXiv:2106.09685 | ถ้า fine-tune เพิ่ม (แต่ full fine-tune ก็พอ ไม่ต้อง LoRA) |

---

## 10. เครื่องมือและ environment

| รายการ | รายละเอียด |
|---|---|
| Python | VSCode + uv |
| Framework | PyTorch |
| Backbones | CLIP (frozen & fine-tuned), Qwen2-VL-2B, Qwen3-VL-8B (37 layers) |
| Repo | github.com/pinwap/JAIST-PIAA (branch master) |
| Project path | D:\PINWA\PROJECT\JAIST-PIAA |
| Output path | D:\Pin\STUDY\0CU\แลกเปลี่ยน\JAIST Internship2025\PIAA_project\output |
| XPASS-Simple | D:/PINWA/PROJECT/XPASS-Simple (clone แยก เก็บไว้ reproduce ICI/MIR อย่าลบ/merge) |
| GPU | RTX 5090 เพื่อน (32GB, รัน Qwen 8B ได้), RTX 2080 ตัวเอง (8GB, รัน Ridge/Qwen2-2B) |
| Experiment tracking | Claude Code สำหรับ multi-week runs |
| ไฟล์โค้ดหลัก | xpass_loader.py, exp0_sanity_check.py, exp05_decompose.py, extract_clip_features.py, extract_vlm_features.py, exp1_main.py, finetune_clip_perfold.py, exp1_perfold.py, vlm_layer_sweep.py |
| เอกสารใน repo | docs/METHODOLOGY_LOG.md |

---

## 11. สไตล์การทำงาน/สื่อสารของ Pinwa (สำคัญมากสำหรับแชทใหม่)

### กฎการสื่อสาร (ต้องทำทุกครั้ง)
1. **ผลลัพธ์ก่อน เหตุผลทีหลัง** (ขึ้นต้นด้วย ผ่าน/ไม่ผ่าน/เจอปัญหา)
2. **ภาษาคน เข้าใจง่าย ละเอียด ไม่ห้วน** — ไม่ dump log, ไม่ใช้ภาษา fancy/AI-sounding
3. **ศัพท์เทคนิคทุกคำต้องอธิบายความหมายเมื่อใช้ครั้งแรก** ห้ามสมมติว่ารู้แล้ว ห้ามย่อชื่อไฟล์/ตัวแปรโดยไม่ define
4. **การตัดสินใจ A/B ระบุชัด** "ต้องเลือก: A หรือ B" แยกบรรทัด
5. **ตัวเลขหลายค่า → ตาราง**
6. สื่อสารกับ Claude **เป็นภาษาไทย** แต่เขียน professional message เป็นอังกฤษ

### วิธีเรียนรู้ที่ชอบ
- **Active recall testing** — ให้ตอบคำถามยืนยันความเข้าใจก่อนเฉลย (ใช้ ask_user_input ปุ่มกดง่ายกว่าพิมพ์)
- อธิบาย concept ผ่านตัวอย่างจับต้องได้ + diagram/ภาพ (ช่วยเข้าใจมาก)
- ทดสอบจนมั่นใจว่าเข้าใจ 100% ก่อนไปต่อ

### เรื่องความซื่อสัตย์ (critical)
- **ห้ามแต่งตัวเลข/เคลมมั่ว** Pinwa จับได้และเตือนหลายครั้ง
- ถ้าไม่ได้อ่าน paper จริงต้องบอกตรงๆ ห้ามอ้างว่าอ่าน
- ถ้าไม่แน่ใจให้ verify จากไฟล์จริงก่อนตอบ ไม่ตอบจากความจำ
- ยอมรับ limitation อย่างเปิดเผย

### การนำเสนอ
- ใช้ slides > Notion (คุม pacing, เล่า story ได้ดีกว่า)
- แยก spoken script ออกจาก slide content
- **ไม่เอาสไลด์ fancy** ไม่เอา emoji เยอะ ไม่เอาภาษาโฆษณา เอาเรียบ อบอุ่น ดูเป็นคนเขียน
- เล่าแบบ story: เจอปัญหา → แก้ → ได้อะไร

---

## 12. ไฟล์ deliverable ที่สร้างไว้แล้ว (ใน outputs)

- `meeting_script.md` — บทพูดภาษาอังกฤษ 11 สไลด์
- `meeting_tables.md` — ตารางแปะสไลด์
- `meeting_backup_qa.md` — 11 คำถามสำรอง
- `SPEC_consolidate_results.md` — spec ให้ Claude Code รวมตัวเลข (master_comparison_full.csv, StandardScaler before/after)
- สไลด์ .tsx 12 ไฟล์ (แก้แล้ว: เอา emoji ออก, ภาษาธรรมชาติ, Wilcoxon ตัวเลขใหม่, ชื่อ Hayashi-san)
- rq3_rq4_explorer.xlsx, explore_rq3_rq4.ipynb, permutation_convergence.png, nostalgia_by_domain.png

### สไลด์ที่รอ Claude Code เติม
- StandardScaler before/after: เลข "ก่อนแก้" (0.006) ต้องดึงจาก log เก่า (มี scaler_ablation.csv แล้วตาม Claude Code)
- master_comparison_full.csv: ยังขาด Qwen3 + CLIP-ft ในไฟล์ final_comparison.csv เดิม

---

## 13. คำถามที่เตรียมถาม supervisor รอบนี้

1. ควร fine-tune Qwen ด้วยไหม หรือ finding "CLIP เล็ก fine-tune ชนะ Qwen ยักษ์ frozen" แข็งพอแล้ว?
2. ควรไล่ acc ต่อ หรือโฟกัส interpretability + decomposition แล้วเริ่มเขียน paper?
3. ใช้เลข ICI/MIR ที่ reproduce เอง (0.409/0.411 บน split เดียวกัน) เป็นตัวเทียบทางการได้ไหม?
4. จากงานนี้ ควรวางแผนตีพิมพ์ระดับไหน ต้องทำอะไรเพิ่ม? (แทนคำถาม IEEE Access เดิม)

---

## 14. สิ่งที่ควรระวังในแชทใหม่

- **ตัวเลข 2 ชุด:** Wilcoxon เก่า/ใหม่, CLIP-ft screen(leak)/ftpf(clean) — ใช้ชุด final/clean เสมอ
- **ชื่อคน:** ICI/MIR = Hayashi-san, supervisor = Hiyoshi-san
- **nostalgia:** เป็น formula weight ไม่ใช่ raw emotion score
- **core7** ทุกตาราง อย่าปน full9
- verify จากไฟล์จริงก่อนเคลมตัวเลข
