# exp2 — Trait-Conditioned Emotion Prediction: คำอธิบายละเอียด

> เอกสารนี้อธิบาย experiment ที่ทำไปแล้ว (exp2) ให้ครบ เพื่อให้แชทใหม่
> เข้าใจและช่วยอธิบาย/ต่อยอดได้ ถ้าต้องการข้อมูลเพิ่มให้ขอไฟล์เหล่านี้:
> exp2_*.csv, users.csv (trait vector), โค้ด exp2 ใน repo

## แรงจูงใจ (ทำไมทำ exp2)

คอขวดของงานคือ Stage 1 (ภาพ → อารมณ์ส่วนตัว) ทายได้แค่ emo_r = 0.272
exp05 บอกว่า personalization 88% มาจาก "การรับรู้อารมณ์ต่างกัน"
→ ถ้าทาย personal emotion ได้แม่นขึ้น จะดันผลได้

**ไอเดีย exp2:** dataset มี trait vector ต่อ user (บุคลิกภาพ + ความสนใจ + demographics,
~115-116 มิติ — ชุดเดียวกับที่ ICI/MIR ใช้) ลองใช้ traits ทำนายว่า
"อารมณ์ของ user คนนี้ต่างจากค่าเฉลี่ยประชากรยังไง"

สูตร: emotion_u = population_emotion + g(traits_u, image)
โดย g เรียนจาก general users 104 คน (~50k ratings)

**ถ้าสำเร็จ:** ได้ zero-shot personalization (user ใหม่ n=0 ภาพ ก็ทายได้จาก traits)
+ แก้ cold-start (ตอนนี้ n=10 emotion ช่วยแค่ +0.007 เพราะข้อมูลน้อยเรียน residual ไม่ได้)
+ เทียบ ICI/MIR แฟร์สมบูรณ์ (input เดียวกันเป๊ะ ต่างแค่เราผ่าน emotion bottleneck ที่ตีความได้)

## ผลลัพธ์ 2 รอบ

### รอบ 1 — มี bug (บทเรียนสำคัญ)
ใช้ RidgeCV ปกติ (leave-one-out ระดับแถว)
ผล: Trait-zero = 0.124 (แย่กว่าสูตรประชากร 0.314 มาก) และ emo_r แย่ลง
**สาเหตุ:** CV เลือก alpha โดยที่ rating ของ user คนเดียวกันอยู่ทั้ง train และ validation
→ โมเดล "จำ identity ของ user" แทนที่จะเรียน pattern จริงจาก traits
= เป็น leak แบบละเอียดในกระบวนการ cross-validation

### รอบ 2 — แก้ถูก (GroupKFold by user + PCA-20)
บังคับให้ user คนเดียวกันไม่อยู่ทั้ง train และ val (group by user)
ลดมิติ trait ด้วย PCA เหลือ 20 (กัน overfit)
ผล: **CV เลือก alpha = 10^6 ถึง 10^7 (shrink สุดขีด) ทั้ง 15 fold-domains**

| setting | n=0 | n=10 | n=25 | n=50 | n=100 |
|---|---|---|---|---|---|
| Pop-zero (สูตรประชากร) | 0.314 | – | – | – | – |
| Trait-zero | 0.231 | – | – | – | – |
| Hybrid (ไม่มี trait) | – | 0.201 | 0.311 | 0.366 | 0.400 |
| Trait-Hybrid | – | 0.201 | 0.310 | 0.366 | 0.400 |

**อ่านผล:** alpha สูงสุด = CV บอกเองว่า "trait ไม่มีข้อมูลถ่ายโอนข้ามคนได้เลย"
→ g(traits) หดเป็นเกือบ 0 → Trait-Hybrid ≡ Hybrid เป๊ะ (traits ไม่เพิ่มอะไร)

## ทำไมนี่คือ contribution ไม่ใช่ failure

**Rigorous negative finding:** "การรับรู้อารมณ์เฉพาะตัว ทำนายจาก
demographic/interest/personality (VAIAK) ไม่ได้ — ต้องวัดจาก rating ของคนนั้นเอง"

สอดคล้อง 3 หลักฐานอิสระ:
1. RQ3 — personality × สูตรอารมณ์ correlation อ่อน (ไม่รอด Bonferroni)
2. exp05 — personalization มาจาก idiosyncratic perception
3. ICI/MIR ที่ใช้ traits + neural net ก็นำ Hybrid ไร้ traits ของเราแค่ ~0.015

**Practical finding (cold-start):** สูตรประชากร (n=0, CCC 0.314) ชนะ personalization
ที่ n=10 (0.201), เสมอที่ n=25 → ระบบจริงควรใช้สูตรประชากรจนเก็บได้ ~25-50 ภาพ

**Methodological lesson:** รอบ 1 โชว์ว่า CV ที่ไม่ group by user ให้ผลลวงอันตราย
(แย่กว่า baseline) — เตือนงานอื่นในสาย PIAA ว่าต้อง group-CV

## จุดที่แชทใหม่ช่วยได้
- อธิบาย GroupKFold vs LOO-CV ทำไมต่างกันมาก (ทำไม LOO leak)
- ช่วยเขียนส่วนนี้เป็น paragraph สำหรับ paper (negative result + practical + methodological)
- ต่อยอด: ลอง feature อื่นแทน traits (เช่น user rating history embedding) ทำนาย emotion deviation
- เชื่อมกับ experiment ใหม่ (emotion-help case analysis) — ทั้งคู่ตอบ "personalization มาจากไหน"

## ข้อมูล/ไฟล์ที่แชทใหม่ควรขอถ้าจะเจาะลึก
- exp2 summary csv (ตัวเลข alpha ต่อ fold, ผล Trait-zero/Trait-Hybrid)
- users.csv (โครง trait vector 115-116 มิติ — บุคลิก/ความสนใจ/demographics)
- โค้ด exp2 (GroupKFold + PCA setup)
