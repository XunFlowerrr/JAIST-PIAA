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
| exp1 | full 5-fold, 6 conditions, support sweep 10/25/50/100 | **กำลังรัน / รอผล** |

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