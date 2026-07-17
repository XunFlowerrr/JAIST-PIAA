"""สร้าง Excel database รวมผลการทดลองทุกอย่าง แยก sheet
Output: output/PIAA_experiment_database.xlsx
ตัวเลขดิบ = ค่าที่วัดได้ (จาก output/*.csv) ; คอลัมน์ที่ derive ใช้ Excel formula
"""
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

PROJ = Path(__file__).resolve().parents[2]
OUT = PROJ / "output"

FONT = "Arial"
H_FILL = PatternFill("solid", fgColor="1F4E78")     # navy header
H_FONT = Font(name=FONT, bold=True, color="FFFFFF", size=11)
TITLE_FONT = Font(name=FONT, bold=True, size=14, color="1F4E78")
DESC_FONT = Font(name=FONT, italic=True, size=10, color="404040")
CELL_FONT = Font(name=FONT, size=10)
BEST_FILL = PatternFill("solid", fgColor="C6EFCE")  # green = best
WARN_FILL = PatternFill("solid", fgColor="FFC7CE")  # red = broken/leaky
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

wb = Workbook()
wb.remove(wb.active)


def sheet(name, title, desc):
    ws = wb.create_sheet(name)
    ws["A1"] = title; ws["A1"].font = TITLE_FONT
    ws["A2"] = desc; ws["A2"].font = DESC_FONT
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells("A2:J2"); ws.row_dimensions[2].height = 42
    ws.freeze_panes = "A5"
    return ws


def header(ws, cols, row=4):
    for j, c in enumerate(cols, 1):
        cell = ws.cell(row, j, c)
        cell.font = H_FONT; cell.fill = H_FILL; cell.border = BORDER
        cell.alignment = Alignment(horizontal="center", wrap_text=True)


def put(ws, r, c, v, bold=False, fill=None, num="0.000", center=True):
    cell = ws.cell(r, c, v)
    cell.font = Font(name=FONT, size=10, bold=bold)
    cell.border = BORDER
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        cell.number_format = num
    if center:
        cell.alignment = Alignment(horizontal="center")
    if fill:
        cell.fill = fill
    return cell


def widths(ws, w):
    for col, width in w.items():
        ws.column_dimensions[col].width = width


# ══════════════════════════ 00 INDEX ══════════════════════════
ws = wb.create_sheet("00_INDEX")
ws["A1"] = "PIAA Experiment Database — Emotion-Mediated Personalized Aesthetics"
ws["A1"].font = Font(name=FONT, bold=True, size=15, color="1F4E78")
ws["A2"] = ("Internal research log. ทุกตัวเลขมาจาก pipeline สุดท้าย: fair split + "
            "dedup + StandardScaler + leak-free เว้นแต่ระบุใน sheet 08_BugLog")
ws["A2"].font = DESC_FONT
idx = [
    ("01_Master", "ตารางหลัก — ทุก backbone × Direct/Hybrid × domain × CCC/SROCC (n=100, 5 folds)"),
    ("02_Wilcoxon", "พิสูจน์ Hybrid>Direct มีนัยสำคัญ (paired test) ต่อ support size"),
    ("03_Scaler", "หลักฐานว่าทำไมต้อง StandardScaler — CCC พังกับ L2-norm เฉพาะ feature มิติสูง"),
    ("04_Finetune", "Fine-tune CLIP: เวอร์ชัน leak (screen) vs leak-free (per-fold) — before/after"),
    ("05_VLM_Layers", "Qwen3-VL: sweep 37 ชั้น LT(text) vs LV(image) — เลือกชั้นดีสุด"),
    ("06_Trait_exp2", "Trait-conditioned mediation — negative finding (traits ทำนายอารมณ์ไม่ได้)"),
    ("07_NoiseCeiling", "เพดานจริง — test-retest ของมนุษย์ จาก rating ซ้ำ 4,509 คู่"),
    ("08_BugLog", "บันทึก bug ทุกตัว: เจออะไร → แก้ยังไง → ผล before/after"),
    ("09_EarlyExp", "ผลรอบก่อน (exp0/05/075) + RQ3 personality + RQ4 cross-domain"),
]
ws["A4"] = "Sheet"; ws["B4"] = "เนื้อหา"
for c in ("A4", "B4"):
    ws[c].font = H_FONT; ws[c].fill = H_FILL
for i, (s, d) in enumerate(idx, 5):
    ws.cell(i, 1, s).font = Font(name=FONT, bold=True, size=10, color="1F4E78")
    ws.cell(i, 2, d).font = CELL_FONT
ws["A16"] = "KEY FINDINGS (one-liners)"; ws["A16"].font = TITLE_FONT
finds = [
    "1. Emotion = แกนของ personalization (P-oracle 0.725 >> Direct; Wilcoxon r=0.82)",
    "2. Redundancy monotonic: ยิ่ง backbone เก่ง emotion-mediation ยิ่งช่วยน้อย (0.073→0.006)",
    "3. Leakage ablation: screen เฟ้อ +0.09 CCC (0.477→0.387) — จับได้ก่อนรายงาน",
    "4. CLIP-ft-emotion (0.400) เกือบแตะ ICI/MIR (0.409/0.411) ด้วย feature+Ridge ง่ายๆ",
    "5. Noise ceiling: P-oracle (0.725) > human self-agreement (0.693) → เพดานจริงต่ำกว่า",
    "6. Traits ทำนาย individual emotion deviation ไม่ได้ (grouped-CV shrink เป็น 0) — negative",
    "7. Cold-start: Pop-formula (0 ภาพ, 0.314) ชนะ personalization ที่ n<=25 ภาพ",
]
for i, f in enumerate(finds, 17):
    ws.cell(i, 1, f).font = CELL_FONT
    ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=8)
widths(ws, {"A": 22, "B": 95})


# ══════════════════════════ 01 MASTER ══════════════════════════
ws = sheet("01_Master", "Master Comparison — all backbones (n_train=100)",
           "CCC = calibration+ranking (main metric) ; SROCC = ranking only. "
           "avg = เฉลี่ย 3 domains. 'emotion_adds' = Hybrid−Direct (Excel formula). "
           "ICI/MIR = baseline ของ Hiyoshi-san (ใช้ user-traits ไม่ใช่ emotion) วางแถวแยก. "
           "P-oracle = upper bound (ใส่ GT emotions). ★ = backbone ดีสุดของเรา")
mf = pd.read_csv(OUT / "master_comparison_full.csv")
order = ["Ridge-CLIP-frozen", "Ridge-CLIP-ft-emotion", "Ridge-CLIP-ft-overall",
         "Ridge-Qwen2-vision", "Ridge-Qwen3-VL-8B-LT15", "ICI", "MIR", "P-oracle"]
header(ws, ["Backbone", "Variant", "art CCC", "fashion CCC", "landscape CCC",
            "avg CCC", "avg SROCC", "emotion_adds (avg)"])
r = 5
best_hybrid = mf[(mf.domain == "avg") & (mf.variant == "Hybrid")].CCC.max()
for model in order:
    sub = mf[mf.model == model]
    for variant in ["Direct", "Hybrid", "personalized", "P-oracle"]:
        v = sub[sub.variant == variant]
        if v.empty:
            continue
        dom = {d: v[v.domain == d] for d in ["art", "fashion", "landscape", "avg"]}
        label = model.replace("Ridge-", "")
        put(ws, r, 1, label, center=False)
        put(ws, r, 2, variant, center=False)
        for j, d in enumerate(["art", "fashion", "landscape", "avg"], 3):
            put(ws, r, j, float(dom[d].CCC.iloc[0]) if not dom[d].empty else None)
        put(ws, r, 7, float(dom["avg"].SROCC.iloc[0]))
        # emotion_adds = Hybrid_avg − Direct_avg (ค่านิ่ง; ไฟล์เปิดได้ทุก viewer)
        if variant == "Hybrid":
            direct_avg = float(sub[(sub.variant == "Direct") & (sub.domain == "avg")].CCC.iloc[0])
            hv = float(dom["avg"].CCC.iloc[0])
            put(ws, r, 8, round(hv - direct_avg, 4), num="+0.000;-0.000")
            if abs(hv - best_hybrid) < 1e-9:
                for cc in range(1, 9):
                    ws.cell(r, cc).fill = BEST_FILL
                ws.cell(r, 1, "★ " + label)
        r += 1
widths(ws, {"A": 22, "B": 13, "C": 9, "D": 10, "E": 12, "F": 9, "G": 10, "H": 16})


# ══════════════════════════ 02 WILCOXON ══════════════════════════
ws = sheet("02_Wilcoxon", "Wilcoxon signed-rank — Hybrid vs Direct (paired, per user)",
           "จับคู่ Hybrid/Direct ของ user เดียวกัน (fold,domain,support) แล้วทดสอบผลต่าง. "
           "median Δ = ค่ากลางของ (Hybrid−Direct). win% = สัดส่วน user ที่ Hybrid ชนะ. "
           "effect r = ขนาดผล (0.3 เล็ก, 0.5 ใหญ่). sig: *** p<0.001. "
           "รูปทรง: n=10 เกือบศูนย์ → พุ่งที่ n=25 → คงสูง (ทั้ง CLIP/Qwen2 = robust)")
header(ws, ["Backbone", "n_train", "n_pairs", "median Δ", "Hybrid win %",
            "p-value", "effect r", "sig"])
r = 5
for lab, f in [("CLIP", "wilcoxon_CLIP_ccc.csv"), ("Qwen2-vision", "wilcoxon_Qwen2_ccc.csv")]:
    w = pd.read_csv(OUT / f)
    w = w[(w.domain == "ALL")].sort_values("n_train")
    for _, row in w.iterrows():
        if str(row.n_train) == "ALL":
            continue
        put(ws, r, 1, lab, center=False)
        put(ws, r, 2, int(row.n_train), num="0")
        put(ws, r, 3, int(row.n_pairs), num="0")
        put(ws, r, 4, float(row.median_delta), num="+0.000;-0.000")
        put(ws, r, 5, float(row["hybrid_win%"]), num="0.0")
        put(ws, r, 6, float(row.p_value), num="0.0E+00")
        put(ws, r, 7, float(row.effect_r))
        put(ws, r, 8, row.sig)
        r += 1
widths(ws, {"A": 15, "B": 9, "C": 9, "D": 11, "E": 13, "F": 11, "G": 10, "H": 7})


# ══════════════════════════ 03 SCALER ══════════════════════════
ws = sheet("03_Scaler", "StandardScaler ablation — why it is critical",
           "ปัญหา: L2-norm ทำให้ CCC พังแต่ SROCC ปกติ (variance-collapse ของ feature มิติสูง). "
           "CLIP 512d แทบไม่เปลี่ยน แต่ Qwen3 4096d พังจาก 0.376→0.006 → เป็นปัญหาเฉพาะมิติสูง. "
           "เปเปอร์ Ryu&Yanaka จึงระบุ StandardScaler")
sc = pd.read_csv(OUT / "scaler_ablation.csv")
header(ws, ["Backbone", "Preprocessing", "CCC", "SROCC", "note"])
r = 5
for _, row in sc.iterrows():
    broke = row.CCC < 0.05
    put(ws, r, 1, row.backbone, center=False)
    put(ws, r, 2, row.scaler, center=False)
    put(ws, r, 3, float(row.CCC), fill=WARN_FILL if broke else None)
    put(ws, r, 4, float(row.SROCC))
    put(ws, r, 5, "CCC พัง (SROCC ปกติ)" if broke else "", center=False)
    r += 1
widths(ws, {"A": 24, "B": 16, "C": 9, "D": 9, "E": 22})


# ══════════════════════════ 04 FINETUNE leak vs clean ══════════════════════════
ws = sheet("04_Finetune", "Fine-tune CLIP — leaky screen vs leak-free (n=100, CCC)",
           "screen (leaky) = target เฉลี่ยทุก user รวม test users → เฟ้อ. "
           "leak-free = target เฉลี่ย general users เท่านั้น ต่อ fold (protocol GIAA). "
           "inflation = screen − clean (Excel formula). ผลจริงคือคอลัมน์ clean")


def n100(csv, setting):
    df = pd.read_csv(OUT / csv)
    s = df[(df.n_train == 100) & (df.setting == setting)]
    return float(s.CCC.mean())


header(ws, ["Target", "Condition", "screen (leaky) CCC", "leak-free CCC",
            "inflation", "note"])
rows04 = [
    ("emotion", "Direct", n100("exp1_clipft_emo_summary.csv", "Direct"), n100("exp1_ftpf_emo_summary.csv", "Direct")),
    ("emotion", "Hybrid", n100("exp1_clipft_emo_summary.csv", "Hybrid"), n100("exp1_ftpf_emo_summary.csv", "Hybrid")),
    ("overall", "Direct", n100("exp1_clipft_ovr_summary.csv", "Direct"), n100("exp1_ftpf_ovr_summary.csv", "Direct")),
    ("overall", "Hybrid", n100("exp1_clipft_ovr_summary.csv", "Hybrid"), n100("exp1_ftpf_ovr_summary.csv", "Hybrid")),
]
r = 5
for tgt, cond, scr, clean in rows04:
    put(ws, r, 1, tgt, center=False)
    put(ws, r, 2, cond, center=False)
    put(ws, r, 3, scr, fill=WARN_FILL)
    put(ws, r, 4, clean, fill=BEST_FILL if cond == "Hybrid" else None)
    put(ws, r, 5, round(scr - clean, 4), num="+0.000;-0.000")
    put(ws, r, 6, "ผลรายงานจริง = leak-free" if cond == "Hybrid" else "", center=False)
    r += 1
widths(ws, {"A": 11, "B": 11, "C": 17, "D": 14, "E": 11, "F": 22})


# ══════════════════════════ 05 VLM LAYERS ══════════════════════════
ws = sheet("05_VLM_Layers", "Qwen3-VL-8B layer sweep (Direct, StandardScaler)",
           "forward รอบเดียวเก็บ 37 ชั้น × 2 แบบ token. LT=text tokens, LV=image tokens. "
           "LT ชนะ LV ทุกชั้น (ตรงเปเปอร์). LT15 = ชั้นที่เปเปอร์ใช้ ≈ ดีสุด. โชว์ 12 อันดับแรก")
vs = pd.read_csv(OUT / "vlm_layer_sweep.csv").sort_values("CCC", ascending=False).head(12)
header(ws, ["rank", "token type", "layer", "CCC", "SROCC"])
r = 5
for i, (_, row) in enumerate(vs.iterrows(), 1):
    put(ws, r, 1, i, num="0")
    put(ws, r, 2, row["type"])
    put(ws, r, 3, int(row.layer), num="0")
    put(ws, r, 4, float(row.CCC))
    put(ws, r, 5, float(row.SROCC))
    if int(row.layer) == 15 and row["type"] == "LT":
        for cc in range(1, 6):
            ws.cell(r, cc).fill = BEST_FILL
        ws.cell(r, 2, "LT (paper)")
    r += 1
widths(ws, {"A": 7, "B": 13, "C": 8, "D": 9, "E": 9})


# ══════════════════════════ 06 TRAIT exp2 ══════════════════════════
ws = sheet("06_Trait_exp2", "Trait-conditioned mediation (exp2) — NEGATIVE finding",
           "ใช้ traits 115d (เดียวกับ MIR/ICI) เรียนจาก general users ว่า traits ปรับอารมณ์ยังไง. "
           "ผล: Trait-* ≡ * เป๊ะ (grouped-CV เลือก shrink สุด α=1e6-7 = traits ไม่มี signal). "
           "Trait-zero < Pop-zero (สูตรจาก traits แพ้สูตรประชากร). "
           "Pop-zero (n=0, ไม่ personalize) ชนะ Hybrid ที่ n=10 → cold-start crossover ~25 ภาพ")
e2 = pd.read_csv(OUT / "exp2_trait_summary.csv")
piv = e2.pivot_table(index="setting", columns="n_train", values="CCC")
cols = [c for c in [0, 10, 25, 50, 100] if c in piv.columns]
header(ws, ["setting"] + [f"n={c}" for c in cols])
srt = ["Pop-zero", "Trait-zero", "Delta", "Trait-Delta", "Hybrid", "Trait-Hybrid"]
r = 5
for s in srt:
    if s not in piv.index:
        continue
    put(ws, r, 1, s, center=False, bold=s in ("Pop-zero", "Hybrid"))
    for j, c in enumerate(cols, 2):
        val = piv.loc[s, c]
        put(ws, r, j, None if pd.isna(val) else float(val),
            fill=BEST_FILL if (s == "Pop-zero" and c == 0) else None)
    r += 1
widths(ws, {"A": 15, "B": 9, "C": 9, "D": 9, "E": 9, "F": 9})


# ══════════════════════════ 07 NOISE CEILING ══════════════════════════
ws = sheet("07_NoiseCeiling", "Noise ceiling — human self-agreement (test-retest)",
           "จาก rating ซ้ำ 4,509 คู่ (คนเดิม ภาพเดิม 2 ครั้ง). "
           "overall self-agreement CCC=0.693 < P-oracle 0.725 → oracle เฟ้อจาก same-session "
           "shared variance. เพดานจริงที่โมเดลแตะได้ ≤ 0.69. อารมณ์เองก็ noisy (CCC~0.62)")
header(ws, ["metric", "value", "หมายเหตุ"])
nc = [
    ("test-retest pairs", 4509, "5.1% ของ ratings, ครบทั้ง 129 users", "0"),
    ("overall self-agreement CCC", 0.693, "คนเดิมเห็นด้วยกับตัวเอง", "0.000"),
    ("overall self-agreement SROCC", 0.684, "", "0.000"),
    ("exact same rating", 44.4, "% ที่ให้เลขเดิมเป๊ะ", "0.0"),
    ("within ±1", 84.4, "% ที่ต่างไม่เกิน 1", "0.0"),
    ("emotions self-agreement CCC", 0.620, "เฉลี่ย 9 อารมณ์ (0.58-0.67)", "0.000"),
    ("P-oracle (our ceiling)", 0.725, "> self-agreement → เฟ้อ", "0.000"),
    ("best real model (CLIP-ft-emo)", 0.400, "raw 55% ของ 0.725; ~58% ของ 0.69 ที่แตะได้จริง", "0.000"),
]
r = 5
for name, val, note, fmt in nc:
    put(ws, r, 1, name, center=False)
    put(ws, r, 2, val, num=fmt)
    put(ws, r, 3, note, center=False)
    r += 1
widths(ws, {"A": 30, "B": 12, "C": 40})


# ══════════════════════════ 08 BUG LOG ══════════════════════════
ws = sheet("08_BugLog", "Bug / milestone log — เจออะไร แก้ยังไง ผล before/after",
           "บันทึกทุก bug ที่กระทบตัวเลข เพื่อ reproducibility และเล่าใน meeting/paper")
header(ws, ["#", "ปัญหา (อาการ)", "สาเหตุ", "วิธีแก้", "ผล before → after"])
bugs = [
    ("1", "split ไม่ตรง baseline", "สุ่ม seed=42 → ภาพคนละชุดกับ ICI/MIR",
     "load_piaa_image_splits() อ่าน train/test_PIAA.txt (map sample_file→id 1:1)",
     "เทียบได้ apples-to-apples; CLIP-Hybrid 0.339→0.366"),
    ("2", "rating ซ้ำ (test-retest)", "4,509 คู่ ทุก 129 users; set_index คืนเกิน 100 แถว",
     "groupby(user,stimulus).mean() ก่อนเลือก train/test",
     "train/test = 100/50 unique เป๊ะ; ผล exp1 คลาดเล็กน้อย→ถูกต้อง"),
    ("3", "Qwen3 CCC พัง ~0.006", "feature 4096d + L2-norm → RidgeCV shrink → variance หด",
     "เปลี่ยนเป็น StandardScaler (ตามเปเปอร์)",
     "CCC 0.006→0.376 (SROCC ปกติทั้งคู่ 0.38→0.41)"),
    ("4", "fine-tune เฟ้อ", "target เฉลี่ยทุก user รวม test users (data leak)",
     "per-fold: target = general users เท่านั้น, เทรน GIAA images",
     "screen 0.477 → leak-free 0.387 (เฟ้อ +0.09)"),
    ("5", "Trait-zero แย่มาก 0.124", "RidgeCV LOO ระดับแถว → rating คนเดียวกันรั่วข้าม fold",
     "GroupKFold ตาม user + PCA-20 ในการเลือก alpha",
     "0.124→0.231 (แต่ยัง<Pop 0.314 → traits ไม่มี signal จริง)"),
    ("6", "ICI/MIR เฉลี่ยผิด", "สคริปต์เก็บแค่ fold ล่าสุดแทนเฉลี่ย 5 folds",
     "dedup ตาม timestamp แล้วเฉลี่ย 5 folds",
     "รายงานผิด 0.414/0.420 → ถูก 0.409/0.411"),
    ("7", "output ตกผิดโฟลเดอร์", "Path('output') relative ต่อ CWD ตอนรัน detached",
     "Path(__file__).parents[2]/'output' (absolute)",
     "ผลไม่หาย/ไม่ทับผิดที่"),
    ("8", "PowerShell ข้าม step", "orchestration function ข้าม fine-tune ทั้งหมด",
     "เปลี่ยนเป็น Python subprocess driver (_run_perfold.py)",
     "รัน 10 fine-tunes + PIAA ครบ"),
    ("9", "print ไทย crash", "cp1252 encode ไม่ได้ตอน redirect",
     "ตั้ง PYTHONUTF8=1",
     "log ไม่พัง"),
]
r = 5
for b in bugs:
    for j, v in enumerate(b, 1):
        c = put(ws, r, j, v, center=False)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[r].height = 30
    r += 1
widths(ws, {"A": 4, "B": 24, "C": 30, "D": 38, "E": 40})


# ══════════════════════════ 09 EARLY EXP ══════════════════════════
ws = sheet("09_EarlyExp", "Early experiments + interpretability (RQ3/RQ4)",
           "exp0/05/075 = รอบก่อนหน้า (สำรวจ). RQ3 = personality×emotion. "
           "RQ4 = สูตรอารมณ์ส่วนตัวถ่ายโอนข้าม domain ไหม (same-user vs random pair)")
header(ws, ["experiment", "สิ่งที่ทำ / metric", "ผล"])
early = [
    ("exp0", "GT emotions(9)→ridge→score", "full9=0.833, core7=0.720"),
    ("exp05", "decompose personal vs shared emotion", "P-oracle=0.720, S-oracle=0.328"),
    ("exp075", "pilot 1 fold CLIP→4 conditions", "Direct=0.285 … Delta=0.373"),
    ("RQ3", "personality (Big-5) × emotion weights", "correlation อ่อน (|r|<0.2 ส่วนใหญ่)"),
    ("RQ4 art-fashion", "same-user vs random-pair formula r", "0.775 vs 0.655 (p=2e-10) ***"),
    ("RQ4 art-landscape", "", "0.786 vs 0.654 (p=8e-16) ***"),
    ("RQ4 fashion-landscape", "", "0.805 vs 0.682 (p=4e-15) ***"),
]
r = 5
for e in early:
    for j, v in enumerate(e, 1):
        put(ws, r, j, v, center=False)
    r += 1
ws.cell(r + 1, 1, "RQ4 สรุป: สูตรอารมณ์ส่วนตัวคงที่ข้าม domain (same-user >> random) = personal & stable").font = Font(name=FONT, italic=True, size=10, color="1F4E78")
widths(ws, {"A": 22, "B": 36, "C": 40})

# order sheets: index first
wb.move_sheet("00_INDEX", -wb.sheetnames.index("00_INDEX"))
path = OUT / "PIAA_experiment_database.xlsx"
wb.save(path)
print(f"Saved {path}  ({len(wb.sheetnames)} sheets: {wb.sheetnames})")
