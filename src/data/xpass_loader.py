"""
XPASS-Vis Data Loader + Statistics Verification
================================================
จุดประสงค์:
  1. โหลด annotation ของ XPASS-Vis เข้า pandas DataFrame รูปแบบมาตรฐานเดียว
  2. ตรวจสถิติเทียบกับตัวเลขใน paper (Table 4, Table S2) เพื่อยืนยันว่าโหลดถูกต้อง
  3. สร้าง 5-fold user-level split แบบเดียวกับ paper (Fig. 5)

วิธีใช้:
  python xpass_loader.py --data_dir /path/to/xpass_vis --check_stats

!!! ส่วนที่ต้องปรับให้ตรงกับไฟล์จริงของแล็บ มี marker `# ADAPT:` กำกับไว้ทุกจุด !!!
ผมไม่รู้ schema จริงของไฟล์ จึงเดาโครงสร้างที่พบบ่อยไว้ — ถ้าคอลัมน์ชื่อไม่ตรง
แก้ที่ COLUMN_MAP ด้านล่างจุดเดียวพอ
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ──────────────────────────────────────────────────────────────────────
# ค่าคงที่จาก paper — ใช้เป็น ground truth ในการตรวจสอบ
# ──────────────────────────────────────────────────────────────────────

# Table 4: composition หลัง quality control
PAPER_TABLE4 = {
    "art":       {"n_stimuli": 2345, "n_interactions": 31543},
    "fashion":   {"n_stimuli": 2082, "n_interactions": 28154},
    "landscape": {"n_stimuli": 2099, "n_interactions": 28139},
}
PAPER_TOTAL = {"n_stimuli": 6526, "n_interactions": 87836, "n_users": 129}

# Section III-E: ค่าเฉลี่ย overall score ต่อ domain
PAPER_OVERALL_MEAN = {"art": 3.23, "fashion": 3.32, "landscape": 3.42}

# Table S2: mean/SD ของแต่ละ item (overall ใช้สเกล 1-7, emotion ใช้ 1-5)
PAPER_TABLE_S2 = {
    # item:        (art_mean, art_sd, fashion_mean, fashion_sd, land_mean, land_sd)
    "like":         (2.92, 1.23, 3.06, 1.17, 3.26, 1.10),
    "beautiful":    (3.00, 1.23, 3.13, 1.14, 3.15, 1.17),
    "impressed":    (2.50, 1.22, 2.41, 1.18, 2.50, 1.22),
    "intellectual": (2.58, 1.24, 2.33, 1.20, 2.48, 1.23),
    "motivated":    (1.93, 1.10, 2.08, 1.18, 2.36, 1.27),
    "amused":       (2.72, 1.16, 2.92, 1.11, 3.08, 1.11),
    "nostalgic":    (2.03, 1.20, 1.93, 1.12, 2.12, 1.23),
    "sad":          (1.98, 1.19, 1.56, 0.91, 1.62, 0.96),
    "distasteful":  (2.07, 1.21, 1.85, 1.08, 1.78, 1.05),
}

EMOTION_COLS = list(PAPER_TABLE_S2.keys())  # 9 อารมณ์
ALL_RATING_COLS = ["overall"] + EMOTION_COLS

# ──────────────────────────────────────────────────────────────────────
# ADAPT: แก้ mapping นี้ให้ตรงกับชื่อคอลัมน์ในไฟล์จริง
# key = ชื่อมาตรฐานที่โค้ดทั้งโปรเจคจะใช้ / value = ชื่อในไฟล์ของแล็บ
# ──────────────────────────────────────────────────────────────────────
COLUMN_MAP = {
    "user_id":      "user_id",
    "stimulus_id":  "sample_id",
    "domain":       "genre",          # ค่าจริง: art/fashion/scenery
    "overall":      "Aesthetic",      # เก็บเป็น 0-6 ในไฟล์ → +1 ให้เป็น 1-7
    "like":         "Like",           # เก็บเป็น 0-4 ในไฟล์ → +1 ให้เป็น 1-5
    "beautiful":    "Beautiful",
    "distasteful":  "Distasteful",
    "impressed":    "Impressed",
    "intellectual": "Intellectually",
    "motivated":    "Motivated",
    "nostalgic":    "Nostalgic",
    "sad":          "Sad",
    "amused":       "Amused",
}

DOMAIN_NORMALIZE = {
    # ADAPT: เผื่อไฟล์ใช้ชื่ออื่น เช่น 'scenery', 'art_paint' ฯลฯ
    "art": "art", "fashion": "fashion", "landscape": "landscape",
    "scenery": "landscape",
}


def load_interactions(data_dir: str | Path) -> pd.DataFrame:
    """โหลด user-stimulus interactions ทั้งหมดเป็น long-format DataFrame

    คืนค่า DataFrame ที่มีคอลัมน์มาตรฐาน:
      user_id, stimulus_id, domain, overall, like, beautiful, distasteful,
      impressed, intellectual, motivated, nostalgic, sad, amused
    """
    data_dir = Path(data_dir)

    # ไฟล์ interaction หลักคือ ratings.csv (รวมทุก domain ในไฟล์เดียว)
    candidates = list(data_dir.glob("ratings*.csv")) + list(data_dir.glob("ratings*.parquet"))
    if not candidates:
        raise FileNotFoundError(
            f"ไม่พบไฟล์ .csv/.parquet ใน {data_dir} — "
            "แก้ load_interactions() ให้ชี้ไฟล์ที่ถูกต้อง"
        )

    frames = []
    for f in candidates:
        df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    # rename เป็นชื่อมาตรฐาน
    rename = {v: k for k, v in COLUMN_MAP.items() if v in df.columns}
    df = df.rename(columns=rename)

    missing = [c for c in ["user_id", "stimulus_id", "domain", "overall"]
               if c not in df.columns]
    if missing:
        raise KeyError(
            f"คอลัมน์จำเป็นหายไป: {missing}\n"
            f"คอลัมน์ที่มีในไฟล์: {list(df.columns)}\n"
            "→ แก้ COLUMN_MAP ให้ map ถูก"
        )

    # ไฟล์เก็บ emotion เป็น 0-based (0-4) แต่ paper รายงานเป็น 1-5 → +1 ให้ตรงสเกล
    # ส่วน overall (Aesthetic) ในไฟล์ตรงกับสเกล paper อยู่แล้ว ไม่ต้อง shift
    for col in EMOTION_COLS:
        if col in df.columns:
            df[col] = df[col] + 1

    df["domain"] = (
        df["domain"].astype(str).str.lower().str.strip().map(DOMAIN_NORMALIZE)
    )
    if df["domain"].isna().any():
        bad = df.loc[df["domain"].isna(), "domain"].unique()
        raise ValueError(f"พบค่า domain ที่ไม่รู้จัก: {bad} → เพิ่มใน DOMAIN_NORMALIZE")

    return df


# ──────────────────────────────────────────────────────────────────────
# Statistics verification
# ──────────────────────────────────────────────────────────────────────

def verify_stats(df: pd.DataFrame, tol_mean: float = 0.03) -> bool:
    """ตรวจสถิติเทียบกับ paper — print รายงาน, คืน True ถ้าผ่านทุกข้อ"""
    ok = True

    def check(name, got, expect, tol=0):
        nonlocal ok
        passed = abs(got - expect) <= tol
        ok &= passed
        mark = "✓" if passed else "✗"
        print(f"  {mark} {name:<42s} got={got!s:<10} expect={expect}")

    print("=" * 72)
    print("[1] Composition vs Table 4")
    print("=" * 72)
    check("total users", df["user_id"].nunique(), PAPER_TOTAL["n_users"])
    check("total stimuli", df["stimulus_id"].nunique(), PAPER_TOTAL["n_stimuli"])
    check("total interactions", len(df), PAPER_TOTAL["n_interactions"])
    for dom, exp in PAPER_TABLE4.items():
        sub = df[df["domain"] == dom]
        check(f"{dom}: stimuli", sub["stimulus_id"].nunique(), exp["n_stimuli"])
        check(f"{dom}: interactions", len(sub), exp["n_interactions"])

    print()
    print("=" * 72)
    print(f"[2] Overall score mean vs Section III-E (tol ±{tol_mean})")
    print("=" * 72)
    for dom, exp_mean in PAPER_OVERALL_MEAN.items():
        got = df.loc[df["domain"] == dom, "overall"].mean()
        check(f"{dom}: overall mean", round(got, 3), exp_mean, tol_mean)

    print()
    print("=" * 72)
    print(f"[3] Emotion item mean/SD vs Table S2 (tol ±{tol_mean})")
    print("=" * 72)
    have_emotions = [c for c in EMOTION_COLS if c in df.columns]
    if len(have_emotions) < 9:
        print(f"  ⚠ พบ emotion columns แค่ {len(have_emotions)}/9: {have_emotions}")
        ok = False
    for item in have_emotions:
        am, asd, fm, fsd, lm, lsd = PAPER_TABLE_S2[item]
        for dom, (em, esd) in zip(
            ["art", "fashion", "landscape"], [(am, asd), (fm, fsd), (lm, lsd)]
        ):
            v = df.loc[df["domain"] == dom, item]
            check(f"{dom}/{item}: mean", round(v.mean(), 3), em, tol_mean)
            check(f"{dom}/{item}: sd", round(v.std(), 3), esd, tol_mean)

    print()
    print("=" * 72)
    print("[4] Sanity: value ranges")
    print("=" * 72)
    o = df["overall"]
    check("overall min >= 1", int(o.min() >= 1), 1)
    check("overall max <= 7", int(o.max() <= 7), 1)
    for item in have_emotions:
        v = df[item]
        check(f"{item} in [1,5]", int(v.min() >= 1 and v.max() <= 5), 1)

    print()
    print("PASS ✓ — ข้อมูลตรงกับ paper ทุกจุด" if ok
          else "FAIL ✗ — มีจุดไม่ตรง ตรวจ marker ✗ ด้านบน "
               "(อาจเป็น quality-control filter ที่ยังไม่ apply, "
               "หรือ COLUMN_MAP map ผิด)")
    return ok


# ──────────────────────────────────────────────────────────────────────
# 5-fold user-level split (ตาม Fig. 5 ของ paper)
# ──────────────────────────────────────────────────────────────────────

def make_user_folds(df: pd.DataFrame, n_folds: int = 5, seed: int = 42):
    """แบ่ง users เป็น 5 folds: แต่ละ fold มี 20% เป็น target users (U_t)
    ที่เหลือ 80% เป็น general users (U_g)

    คืนค่า: list ของ dict {"general": array(user_ids), "target": array(user_ids)}
    """
    rng = np.random.RandomState(seed)
    users = np.sort(df["user_id"].unique())
    perm = rng.permutation(users)
    chunks = np.array_split(perm, n_folds)
    folds = []
    for i in range(n_folds):
        target = np.sort(chunks[i])
        general = np.sort(np.concatenate([chunks[j] for j in range(n_folds) if j != i]))
        folds.append({"general": general, "target": target})
    return folds


def load_official_folds(data_dir, n_folds: int = 5, genre: str = "art",
                        version_prefix: str = "v3"):
    """อ่าน official user split จาก Dataset/split/{version_prefix}_fold{i}/{genre}/
    (โครงสร้างเดียวกับที่ repo XPASS-Simple ของพี่ใช้ — เพื่อให้ fold เทียบกันตรงๆได้)

    target  = user_id ใน test_PIAA.txt ของ fold นั้น (ผู้ใช้ที่ personalize/ประเมินผล)
    general = user_id ใน train_users_GIAA.txt + val_users_GIAA.txt (ผู้ใช้ที่ใช้ fit สูตรกลาง)

    หมายเหตุ: user set เหมือนกันทุก genre ภายใน fold เดียวกัน (verify แล้ว) จึงอ่านจาก
    genre เดียวพอ ไม่ต้องอ่านซ้ำทุก genre

    คืนค่า: list ของ dict {"general": array(user_ids), "target": array(user_ids)}
    เหมือน make_user_folds() — ใช้แทนกันได้ตรงๆใน exp1_main.py
    """
    data_dir = Path(data_dir)
    folds = []
    for i in range(1, n_folds + 1):
        fold_dir = data_dir / "split" / f"{version_prefix}_fold{i}" / genre
        test_path = fold_dir / "test_PIAA.txt"
        with open(test_path, encoding="utf-8") as f:
            target = sorted({int(line.split("\t")[0]) for line in f if line.strip()})

        general = set()
        for fname in ("train_users_GIAA.txt", "val_users_GIAA.txt"):
            with open(fold_dir / fname, encoding="utf-8") as f:
                general.update(int(line.strip()) for line in f if line.strip())

        folds.append({
            "general": np.array(sorted(general)),
            "target": np.array(target),
        })
    return folds


def load_piaa_image_splits(data_dir, sample_file_to_sid, n_folds: int = 5,
                           version_prefix: str = "v3"):
    """อ่าน per-user train/test IMAGE split ของ PIAA finetune
    (train_PIAA.txt / test_PIAA.txt) — ภาพชุดเดียวกับที่ ICI/MIR ของพี่ใช้
    เพื่อให้ Ridge baseline เทียบกับ ICI/MIR ได้แบบ apples-to-apples

    แต่ละบรรทัดในไฟล์ format: user_id<TAB>sample_file
    map sample_file -> stimulus_id ผ่าน sample_file_to_sid (1:1, verify แล้ว 100%)

    domain ในโค้ดเราใช้ art/fashion/landscape แต่โฟลเดอร์ split ใช้ art/fashion/scenery
    → map landscape -> scenery ตอนอ่าน path

    คืนค่า: dict[fold_idx][domain][user_id] = {"train": [sid...], "test": [sid...]}
      - fold_idx เป็น 0-based (ให้ตรงกับ enumerate(folds) ใน exp1_main)
      - sid เป็น str (คีย์เดียวกับ feature map)
      - ลำดับใน train คงตาม train_PIAA.txt → subsample [:n_train] ได้ deterministic
    """
    data_dir = Path(data_dir)
    dir_of = {"art": "art", "fashion": "fashion", "landscape": "scenery"}
    out = {}
    for i in range(1, n_folds + 1):
        fi = i - 1
        out[fi] = {}
        for domain, dname in dir_of.items():
            fold_dir = data_dir / "split" / f"{version_prefix}_fold{i}" / dname
            per_user = {}
            for split_name, fname in (("train", "train_PIAA.txt"),
                                      ("test", "test_PIAA.txt")):
                with open(fold_dir / fname, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        uid_str, sf = line.rstrip("\n").split("\t")
                        sid = sample_file_to_sid.get(sf)
                        if sid is None:
                            continue  # ภาพไม่มีใน ratings/features → ข้าม
                        per_user.setdefault(
                            int(uid_str), {"train": [], "test": []}
                        )[split_name].append(sid)
            out[fi][domain] = per_user
    return out


def split_target_user(df_user: pd.DataFrame, n_train: int = 100,
                      n_test: int = 50, seed: int = 42):
    """แบ่งข้อมูลของ target user 1 คน (ภายใน 1 domain):
    train=100 / test=50 / val=ที่เหลือ — ตาม protocol ของ paper"""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(df_user))
    return {
        "train": df_user.iloc[idx[:n_train]],
        "test":  df_user.iloc[idx[n_train:n_train + n_test]],
        "val":   df_user.iloc[idx[n_train + n_test:]],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="โฟลเดอร์ที่มี annotation files")
    ap.add_argument("--check_stats", action="store_true")
    args = ap.parse_args()

    df = load_interactions(args.data_dir)
    print(f"โหลดสำเร็จ: {len(df):,} interactions, "
          f"{df['user_id'].nunique()} users, "
          f"{df['stimulus_id'].nunique():,} stimuli\n")

    if args.check_stats:
        verify_stats(df)

    folds = make_user_folds(df)
    print(f"\n5-fold split: fold sizes (target users) = "
          f"{[len(f['target']) for f in folds]}")
