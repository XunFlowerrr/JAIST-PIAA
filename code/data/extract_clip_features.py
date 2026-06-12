"""
ดึง CLIP ViT-B/16 features ของรูปทั้งหมดใน XPASS-Vis (ทำครั้งเดียว ใช้ทั้งโปรเจค)
================================================================================
ใช้ backbone เดียวกับ paper: CLIP ViT-B/16, OpenAI pretrained weights, frozen

ติดตั้ง dependencies ก่อน (ใน .venv):
  uv pip install torch torchvision transformers pillow tqdm
  (ถ้าไม่มี GPU ก็รันได้ — 6,526 รูปบน CPU ใช้เวลา ~15-30 นาที)

วิธีใช้:
  python extract_clip_features.py --images_dir <โฟลเดอร์รูป> --ratings_csv Dataset/maked/ratings.csv

ผลลัพธ์: clip_features.npz  (keys: stimulus_ids, features [N,512])

หมายเหตุ schema จริง (XPASS-Vis):
  - การ map ไม่ได้ใช้ stimulus_id (sample_id) ตรงกับชื่อไฟล์ — ต้อง join ผ่าน
    คอลัมน์ sample_file ใน ratings.csv
  - scenery: sample_file เป็น .mp4 (วิดีโอต้นฉบับ) แต่ใน Dataset/sample/scenery_image/
    มี "เฟรมตัวแทน" สกัดไว้ล่วงหน้าแล้วเป็น .jpg ชื่อเดียวกัน (แค่เปลี่ยนนามสกุล)
    → ไม่ต้องสุ่ม/สกัดเฟรมจากวิดีโอเอง แค่ swap .mp4 → .jpg
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def build_path_map(images_dir: Path) -> dict[str, Path]:
    """map: ชื่อไฟล์ (เต็ม รวมนามสกุล) → path (ค้น recursive, ข้าม __MACOSX)"""
    m = {}
    for p in images_dir.rglob("*"):
        if "__MACOSX" in p.parts:
            continue
        if p.suffix.lower() in IMG_EXTS:
            m[p.name] = p
    return m


def resolve_sample_file(sample_file: str) -> str:
    """scenery: sample_file คือ .mp4 (วิดีโอ) แต่เฟรมตัวแทนถูกสกัดไว้แล้วเป็น .jpg
    ชื่อเดียวกัน → swap นามสกุล"""
    if sample_file.lower().endswith(".mp4"):
        return sample_file[:-4] + ".jpg"
    return sample_file


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--ratings_csv", required=True)
    ap.add_argument("--out", default="clip_features.npz")
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {device}")

    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(device).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")

    df = pd.read_csv(args.ratings_csv)
    id_col = "stimulus_id" if "stimulus_id" in df.columns else "sample_id"
    sub = df[[id_col, "sample_file"]].drop_duplicates(subset=[id_col]).copy()
    sub[id_col] = sub[id_col].astype(str)
    print(f"stimuli ใน csv: {len(sub)}")

    path_map = build_path_map(Path(args.images_dir))
    sub["resolved_file"] = sub["sample_file"].map(resolve_sample_file)
    sub["path"] = sub["resolved_file"].map(path_map.get)

    missing = sub[sub["path"].isna()]
    if len(missing):
        print(f"⚠ หารูปไม่เจอ {len(missing)} ตัว เช่น "
              f"{missing['resolved_file'].head(5).tolist()}")
        print("  → ตรวจ Dataset/sample/ และ build_path_map()/resolve_sample_file()")
        sub = sub[sub["path"].notna()]
    stim_ids = sub[id_col].tolist()
    paths = sub["path"].tolist()
    print(f"จะ extract: {len(stim_ids)} รูป")

    feats = []
    for i in tqdm(range(0, len(stim_ids), args.batch_size)):
        batch_paths = paths[i:i + args.batch_size]
        imgs = [Image.open(p).convert("RGB") for p in batch_paths]
        inputs = proc(images=imgs, return_tensors="pt").to(device)
        out = model.get_image_features(**inputs)
        emb = out.pooler_output if hasattr(out, "pooler_output") else out  # [B, 512]
        emb = emb / emb.norm(dim=-1, keepdim=True)          # L2-normalize
        feats.append(emb.cpu().numpy().astype(np.float32))

    features = np.concatenate(feats, axis=0)
    np.savez_compressed(args.out,
                        stimulus_ids=np.array(stim_ids),
                        features=features)
    print(f"บันทึก {features.shape} → {args.out}")


if __name__ == "__main__":
    main()
