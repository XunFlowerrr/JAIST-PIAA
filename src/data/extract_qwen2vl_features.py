"""
ดึง Qwen2-VL visual features ของรูปทั้งหมดใน XPASS-Vis
========================================================
ใช้ vision encoder ของ Qwen2-VL-2B-Instruct
คืน mean-pooled patch features [N, 1536] บันทึกเป็น .npz เหมือน clip_features.npz

ทำไมต้อง Qwen2-VL?
  CLIP ViT-B/16 → 512-dim, general image-text pretraining
  Qwen2-VL-2B  → 1536-dim, web-scale vision-language pretraining
  → ทดสอบว่า richer features ช่วย Ridge PIAA regression ได้ไหม

ติดตั้ง (ใน XPASS-Simple/.venv):
  uv pip install transformers>=4.45 accelerate

วิธีใช้:
  python code/data/extract_qwen2vl_features.py \
    --images_dir Dataset/sample \
    --ratings_csv Dataset/maked/ratings.csv \
    --out qwen2vl_features.npz

  (ใช้ batch_size=4 เป็น default; ถ้า OOM ลด เป็น --batch_size 1)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# กัน UnicodeEncodeError / mojibake ตอนพิมพ์ไทยลง console ที่ไม่ใช่ UTF-8
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def build_path_map(images_dir: Path) -> dict:
    m = {}
    for p in images_dir.rglob("*"):
        if "__MACOSX" in p.parts:
            continue
        if p.suffix.lower() in IMG_EXTS:
            m[p.name] = p
    return m


def resolve_sample_file(sample_file: str) -> str:
    """scenery .mp4 → .jpg (pre-extracted frame)"""
    if sample_file.lower().endswith(".mp4"):
        return sample_file[:-4] + ".jpg"
    return sample_file


class Qwen2VisualDataset(Dataset):
    """โหลดรูป + image preprocessing (patchify/normalize) บน CPU worker
    คืน (stimulus_id, pixel_values, grid_thw) ต่อ 1 รูป

    visual encoder ใช้แค่ pixel_values + grid_thw (ไม่ต้องใช้ text/chat template)
    → เตรียมทีละรูปแล้ว concat ใน collate = ผลเท่ากับ processor(images=batch) เป๊ะ
    เพราะ image preprocessing เป็น per-image อิสระ

    ประโยชน์: worker เตรียมรูปถัดๆไปล่วงหน้าระหว่าง GPU ยัง forward → GPU ไม่หิว
    """

    def __init__(self, paths, stim_ids, model_id):
        self.paths = paths
        self.stim_ids = stim_ids
        self.model_id = model_id
        self._imgproc = None  # lazy: สร้าง 1 ครั้งต่อ worker

    def _image_processor(self):
        if self._imgproc is None:
            from transformers import AutoProcessor
            self._imgproc = AutoProcessor.from_pretrained(self.model_id).image_processor
        return self._imgproc

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        proc = self._image_processor()
        img = Image.open(self.paths[i]).convert("RGB")
        feat = proc(images=[img], return_tensors="pt")
        # pixel_values [P, D] (P = raw patches), image_grid_thw [1,3]
        return self.stim_ids[i], feat["pixel_values"], feat["image_grid_thw"][0]


def _collate_visual(batch):
    """รวมหลายรูปแบบเดียวกับที่ processor ทำ: concat patches, stack grid_thw"""
    stim_ids = [b[0] for b in batch]
    pixel_values = torch.cat([b[1] for b in batch], dim=0)   # [sum P_i, D]
    grid_thw = torch.stack([b[2] for b in batch], dim=0)     # [B, 3]
    return stim_ids, pixel_values, grid_thw


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--ratings_csv", required=True)
    ap.add_argument("--out", default="qwen2vl_features.npz")
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4,
                    help="จำนวน CPU worker prefetch รูป (0=ปิด prefetch, รันใน main)")
    ap.add_argument("--prefetch", type=int, default=4,
                    help="prefetch_factor ต่อ worker (buffer ยิ่งลึก GPU ยิ่งไม่หิว แต่กิน RAM)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"device={device}  dtype={dtype}  model={args.model}")

    from transformers import Qwen2VLForConditionalGeneration

    print("Loading model (may download ~5GB first time)...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=device,
    ).eval()
    # transformers 5.x: visual encoder ย้ายไปอยู่ใน model.model.visual
    # (processor ย้ายไปโหลดใน Qwen2VisualDataset worker แล้ว)
    visual_enc = model.model.visual
    print(f"Model loaded. Visual encoder: {type(visual_enc).__name__}")

    # Build stimulus → path lookup
    df = pd.read_csv(args.ratings_csv)
    id_col = "stimulus_id" if "stimulus_id" in df.columns else "sample_id"
    sub = df[[id_col, "sample_file"]].drop_duplicates(subset=[id_col]).copy()
    sub[id_col] = sub[id_col].astype(str)
    print(f"stimuli in csv: {len(sub)}")

    path_map = build_path_map(Path(args.images_dir))
    sub["resolved_file"] = sub["sample_file"].map(resolve_sample_file)
    sub["path"] = sub["resolved_file"].map(path_map.get)

    missing = sub[sub["path"].isna()]
    if len(missing):
        print(f"WARNING: {len(missing)} images not found, e.g. {missing['resolved_file'].head(3).tolist()}")
        sub = sub[sub["path"].notna()]

    stim_ids = sub[id_col].tolist()
    paths = sub["path"].tolist()
    print(f"Extracting features for {len(stim_ids)} images...")

    # DataLoader prefetch: worker เตรียม pixel_values ล่วงหน้า ระหว่าง GPU ยังคำนวณ
    ds = Qwen2VisualDataset(paths, stim_ids, args.model)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,   # คง order + numerics เดิม
        num_workers=args.workers,
        collate_fn=_collate_visual,
        prefetch_factor=(args.prefetch if args.workers > 0 else None),
        persistent_workers=(args.workers > 0),
    )
    n_batches = (len(ds) + args.batch_size - 1) // args.batch_size
    print(f"prefetch: workers={args.workers} prefetch_factor={args.prefetch} "
          f"batch_size={args.batch_size} (buffer ≈ {args.workers * args.prefetch} batch)")

    all_feats, stim_out = [], []
    for stim_ids_b, pixel_values, grid_thw in tqdm(loader, total=n_batches):
        pixel_values = pixel_values.to(device).to(dtype)
        grid_thw = grid_thw.to(device)

        # visual_enc() → BaseModelOutputWithPooling
        #   .pooler_output : [total_merged_tokens, 1536] (merged + projected ← ใช้อันนี้)
        out = visual_enc(pixel_values, grid_thw=grid_thw)
        merged = out.pooler_output  # [total_merged_tokens, 1536]

        # merged tokens ต่อ image = (T*H*W) / merge_size^2
        # หา merge_size^2 จาก ratio ของ raw_total vs merged_total
        raw_per_img = [int(g[0] * g[1] * g[2]) for g in grid_thw]
        raw_total = sum(raw_per_img)
        ratio = raw_total // merged.shape[0]   # = merge_size^2 (4 ถ้า merge_size=2)
        tokens_per_img = [r // ratio for r in raw_per_img]

        for split in torch.split(merged, tokens_per_img, dim=0):
            pooled = split.float().mean(dim=0)   # [1536]
            pooled = pooled / pooled.norm()       # L2-normalize
            all_feats.append(pooled.cpu().numpy())
        stim_out.extend(stim_ids_b)               # order-safe (ตรงกับ all_feats)

    features = np.stack(all_feats, axis=0).astype(np.float32)
    np.savez_compressed(args.out,
                        stimulus_ids=np.array(stim_out),
                        features=features)
    print(f"Saved {features.shape} -> {args.out}")


if __name__ == "__main__":
    main()
