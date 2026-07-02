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
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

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


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--ratings_csv", required=True)
    ap.add_argument("--out", default="qwen2vl_features.npz")
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--batch_size", type=int, default=4)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"device={device}  dtype={dtype}  model={args.model}")

    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

    print("Loading model (may download ~5GB first time)...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=device,
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model)
    # transformers 5.x: visual encoder ย้ายไปอยู่ใน model.model.visual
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

    all_feats = []
    for i in tqdm(range(0, len(stim_ids), args.batch_size)):
        batch_paths = paths[i:i + args.batch_size]
        imgs = [Image.open(p).convert("RGB") for p in batch_paths]

        # Build one simple message per image (image-only, no text needed)
        messages_batch = [
            [{"role": "user", "content": [{"type": "image", "image": img}]}]
            for img in imgs
        ]
        texts = [
            processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
            for msg in messages_batch
        ]

        # Processor returns pixel_values + image_grid_thw
        inputs = processor(
            text=texts,
            images=imgs,
            padding=True,
            return_tensors="pt",
        ).to(device)

        pixel_values = inputs["pixel_values"].to(dtype)
        grid_thw = inputs.get("image_grid_thw")

        # visual_enc() → BaseModelOutputWithPooling
        #   .last_hidden_state : [total_raw_patches, 1280]  (ViT output)
        #   .pooler_output     : [total_merged_tokens, 1536] (merged + projected ← ใช้อันนี้)
        out = visual_enc(pixel_values, grid_thw=grid_thw)
        merged = out.pooler_output  # [total_merged_tokens, 1536]

        # คำนวณจำนวน merged tokens ต่อ image จาก grid_thw
        # raw tokens per image = T*H*W, merged = raw / merge_size^2
        # หา merge_size^2 จาก ratio ของ raw_total vs merged_total
        if grid_thw is not None:
            raw_per_img = [int(g[0] * g[1] * g[2]) for g in grid_thw]
            raw_total = sum(raw_per_img)
            ratio = raw_total // merged.shape[0]   # = merge_size^2 (4 ถ้า merge_size=2)
            tokens_per_img = [r // ratio for r in raw_per_img]
        else:
            tokens_per_img = [merged.shape[0] // len(imgs)] * len(imgs)

        for split in torch.split(merged, tokens_per_img, dim=0):
            pooled = split.float().mean(dim=0)   # [1536]
            pooled = pooled / pooled.norm()       # L2-normalize
            all_feats.append(pooled.cpu().numpy())

    features = np.stack(all_feats, axis=0).astype(np.float32)
    np.savez_compressed(args.out,
                        stimulus_ids=np.array(stim_ids),
                        features=features)
    print(f"Saved {features.shape} -> {args.out}")


if __name__ == "__main__":
    main()
