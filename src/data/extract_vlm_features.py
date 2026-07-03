"""
ดึง VLM hidden features ตาม Ryu & Yanaka (2026, arXiv:2604.11374)
==================================================================
"What Do Vision-Language Models Encode for Personalized Image Aesthetics?"

Config ตามเปเปอร์ (Section 3):
  - Model    : Qwen3-VL (2B/4B/8B)   [default 4B — เปเปอร์รายงานผลเด่น]
  - Prompt   : "Assess the aesthetics of this image."
  - Pooling  : average pooling over tokens (ไม่ใช่ last-token)
  - Layer    : LT_15 = language decoder layer 15, text tokens (main result)
               เปเปอร์บอก optimal layer ต่างกันไปตาม attribute
  - Downstream: Ridge + StandardScaler (ทำแยกใน exp1_main.py)

กลยุทธ์เซฟ: forward รอบเดียว → เก็บ avg-pool ของ **ทุก layer** ทั้งสองแบบ
  LT = text tokens (หลังรูป)  |  LV = vision/image tokens
→ เอา npz ไป sweep เลือก layer ที่ดีสุดในเครื่องเราได้ ไม่ต้องรัน VLM ซ้ำ

output: <out>.npz มี keys
  stimulus_ids [N]           : str
  layers       [n_layers]    : int (index ของ hidden_states, 0=embeddings)
  LT           [N,n_layers,H]: float16  (text-token avg-pool)
  LV           [N,n_layers,H]: float16  (image-token avg-pool)

ติดตั้ง (บนเครื่องที่มี GPU):
  uv pip install "transformers>=4.57" accelerate torch torchvision pillow tqdm

วิธีใช้:
  python src/data/extract_vlm_features.py \
    --images_dir Dataset/sample \
    --ratings_csv Dataset/maked/ratings.csv \
    --out vlm_features.npz \
    --model Qwen/Qwen3-VL-4B-Instruct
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
PROMPT = "Assess the aesthetics of this image."


def build_path_map(images_dir: Path) -> dict:
    """map: ชื่อไฟล์เต็ม (รวมนามสกุล) → path — ค้น recursive, ข้าม __MACOSX"""
    m = {}
    for p in images_dir.rglob("*"):
        if "__MACOSX" in p.parts:
            continue
        if p.suffix.lower() in IMG_EXTS:
            m[p.name] = p
    return m


def resolve_sample_file(sample_file: str) -> str:
    """scenery: sample_file เป็น .mp4 แต่เฟรมตัวแทนถูกสกัดไว้เป็น .jpg ชื่อเดียวกัน"""
    if sample_file.lower().endswith(".mp4"):
        return sample_file[:-4] + ".jpg"
    return sample_file


def find_image_token_id(model, processor) -> int:
    """หา image_token_id จาก config (รองรับทั้ง flat และ nested text_config)"""
    for cfg in (model.config, getattr(model.config, "text_config", None)):
        tid = getattr(cfg, "image_token_id", None)
        if tid is not None:
            return int(tid)
    # fallback: จาก processor tokenizer
    tok = getattr(processor, "tokenizer", None)
    if tok is not None:
        for name in ("<|image_pad|>", "<image>"):
            tid = tok.convert_tokens_to_ids(name)
            if tid is not None and tid >= 0:
                return int(tid)
    raise RuntimeError("หา image_token_id ไม่เจอ — ตรวจ model/processor")


def disable_lm_head(model) -> bool:
    """แทน lm_head ด้วย Identity เพื่อข้าม matmul → vocab (~150k) ที่เราไม่ใช้

    เราเก็บ hidden_states ซึ่งอยู่ **ก่อน** lm_head อยู่แล้ว → ค่า feature ไม่เปลี่ยน
    แค่ตัดงานคำนวณ logits (ที่โยนทิ้งทุกครั้ง) ออก → เร็วขึ้น + ประหยัด VRAM

    คืน True ถ้าแทนสำเร็จ; ถ้าหา lm_head ไม่เจอคืน False (ไม่ทำอะไร รันปกติ)
    """
    for owner in (model, getattr(model, "model", None)):
        if owner is not None and isinstance(getattr(owner, "lm_head", None), torch.nn.Module):
            owner.lm_head = torch.nn.Identity()
            return True
    return False


class VLMInputDataset(Dataset):
    """โหลดรูป + preprocess (chat template/tokenize/normalize) บน CPU worker
    คืน (stimulus_id, BatchFeature) พร้อมป้อน GPU

    DataLoader จะให้ worker เตรียมรูปถัดๆไปไว้ล่วงหน้า **ระหว่างที่ GPU forward
    รูปปัจจุบัน** → GPU ไม่ต้องรอ disk I/O + decode + preprocess = util เต็มตลอด
    """

    def __init__(self, paths, stim_ids, model_id, prompt):
        self.paths = paths
        self.stim_ids = stim_ids
        self.model_id = model_id
        self.prompt = prompt
        self._proc = None  # lazy: สร้าง 1 ครั้งต่อ worker (ไม่ต้อง pickle ข้าม process)

    def _processor(self):
        if self._proc is None:
            from transformers import AutoProcessor
            self._proc = AutoProcessor.from_pretrained(self.model_id)
        return self._proc

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        proc = self._processor()
        img = Image.open(self.paths[i]).convert("RGB")
        msg = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": self.prompt}]}]
        text = proc.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[text], images=[img], return_tensors="pt")
        return self.stim_ids[i], inp


def _collate_single(batch):
    """batch_size=1 → คืน item เดียวตรงๆ ไม่ pad/stack (คง numerics เดิมเป๊ะ)"""
    return batch[0]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--ratings_csv", required=True)
    ap.add_argument("--out", default="vlm_features.npz")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--save_layers", default="all",
                    help='"all" หรือ list เช่น "10,12,15,18,20"')
    ap.add_argument("--workers", type=int, default=4,
                    help="จำนวน CPU worker prefetch รูป (0=ปิด prefetch, รันใน main)")
    ap.add_argument("--prefetch", type=int, default=4,
                    help="prefetch_factor ต่อ worker (buffer ยิ่งลึก GPU ยิ่งไม่หิว แต่กิน RAM)")
    ap.add_argument("--keep_lm_head", action="store_true",
                    help="เก็บ lm_head ไว้ คำนวณ logits→vocab ตามปกติ. "
                         "default=off คือแทน lm_head ด้วย Identity เพื่อข้าม logits ที่ไม่ใช้ "
                         "(ผลไม่เปลี่ยน เพราะเก็บ hidden_states ก่อน lm_head; เร็วขึ้น+ประหยัด VRAM)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    if device == "cpu":
        print("WARNING: ไม่พบ GPU — VLM บน CPU ช้ามาก")
    print(f"device={device}  model={args.model}  prompt={args.prompt!r}")

    from transformers import AutoModelForImageTextToText, AutoProcessor

    print("Loading model (download ครั้งแรกอาจนาน)...")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=dtype, device_map=device,
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model)
    img_token_id = find_image_token_id(model, processor)
    print(f"Model loaded. image_token_id={img_token_id}")

    if args.keep_lm_head:
        print("lm_head: เก็บไว้ตามปกติ (--keep_lm_head)")
    else:
        ok = disable_lm_head(model)
        print("lm_head: " + ("✓ แทนด้วย Identity แล้ว (ข้าม logits — default)"
                             if ok else "✗ หาไม่เจอ — รันปกติ"))

    # stimulus → path lookup (map ผ่าน sample_file, 1:1 กับ stimulus_id)
    df = pd.read_csv(args.ratings_csv)
    id_col = "stimulus_id" if "stimulus_id" in df.columns else "sample_id"
    sub = df[[id_col, "sample_file"]].drop_duplicates(subset=[id_col]).copy()
    sub[id_col] = sub[id_col].astype(str)
    path_map = build_path_map(Path(args.images_dir))
    sub["resolved"] = sub["sample_file"].map(resolve_sample_file)
    sub["path"] = sub["resolved"].map(path_map.get)
    miss = sub[sub["path"].isna()]
    if len(miss):
        print(f"WARNING: หารูปไม่เจอ {len(miss)} ตัว เช่น {miss['resolved'].head(3).tolist()}")
        sub = sub[sub["path"].notna()]
    stim_ids = sub[id_col].tolist()
    paths = sub["path"].tolist()
    print(f"จะ extract: {len(stim_ids)} รูป (ทีละรูป)")

    # เลือก layer ที่จะเก็บ (ยังไม่รู้ n_layers จนกว่าจะ forward รูปแรก)
    want_layers = None if args.save_layers.strip() == "all" \
        else [int(x) for x in args.save_layers.split(",")]

    # DataLoader = pipeline: worker เตรียมรูปล่วงหน้าใน buffer ระหว่าง GPU ยัง forward
    ds = VLMInputDataset(paths, stim_ids, args.model, args.prompt)
    loader = DataLoader(
        ds, batch_size=1, shuffle=False,          # คง order + numerics เดิม
        num_workers=args.workers,
        collate_fn=_collate_single,
        prefetch_factor=(args.prefetch if args.workers > 0 else None),
        persistent_workers=(args.workers > 0),
    )
    print(f"prefetch: workers={args.workers} prefetch_factor={args.prefetch} "
          f"(buffer ≈ {args.workers * args.prefetch} รูป)")

    LT_all, LV_all, stim_out = [], [], []
    layers_idx = None
    for stim_id, inp in tqdm(loader, total=len(ds)):
        inp = inp.to(device)                          # ย้าย tensors ที่ worker เตรียมไว้ → GPU
        out = model(**inp, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states                        # tuple len = n_layers+1

        if layers_idx is None:
            layers_idx = list(range(len(hs))) if want_layers is None \
                else [L for L in want_layers if 0 <= L < len(hs)]

        ids = inp["input_ids"][0]
        img_mask = ids == img_token_id
        txt_mask = ~img_mask
        # กันเคสไม่มี image token (ไม่ควรเกิด) → ใช้ทุก token เป็น text
        if img_mask.sum() == 0:
            img_mask = txt_mask

        lt_layers, lv_layers = [], []
        for L in layers_idx:
            h = hs[L][0].float()                     # [seq, H]
            lt_layers.append(h[txt_mask].mean(0).cpu().numpy())
            lv_layers.append(h[img_mask].mean(0).cpu().numpy())
        LT_all.append(np.stack(lt_layers))           # [n_layers, H]
        LV_all.append(np.stack(lv_layers))
        stim_out.append(stim_id)                      # order-safe (ตรงกับ LT/LV)

    LT = np.stack(LT_all).astype(np.float16)          # [N, n_layers, H]
    LV = np.stack(LV_all).astype(np.float16)
    np.savez_compressed(args.out,
                        stimulus_ids=np.array(stim_out),
                        layers=np.array(layers_idx),
                        LT=LT, LV=LV)
    size_gb = (LT.nbytes + LV.nbytes) / 1e9
    print(f"Saved {args.out}  LT{LT.shape} LV{LV.shape}  (~{size_gb:.2f} GB in RAM)")
    print(f"layers เก็บไว้: {layers_idx}")


if __name__ == "__main__":
    main()
