"""
ดึง VLM hidden representations (Qwen2-VL) แทน CLIP features
================================================================================
แนวคิด: Ryu & Yanaka (2026, arXiv:2604.11374) พบว่า hidden states จาก
vision-language model (VLM) ให้ feature ที่ดีกว่า CLIP สำหรับงาน PIAA
เพราะ VLM ถูกฝึกให้ "เข้าใจเนื้อหารูปเชิงแนวคิด" ไม่ใช่แค่จับคู่รูปกับ tag สั้นๆ

วิธีทำงาน:
  1. ป้อนรูป + prompt ง่ายๆ (เช่น "Describe this image.") เข้า Qwen2-VL
  2. ไม่รอให้มันตอบเป็นคำพูด — "แอบจับ" hidden state ของ token สุดท้าย
     ที่ออกจากชั้นกลางๆของ language model (ค่า default = ชั้นกลาง, ปรับได้)
  3. เก็บตัวเลขนั้นเป็น feature vector ของรูป (เหมือนที่ CLIP ทำ แต่มิติสูงกว่า)

output format เหมือน extract_clip_features.py เป๊ะ (.npz ที่มี stimulus_ids,
features) — เอาไปแทนที่ clip_features.npz ใน exp1_main.py ได้ทันที ไม่ต้องแก้
โค้ดส่วนอื่นเลย

ติดตั้ง (ใน .venv):
  uv pip install torch torchvision transformers accelerate pillow tqdm qwen-vl-utils

ใช้ GPU แนะนำ VRAM >= 16GB สำหรับ Qwen2-VL-7B
ถ้า VRAM น้อยกว่านี้ ลองรุ่น 2B: เปลี่ยน --model เป็น "Qwen/Qwen2-VL-2B-Instruct"

วิธีใช้:
  python extract_vlm_features.py --images_dir <โฟลเดอร์รูป> \
         --ratings_csv Dataset/maked/ratings.csv --out vlm_features.npz
"""

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_PROMPT = "Describe the emotional atmosphere of this image."
# ADAPT: ลองเปลี่ยน prompt ดูได้ — บาง paper ใช้ prompt ว่าง หรือใช้คำถามเกี่ยว
# กับ aesthetic ตรงๆ เช่น "How beautiful is this image and why?"


def build_path_map(images_dir: Path) -> dict[str, Path]:
    m = {}
    for p in images_dir.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            m[p.stem] = p
    return m


@torch.no_grad()
def get_hidden_feature(model, processor, image: Image.Image, prompt: str,
                       layer_idx: int, device: str) -> np.ndarray:
    """ป้อนรูป+prompt เข้าโมเดล แล้วดึง hidden state ของ token สุดท้าย
    จากชั้น layer_idx ของ language model ส่วนใน"""
    messages = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": prompt}],
    }]
    text = processor.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(device)

    out = model(**inputs, output_hidden_states=True, return_dict=True)
    # hidden_states คือ tuple ความยาว = จำนวนชั้น+1 (embedding layer + ทุก transformer layer)
    # แต่ละตัวมี shape [batch, seq_len, hidden_dim]
    hs = out.hidden_states[layer_idx]              # เลือกชั้นที่ต้องการ
    feat = hs[0, -1, :]                              # token สุดท้ายของ sequence
    return feat.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--ratings_csv", required=True)
    ap.add_argument("--out", default="vlm_features.npz")
    ap.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct",
                    help="ลอง Qwen/Qwen2-VL-2B-Instruct ถ้า VRAM ไม่พอ")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--layer_idx", type=int, default=-1,
                    help="-1 = ชั้นสุดท้าย, ลองค่ากลางๆเช่น 14 ถ้าอยากเทียบ")
    ap.add_argument("--max_new_pixels", type=int, default=512 * 512,
                    help="resize รูปก่อนป้อนเข้าโมเดล ลดถ้า VRAM ไม่พอ")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("⚠ ไม่พบ GPU — VLM นี้รันบน CPU จะช้ามาก แนะนำเช็ค CUDA ก่อน")
    print(f"device = {device}, model = {args.model}")

    print("กำลังโหลดโมเดล (อาจใช้เวลาสักพักครั้งแรก ดาวน์โหลด weights)...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map=device,
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model)

    df = pd.read_csv(args.ratings_csv)
    id_col = "stimulus_id" if "stimulus_id" in df.columns else "sample_id"  # ADAPT
    stim_ids = sorted(df[id_col].astype(str).unique())
    print(f"stimuli ใน csv: {len(stim_ids)}")

    path_map = build_path_map(Path(args.images_dir))
    missing = [s for s in stim_ids if s not in path_map]
    if missing:
        print(f"⚠ หารูปไม่เจอ {len(missing)} ตัว เช่น {missing[:5]}")
        stim_ids = [s for s in stim_ids if s in path_map]
    print(f"จะ extract: {len(stim_ids)} รูป (ทำทีละรูป — VLM ใหญ่กว่า CLIP มาก)")

    feats = []
    failed = []
    for sid in tqdm(stim_ids):
        try:
            img = Image.open(path_map[sid]).convert("RGB")
            # resize ถ้ารูปใหญ่เกิน เพื่อประหยัด VRAM/เวลา
            w, h = img.size
            if w * h > args.max_new_pixels:
                scale = (args.max_new_pixels / (w * h)) ** 0.5
                img = img.resize((int(w * scale), int(h * scale)))
            feat = get_hidden_feature(model, processor, img, args.prompt,
                                      args.layer_idx, device)
            feats.append(feat)
        except Exception as e:
            print(f"  ✗ {sid}: {e}")
            failed.append(sid)
            feats.append(np.zeros_like(feats[0]) if feats else None)

        if len(feats) % 200 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    if failed:
        print(f"⚠ ล้มเหลว {len(failed)} รูป (เติม zero-vector ไว้แทน): {failed[:10]}")

    features = np.stack(feats).astype(np.float32)
    np.savez_compressed(args.out, stimulus_ids=np.array(stim_ids),
                        features=features)
    print(f"บันทึก {features.shape} → {args.out}")
    print(f"feature dim = {features.shape[1]} "
         f"(เทียบ CLIP ViT-B/16 = 512 มิติ)")


if __name__ == "__main__":
    main()
