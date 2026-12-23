# -*- coding: utf-8 -*-
"""Diagnostic on 3 public paper pages (FoCal p4, FDRNet p3, DocTr p4):
CLIP direction prompts and RapidOCR confidence at 0/90/180/270 deg.
Saves results_diag.json.
"""
import json, os
import numpy as np
import onnxruntime as ort
import fitz
from PIL import Image
from tokenizers import Tokenizer
from rapidocr_onnxruntime import RapidOCR

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models", "clip-vit-b32-onnx")
DESK = os.path.join(ROOT, "papers")

PAGES = [
    ("FoCal p4", os.path.join(DESK, "FoCal_Test-Time_Canonicalization_ICML2025_arXiv2507.10375.pdf"), 3),
    ("FDRNet p3", os.path.join(DESK, "FDRNet_Fourier_Document_Restoration_CVPR2022.pdf"), 2),
    ("DocTr p4", os.path.join(DESK, "DocTr_Document_Image_Transformer_arXiv2110.12942.pdf"), 3),
]
ANGLES = [0, 90, 180, 270]

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def prep(im):
    w, h = im.size
    s = 224 / min(w, h)
    im = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
    w, h = im.size
    l, t = (w - 224) // 2, (h - 224) // 2
    im = im.crop((l, t, l + 224, t + 224))
    a = np.asarray(im, dtype=np.float32) / 255.0
    return np.transpose((a - MEAN) / STD, (2, 0, 1))


def main():
    tk = Tokenizer.from_file(os.path.join(MODELS, "tokenizer.json"))
    tk.enable_padding(pad_id=0, pad_token="<|endoftext|>", length=77)
    tk.enable_truncation(77)
    prompts = [
        "an upright document page with text",
        "an upside-down document page with text",
        "a document page rotated 90 degrees clockwise",
        "a document page rotated 90 degrees counterclockwise",
    ]
    enc = tk.encode_batch(prompts)
    ids = np.array([e.ids for e in enc], dtype=np.int64)
    mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
    sess = ort.InferenceSession(os.path.join(MODELS, "model_quantized.onnx"), providers=["CPUExecutionProvider"])
    ocr = RapidOCR(use_cls=False)

    for _, path, _ in PAGES:
        if not os.path.exists(path):
            raise RuntimeError("未找到论文 PDF，请先运行 python dl_assets.py: " + path)
    out = []
    for tag, path, pidx in PAGES:
        doc = fitz.open(path)
        pix = doc[pidx].get_pixmap(matrix=fitz.Matrix(1.0, 1.0))
        doc.close()
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        pv = np.stack([prep(img.rotate(-a, expand=True)) for a in ANGLES])
        logits = sess.run(["logits_per_image"], {"input_ids": ids, "attention_mask": mask, "pixel_values": pv})[0]
        max_spread = float(np.max(logits.max(axis=1) - logits.min(axis=1)))
        confs = []
        for a in ANGLES:
            res, _ = ocr(np.array(img.rotate(-a, expand=True)))
            sc = [float(r[2]) for r in res] if res else []
            confs.append(round(float(np.mean(sc)), 3) if sc else 0.0)
        row = dict(page=tag, clip_min=float(logits.min()), clip_max=float(logits.max()),
                   clip_max_row_spread=max_spread, clip_logits=np.round(logits, 2).tolist(),
                   ocr_mean_conf=confs)
        out.append(row)
        print(tag, "CLIP range %.1f-%.1f max_spread %.2f | OCR conf %s" % (
            row["clip_min"], row["clip_max"], max_spread, confs), flush=True)

    with open(os.path.join(ROOT, "results_diag.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved results_diag.json")


if __name__ == "__main__":
    main()
