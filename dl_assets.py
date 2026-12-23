# -*- coding: utf-8 -*-
"""Download all input assets for the FoCal reproduction & deskew experiments into this folder.
Resumable: skips files that already have their full size.
  models/clip-vit-b32-onnx/ : CLIP ViT-B/32 int8 ONNX + tokenizer (Xenova/clip-vit-base-patch32)
  data/cifar10_test.parquet : CIFAR-10 test set parquet (uoft-cs/cifar10)
  papers/                   : three public paper PDFs used by exp2_deskew.py and exp2b_diag.py
"""
import os, time, urllib.request, urllib.error, ssl

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models", "clip-vit-b32-onnx")
DATA = os.path.join(ROOT, "data")
PAPERS = os.path.join(ROOT, "papers")
for d in (MODELS, DATA, PAPERS):
    os.makedirs(d, exist_ok=True)

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

BASE_M = "https://hf-mirror.com/Xenova/clip-vit-base-patch32/resolve/main/"
BASE_D = "https://hf-mirror.com/datasets/uoft-cs/cifar10/resolve/main/"

JOBS = [
    (BASE_M + "onnx/model_quantized.onnx", os.path.join(MODELS, "model_quantized.onnx"), 153695702),
    (BASE_M + "tokenizer.json", os.path.join(MODELS, "tokenizer.json"), 2224119),
    (BASE_M + "vocab.json", os.path.join(MODELS, "vocab.json"), 862328),
    (BASE_M + "merges.txt", os.path.join(MODELS, "merges.txt"), 524619),
    (BASE_M + "config.json", os.path.join(MODELS, "config.json"), 4524),
    (BASE_M + "preprocessor_config.json", os.path.join(MODELS, "preprocessor_config.json"), 520),
    (BASE_D + "plain_text/test-00000-of-00001.parquet", os.path.join(DATA, "cifar10_test.parquet"), 23940850),
    ("https://arxiv.org/pdf/2507.10375",
     os.path.join(PAPERS, "FoCal_Test-Time_Canonicalization_ICML2025_arXiv2507.10375.pdf"), 13887382),
    ("https://openaccess.thecvf.com/content/CVPR2022/papers/Xue_Fourier_Document_Restoration_for_Robust_Document_Dewarping_and_Recognition_CVPR_2022_paper.pdf",
     os.path.join(PAPERS, "FDRNet_Fourier_Document_Restoration_CVPR2022.pdf"), 2512043),
    ("https://arxiv.org/pdf/2110.12942",
     os.path.join(PAPERS, "DocTr_Document_Image_Transformer_arXiv2110.12942.pdf"), 11565124),
]


def head_size(url):
    try:
        r = urllib.request.Request(url, headers={"User-Agent": UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(r, timeout=40, context=CTX) as f:
            cr = f.headers.get("Content-Range")
            if cr and "/" in cr:
                return int(cr.split("/")[-1])
    except Exception:
        pass
    return None


def download(url, dest, expected=None):
    if expected is None:
        expected = head_size(url)
    name = os.path.basename(dest)
    fails = 0
    while True:
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if expected and have >= expected:
            print("DONE %s %d bytes" % (name, have), flush=True)
            return True
        headers = {"User-Agent": UA}
        if have > 0:
            headers["Range"] = "bytes=%d-" % have
        try:
            r = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(r, timeout=60, context=CTX) as f:
                if have == 0 and f.status == 200:
                    cl = f.headers.get("Content-Length")
                    if cl:
                        expected = int(cl)
                last = time.time()
                with open(dest, "ab") as o:
                    while True:
                        chunk = f.read(65536)
                        if not chunk:
                            break
                        o.write(chunk)
                        have += len(chunk)
                        if time.time() - last > 20:
                            last = time.time()
                            if expected:
                                print("  %s %d/%d KB (%.1f%%)" % (name, have // 1024, expected // 1024, 100.0 * have / expected), flush=True)
                            else:
                                print("  %s %d KB" % (name, have // 1024), flush=True)
            if expected is None:
                expected = os.path.getsize(dest)
            fails = 0
        except urllib.error.HTTPError as e:
            if e.code in (429, 503, 502, 504):
                fails += 1
                wait = min(90, 15 * fails)
                print("  HTTP %d on %s, sleep %ds" % (e.code, name, wait), flush=True)
                time.sleep(wait)
            else:
                print("  HTTP %d on %s, sleep 10s" % (e.code, name), flush=True)
                time.sleep(10)
                fails += 1
        except Exception as e:
            fails += 1
            print("  ERR %r on %s, sleep 8s" % (e, name), flush=True)
            time.sleep(8)
        if fails > 60:
            print("GIVE UP %s" % name, flush=True)
            return False


if __name__ == "__main__":
    all_ok = True
    for url, dest, exp in JOBS:
        print("START", os.path.basename(dest), flush=True)
        ok = download(url, dest, exp)
        all_ok = all_ok and ok
        if not ok:
            print("FAILED", dest, flush=True)
    print("ALL DONE" if all_ok else "SOME FAILED", flush=True)
    raise SystemExit(0 if all_ok else 1)
