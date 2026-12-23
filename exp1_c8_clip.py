# -*- coding: utf-8 -*-
"""FoCal partial reproduction (CPU, CLIP-only energy):
C8 rotation canonicalization on CIFAR-10 test subset.
Protocol follows FoCal Sec 3.3 / Table 5 (CLIP column):
  input is randomly rotated by a C8 rotation; candidates = 8 rotations;
  energy = alpha*mean(logits) - beta*max(logits); pick argmin; classify with CLIP zero-shot.
"""
import io, json, os, sys, time
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models", "clip-vit-b32-onnx")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
PROMPTS = ["a photo of a %s." % c for c in CLASSES]
C8 = [0, 45, 90, 135, 180, 225, 270, 315]
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
FILL = (123, 117, 104)

def load_tokenizer():
    tk = Tokenizer.from_file(os.path.join(MODELS, "tokenizer.json"))
    tk.enable_padding(pad_id=0, pad_token="<|endoftext|>", length=77)
    tk.enable_truncation(max_length=77)
    return tk

def text_inputs(tk):
    enc = tk.encode_batch(PROMPTS)
    ids = np.array([e.ids for e in enc], dtype=np.int64)
    mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
    return ids, mask

def prep(img32, angle):
    """upscale 32->224, rotate (expand), center crop 224, CLIP normalize"""
    im = img32.resize((224, 224), Image.BICUBIC)
    if angle % 360 != 0:
        im = im.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=FILL)
        w, h = im.size
        left, top = (w - 224) // 2, (h - 224) // 2
        im = im.crop((left, top, left + 224, top + 224))
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = (a - MEAN) / STD
    return np.transpose(a, (2, 0, 1))

def main(n_per_class=50, seed=0, batch=10):
    rng = np.random.default_rng(seed)
    t = pq.read_table(os.path.join(ROOT, "data", "cifar10_test.parquet")).to_pylist()
    by_cls = {c: [] for c in range(10)}
    for r in t:
        by_cls[r["label"]].append(r)
    items = []
    for c in range(10):
        idx = rng.choice(len(by_cls[c]), size=n_per_class, replace=False)
        for i in idx:
            items.append(by_cls[c][int(i)])
    N = len(items)
    r_true = rng.integers(0, 8, size=N)  # random C8 rotation applied to each input

    sess = ort.InferenceSession(os.path.join(MODELS, "model_quantized.onnx"), providers=["CPUExecutionProvider"])
    tk = load_tokenizer()
    tids, tmask = text_inputs(tk)

    logits = np.zeros((N, 8, 10), dtype=np.float32)
    t0 = time.time()
    for s in range(0, N, batch):
        e = min(N, s + batch)
        for k, ang in enumerate(C8):
            pv = np.stack([prep(Image.open(io.BytesIO(items[i]["img"]["bytes"])).convert("RGB"), ang) for i in range(s, e)])
            out = sess.run(["logits_per_image"], {"input_ids": tids, "attention_mask": tmask, "pixel_values": pv})[0]
            logits[s:e, k, :] = out
        if (s // batch) % 5 == 0:
            print("  batch %d/%d  elapsed %.0fs" % (s, N, time.time() - t0), flush=True)
    print("inference done in %.0fs" % (time.time() - t0), flush=True)

    y = np.array([it["label"] for it in items])
    # candidate k applied to already-rotated input -> final orientation (r_true + k) mod 8
    # index of candidate that restores upright: k* = (-r_true) mod 8
    def report(alpha, beta, name):
        # energy per candidate for each image under its rotated input
        # candidate k corresponds to absolute angle (r_true + k) % 8
        E = np.zeros((N, 8), dtype=np.float32)
        for k in range(8):
            abs_idx = (r_true + k) % 8
            lg = logits[np.arange(N), abs_idx, :]
            E[:, k] = alpha * lg.mean(1) - beta * lg.max(1)
        k_hat = E.argmin(1)
        pose_acc = float((k_hat == ((-r_true) % 8)).mean())
        # pose error: angular distance between chosen absolute orientation and upright(0)
        abs_chosen = (r_true + k_hat) % 8
        err = np.minimum(abs_chosen, 8 - abs_chosen) * 45.0
        # classification with chosen candidate
        pred_focal = logits[np.arange(N), abs_chosen, :].argmax(1)
        acc_focal = float((pred_focal == y).mean())
        # baselines
        abs_rot = r_true  # the rotated input
        pred_none = logits[np.arange(N), abs_rot, :].argmax(1)
        acc_none = float((pred_none == y).mean())
        probs = np.exp(logits - logits.max(2, keepdims=True)); probs /= probs.sum(2, keepdims=True)
        pred_tta = probs.mean(1).argmax(1)
        acc_tta = float((pred_tta == y).mean())
        pred_oracle = logits[:, 0, :].argmax(1)
        acc_oracle = float((pred_oracle == y).mean())
        res = dict(name=name, alpha=alpha, beta=beta, N=N, pose_acc=pose_acc, pose_err=float(err.mean()),
                   acc_none=acc_none, acc_tta=acc_tta, acc_focal=acc_focal, acc_oracle=acc_oracle)
        print(json.dumps(res, ensure_ascii=False))
        return res

    results = [report(1.0, 1.0, "mean-max"), report(0.0, 1.0, "max-only"), report(1.0, 0.0, "mean-only")]
    # per-angle accuracy curves (main setting mean-max)
    alpha, beta = 1.0, 1.0
    E = np.zeros((N, 8), dtype=np.float32)
    for k in range(8):
        lg = logits[np.arange(N), (r_true + k) % 8, :]
        E[:, k] = alpha * lg.mean(1) - beta * lg.max(1)
    k_hat = E.argmin(1)
    abs_chosen = (r_true + k_hat) % 8
    pred_focal = logits[np.arange(N), abs_chosen, :].argmax(1)
    pred_none = logits[np.arange(N), r_true, :].argmax(1)
    curve = []
    for a in range(8):
        m = r_true == a
        curve.append(dict(angle=C8[a], n=int(m.sum()),
                          acc_none=float((pred_none[m] == y[m]).mean()),
                          acc_focal=float((pred_focal[m] == y[m]).mean()),
                          pose_acc=float((k_hat[m] == ((-a) % 8)).mean())))
    out = dict(results=results, per_angle=curve, n_per_class=n_per_class, seed=seed)
    with open(os.path.join(ROOT, "results_c8.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved results_c8.json")

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    main(n_per_class=n)
