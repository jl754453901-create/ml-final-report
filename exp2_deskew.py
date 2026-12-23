# -*- coding: utf-8 -*-
"""Own experiment: document deskew with FoCal-style Vary-Rank, layout energy (projection profile),
and coarse-to-fine continuous-angle search vs. fixed grids.
Pages: 30 pages rendered only from the three public paper PDFs (FoCal, FDRNet, DocTr).
"""
import json, os, numpy as np, fitz
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)

PAPERS = os.path.join(ROOT, "papers")
SRC = [
    (os.path.join(PAPERS, "FoCal_Test-Time_Canonicalization_ICML2025_arXiv2507.10375.pdf"), range(1, 12), "FoCal"),
    (os.path.join(PAPERS, "FDRNet_Fourier_Document_Restoration_CVPR2022.pdf"), range(0, 10), "FDRNet"),
    (os.path.join(PAPERS, "DocTr_Document_Image_Transformer_arXiv2110.12942.pdf"), range(0, 9), "DocTr"),
]

def load_pages():
    pages = []
    for path, idxs, lang in SRC:
        if not os.path.exists(path):
            print("skip missing", path)
            continue
        doc = fitz.open(path)
        for i in idxs:
            if i >= doc.page_count:
                continue
            pix = doc[i].get_pixmap(matrix=fitz.Matrix(1.0, 1.0), colorspace=fitz.csGRAY)
            im = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            pages.append((os.path.basename(path) + "#p%d" % (i + 1), lang, im))
    return pages

def energy(im_gray):
    """E = -Var(horizontal projection profile of ink). Higher score = sharper text-line structure."""
    a = 255.0 - np.asarray(im_gray, dtype=np.float32)
    rows = a.sum(axis=1)
    return float(((rows - rows.mean()) ** 2).mean())

def rot(im, ang):
    return im.rotate(ang, resample=Image.BILINEAR, expand=False, fillcolor=255)

def pick(im, cands):
    scores = [energy(rot(im, c)) for c in cands]
    return cands[int(np.argmax(scores))]

def wrap(a):
    return (a + 180) % 360 - 180

C8 = [0, 45, 90, 135, 180, 225, 270, 315]
C3 = [-45, 0, 45]
C15 = list(range(-45, 50, 15))          # 7 candidates, step 15 deg
FINE5 = list(range(-45, 50, 5))         # 19 candidates, step 5 deg
FINE25 = [x / 2 for x in range(-90, 95, 5)]  # 37 candidates, step 2.5 deg
REF5 = list(range(-20, 25, 5))          # local refine +-20 step 5  (for C3)
REF25 = [x / 2 for x in range(-15, 16, 5)]   # local refine +-7.5 step 2.5 (for C15)

def main(k_per_page=4):
    pages = load_pages()
    print("pages:", len(pages))
    if not pages:
        raise RuntimeError("papers/ 中未找到三篇公开论文 PDF，请先运行 python dl_assets.py")
    trials = []
    for name, lang, im in pages:
        for _ in range(k_per_page):
            theta = float(rng.uniform(-30, 30))
            inp = rot(im, theta)
            row = dict(page=name, lang=lang, theta=theta)
            # (a) paper's C8 candidate set + layout energy
            c = pick(inp, C8)
            row["c8"] = abs(wrap(theta + c))
            # (b) coarse 45-deg (3) -> local refine 5 deg
            c1 = pick(inp, C3); c2 = pick(rot(inp, c1), REF5)
            row["c3r5"] = abs(wrap(theta + c1 + c2))
            # (c) coarse 15-deg (7) -> local refine 2.5 deg (7)  [ours]
            c1 = pick(inp, C15); c2 = pick(rot(inp, c1), REF25)
            row["c15r25"] = abs(wrap(theta + c1 + c2))
            # (c2) coarse 15-deg top-3 -> local refine 2.5 deg each, take global best [ours+]
            sc = [(energy(rot(inp, c)), c) for c in C15]
            sc.sort(reverse=True)
            best = None
            for _, c1 in sc[:3]:
                base = rot(inp, c1)
                for c2 in REF25:
                    e = energy(rot(base, c2))
                    if best is None or e > best[0]:
                        best = (e, c1 + c2)
            row["c15top3"] = abs(wrap(theta + best[1]))
            # (d) fine grid 5 deg (19)
            c = pick(inp, FINE5)
            row["fine5"] = abs(wrap(theta + c))
            # (e) fine grid 2.5 deg (37)
            c = pick(inp, FINE25)
            row["fine25"] = abs(wrap(theta + c))
            trials.append(row)
        print("  done", name, flush=True)

    cands = dict(c8=8, c3r5=3 + 9, c15r25=7 + 7, c15top3=7 + 3 * 7, fine5=19, fine25=37)
    summary = {}
    for k, n in cands.items():
        e = np.array([t[k] for t in trials])
        summary[k] = dict(cand=n, mean=float(e.mean()), median=float(np.median(e)), max=float(e.max()),
                          succ_1p5=float((e <= 1.5).mean()), succ_2p5=float((e <= 2.5).mean()),
                          succ_5=float((e <= 5.0).mean()))
        print("%-8s" % k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in summary[k].items()})
    # by source paper
    by_source = {}
    for src_name in ("FoCal", "FDRNet", "DocTr"):
        sub = [t for t in trials if t["lang"] == src_name]
        by_source[src_name] = dict(n=len(sub), **{k: float(np.mean([t[k] for t in sub])) for k in ("c15top3", "c15r25", "fine5", "c3r5", "c8")})
    print(by_source)
    # failure rate of naive coarse-to-fine outside 1.5 deg
    naive_fail_1p5 = float(np.mean([t["c15r25"] > 1.5 for t in trials]))
    print("naive c15r25 fail>1.5:", naive_fail_1p5)
    out = dict(n_pages=len(pages), trials_per_page=k_per_page, n_trials=len(trials), summary=summary,
               by_source=by_source, naive_fail_1p5=naive_fail_1p5, trials=trials)
    with open(os.path.join(ROOT, "results_deskew.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("saved results_deskew.json")

if __name__ == "__main__":
    main()
