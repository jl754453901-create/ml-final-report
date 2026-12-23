# -*- coding: utf-8 -*-
"""Generate report figures from experiment result JSONs."""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = os.path.dirname(os.path.abspath(__file__))
EXP = ROOT
OUT = os.path.join(ROOT, "figs")
os.makedirs(OUT, exist_ok=True)

rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
rcParams["axes.unicode_minus"] = False
rcParams["font.size"] = 9

# ---------- Fig 1: C8 reproduction ----------
d = json.load(open(os.path.join(EXP, "results_c8.json"), encoding="utf-8"))
res = {r["name"]: r for r in d["results"]}
pa = d["per_angle"]
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.5), dpi=220)
a = ax[0]
names = ["无规范化", "TTA", "FoCal\n(α=β=1)", "FoCal\n(α=0,β=1)", "FoCal\n(α=1,β=0)", "Oracle"]
vals = [res["mean-max"]["acc_none"], res["mean-max"]["acc_tta"], res["mean-max"]["acc_focal"],
        res["max-only"]["acc_focal"], res["mean-only"]["acc_focal"], res["mean-max"]["acc_oracle"]]
cols = ["#9e9e9e", "#9e9e9e", "#1f5fa8", "#7fa7d1", "#7fa7d1", "#4a4a4a"]
bars = a.bar(range(len(names)), [v * 100 for v in vals], color=cols, width=0.62)
for b, v in zip(bars, vals):
    a.text(b.get_x() + b.get_width() / 2, v * 100 + 1.2, "%.1f" % (v * 100), ha="center", va="bottom", fontsize=8)
a.set_xticks(range(len(names)))
a.set_xticklabels(names, fontsize=7.8)
a.set_ylim(0, 100)
a.set_ylabel("准确率 / %")
a.set_title("(a) C8 旋转下的 CLIP 零样本分类准确率（N=500）", fontsize=9.5)
a.grid(axis="y", ls=":", lw=0.6, alpha=0.6)
a.set_axisbelow(True)

b = ax[1]
angs = [x["angle"] for x in pa]
b.plot(angs, [x["acc_none"] * 100 for x in pa], "o-", color="#9e9e9e", lw=1.4, ms=4, label="无规范化")
b.plot(angs, [x["acc_focal"] * 100 for x in pa], "s-", color="#1f5fa8", lw=1.6, ms=4, label="FoCal（α=β=1）")
b.plot(angs, [x["pose_acc"] * 100 for x in pa], "^--", color="#c0504d", lw=1.2, ms=4, label="FoCal 方向选对率")
b.set_xticks(angs)
b.set_xlabel("输入被旋转的角度 / (°)")
b.set_ylabel("准确率 / %")
b.set_ylim(0, 100)
b.set_title("(b) 按旋转角度分解", fontsize=9.5)
b.grid(ls=":", lw=0.6, alpha=0.6)
b.legend(fontsize=7.5, frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_c8.png"), bbox_inches="tight")
plt.close(fig)

# ---------- Fig 2: deskew experiment ----------
d2 = json.load(open(os.path.join(EXP, "results_deskew.json"), encoding="utf-8"))
s = d2["summary"]
order = ["c8", "c3r5", "c15r25", "fine5", "c15top3", "fine25"]
labels = {"c8": "C8（论文候选集）", "c3r5": "45°粗→5°精", "c15r25": "15°粗→2.5°精",
          "fine5": "细网格 5°", "c15top3": "15°粗top-3→2.5°精（本文）", "fine25": "细网格 2.5°"}
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=220)
for k in order:
    v = s[k]
    c = "#1f5fa8" if k == "c15top3" else ("#c0504d" if k == "c8" else "#6b6b6b")
    ms = 8 if k == "c15top3" else 6
    ax[0].scatter(v["cand"], v["mean"], s=ms ** 2 * 0.9, color=c, zorder=3)
    off_a = {"c8": (7, -3), "c3r5": (-6, -13), "c15r25": (6, 4), "fine5": (0, 9),
             "c15top3": (7, -4), "fine25": (-4, 9)}[k]
    ha_a = "right" if k in ("c3r5",) else ("center" if k == "fine5" else "left")
    ax[0].annotate(labels[k], (v["cand"], v["mean"]), textcoords="offset points",
                   xytext=off_a, ha=ha_a, fontsize=7.4, color="#222222")
    ax[1].scatter(v["cand"], v["succ_2p5"] * 100, s=ms ** 2 * 0.9, color=c, zorder=3)
    off_b = {"c8": (6, 5), "c3r5": (6, -13), "c15r25": (-7, -4), "fine5": (6, -13),
             "c15top3": (-10, 11), "fine25": (0, 10)}[k]
    ha_b = "right" if k in ("c15top3", "c15r25") else ("center" if k == "fine25" else "left")
    ax[1].annotate(labels[k], (v["cand"], v["succ_2p5"] * 100), textcoords="offset points",
                   xytext=off_b, ha=ha_b, fontsize=7.4, color="#222222")
ax[0].set_yscale("log")
ax[0].set_xlabel("候选数（能量评估次数）")
ax[0].set_ylabel("平均角度误差 / (°)，对数轴")
ax[0].set_title("(a) 精度—代价", fontsize=9.5)
ax[0].grid(ls=":", lw=0.6, alpha=0.6)
ax[0].set_xlim(4, 44)
ax[1].set_xlabel("候选数（能量评估次数）")
ax[1].set_ylabel("误差 ≤ 2.5° 的试验比例 / %")
ax[1].set_title("(b) 成功率", fontsize=9.5)
ax[1].set_ylim(-4, 112)
ax[1].grid(ls=":", lw=0.6, alpha=0.6)
ax[1].set_xlim(4, 44)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_deskew.png"), bbox_inches="tight")
plt.close(fig)

# ---------- Fig 3: energy curve example ----------
import fitz
from PIL import Image
sys_path = ROOT
import sys
sys.path.insert(0, sys_path)
import exp2_deskew as E

pages = E.load_pages()
name, lang, im = pages[1]  # FoCal paper page 3 (public paper only)
theta = 15.0
inp = E.rot(im, theta)
cands = list(range(-45, 50, 5))
sc = [E.energy(E.rot(inp, c)) / 1e6 for c in cands]
# timing of one energy evaluation
t0 = time.time()
for _ in range(50):
    E.energy(E.rot(inp, 7.5))
ms = (time.time() - t0) / 50 * 1000
print("energy eval time: %.1f ms" % ms)
fig, ax = plt.subplots(figsize=(6.2, 3.0), dpi=220)
ax.plot(cands, sc, "o-", color="#1f5fa8", lw=1.5, ms=4)
ax.axvline(-15, color="#c0504d", ls="--", lw=1.0)
ax.annotate("真值方向：c = -15°", (-15, max(sc) * 0.92), xytext=(-43, max(sc) * 0.8),
            fontsize=8, color="#c0504d", arrowprops=dict(arrowstyle="->", color="#c0504d", lw=0.8))
ax.set_xlabel("候选旋转角度 c / (°)")
ax.set_ylabel(r"投影轮廓能量 ($\times 10^6$)")
ax.grid(ls=":", lw=0.6, alpha=0.6)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_energy.png"), bbox_inches="tight")
plt.close(fig)

# extra: energy time
with open(os.path.join(EXP, "results_misc.json"), "w", encoding="utf-8") as f:
    json.dump(dict(energy_eval_ms=ms, example_page=name, theta=theta, cands=cands, energy_M=sc), f, ensure_ascii=False, indent=1)
print("figs saved:", os.listdir(OUT))
