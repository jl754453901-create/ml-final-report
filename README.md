# 期末报告实验代码（FoCal 部分复现与文档歪斜矫正）

学号：2026286560239　姓名：贺欣龙


## 一、文件说明

| 文件 | 作用（对应报告位置） |
|---|---|
| `exp1_c8_clip.py` | 实验 1：CIFAR-10 上 C8 旋转的 FoCal（CLIP 能量）部分复现，含 TTA / 无规范化 / Oracle 对比（§4 表 2、图 1） |
| `exp2_deskew.py` | 实验 2：文档歪斜矫正的投影轮廓能量与候选策略对比（含 top-3 粗到精方法，§5 表 3、图 3） |
| `exp2b_diag.py` | 能量诊断实验：CLIP 方向提示 logits 与 RapidOCR 置信度在四个朝向上的表现（§5.2） |
| `make_figs.py` | 读取上述实验输出的 JSON，绘制报告图 1、图 2、图 3 到 `figs/` |
| `dl_assets.py` | 首次运行时下载实验所需的模型权重、CIFAR-10 测试集和三篇公开论文 PDF |
| `requirements.txt` | 本机实测可运行的 Python 依赖版本 |

## 二、运行步骤（在本目录下依次执行）

环境：Python 3.13（64 位）。首次运行先安装依赖并下载输入数据：

```bash
pip install -r requirements.txt
python dl_assets.py
```

`dl_assets.py` 完成后会在本目录自动生成 `models/`、`data/`、`papers/` 三个输入目录（无需手动创建）。随后依次运行实验与绘图：

```bash
python exp1_c8_clip.py
python exp2_deskew.py
python exp2b_diag.py
python make_figs.py
```

各脚本输出（均写入本目录）：
- `exp1_c8_clip.py`：默认每类抽 50 张（N=500）、随机种子 0，输出 `results_c8.json`，对应表 2（none 49.8% / TTA 71.2% / FoCal 79.6% / Oracle 85.6%，方向选对率 64.4%）。CPU 约 5 分钟；可用 `python exp1_c8_clip.py 5` 快速试跑。
- `exp2_deskew.py`：对三篇公开论文的 30 页做 120 次随机歪斜试验（种子 0），输出 `results_deskew.json`，对应表 3。CPU 约 2–3 分钟。
- `exp2b_diag.py`：输出 `results_diag.json`，对应 §5.2 的 logits 与 OCR 置信度数值。CPU 约 1 分钟。
- `make_figs.py`：生成 `figs/fig1_c8.png`、`figs/fig2_deskew.png`、`figs/fig3_energy.png` 与 `results_misc.json`。

## 三、核心算法代码位置

- FoCal CLIP 能量 $E = \alpha\cdot\mathrm{mean}(z) - \beta\cdot\mathrm{max}(z)$ 与 $\arg\min_t E$ 选视角：`exp1_c8_clip.py` 第 84–96 行；TTA 基线在第 101–103 行。
- 投影轮廓能量与保留 top-3 的粗到精候选搜索：`exp2_deskew.py` 第 34–37 行（`energy` 函数）与第 77–86 行。

## 四、模型与数据来源（`dl_assets.py` 自动下载）

- CLIP ViT-B/32 int8 ONNX：`Xenova/clip-vit-base-patch32`（Hugging Face，经 hf-mirror.com）。
- CIFAR-10 测试集：`uoft-cs/cifar10`（官方测试集 parquet）。
- 三篇公开论文 PDF：FoCal（arXiv:2507.10375）、FDRNet（CVPR 2022 OpenAccess）、DocTr（arXiv:2110.12942）。
