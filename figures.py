"""Gambar laporan dari results/ (jalankan setelah evaluate.py). Keluaran: results/figures/*.png"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.metrics import precision_recall_curve, roc_curve

from model import SIZE, gradcam, load_model

ROOT = Path(__file__).parent
OUT = ROOT / "results/figures"
COLOR = {"densenet121": "#257de0", "resnet50": "#f47230"}
LABEL = {"densenet121": "DenseNet121", "resnet50": "ResNet50"}
INK, MUTED, GRID, GRAY = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRAY, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
    "lines.solid_capstyle": "round", "legend.frameon": False, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def show(ax, img, boxes="[]", cam=None, title=""):
    rgb = np.repeat(np.asarray(img)[..., None] / 255, 3, 2)
    if cam is not None:
        w = 0.55 * cam[..., None]
        rgb = (1 - w) * rgb + w * plt.cm.jet(cam)[..., :3]
    ax.imshow(rgb.clip(0, 1))
    k = SIZE / 1024
    for x, y, w, h in json.loads(boxes):
        ax.add_patch(Rectangle((x * k, y * k), w * k, h * k, fill=False, ec="#39ff14", lw=1.6))
    ax.set_title(title, fontsize=8.5, fontweight="normal", loc="center")
    ax.axis("off")


def pipeline():
    steps = [("Data RSNA", "29.684 citra\n11.390 kotak"), ("Bagi data", "per pasien\n70 / 10 / 20%"),
             ("Praproses", "320×320 px\n+ augmentasi"), ("Latih CNN", "DenseNet121\nResNet50"),
             ("Pilih ambang", "recall ≥ 90%\ndi validasi"), ("Evaluasi", "klasifikasi +\nGrad-CAM"), ("Aplikasi", "Streamlit\n+ heatmap")]
    fig, ax = plt.subplots(figsize=(7.2, 1.25))
    for i, (head, body) in enumerate(steps):
        ax.add_patch(FancyBboxPatch((i * 1.2, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.08", fc="#cce3fd" if i in (3, 5) else "#f3f6fa", ec=GRAY, lw=0.8))
        ax.text(i * 1.2 + 0.5, 0.74, head, ha="center", va="center", fontsize=7.2, fontweight="bold")
        ax.text(i * 1.2 + 0.5, 0.32, body, ha="center", va="center", fontsize=6.6, color=MUTED, linespacing=1.35)
        if i:
            ax.annotate("", (i * 1.2 - 0.01, 0.5), (i * 1.2 - 0.19, 0.5), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
    ax.set(xlim=(-0.02, 8.22), ylim=(-0.03, 1.03))
    ax.axis("off")
    save(fig, "alur")


def training():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.45))
    for arch, c in COLOR.items():
        h = pd.read_csv(ROOT / f"results/history_{arch}.csv")
        a.plot(h.epoch, h.train_loss, color=c, label=f"{LABEL[arch]}, latih")
        a.plot(h.epoch, h.val_loss, color=c, ls=(0, (2, 1.6)), label=f"{LABEL[arch]}, validasi")
        b.plot(h.epoch, h.val_auprc, color=c, label=LABEL[arch])
        i = h.val_auprc.idxmax()
        b.plot(h.epoch[i], h.val_auprc[i], "o", ms=8, color=c, mec="white", mew=1.5)
    a.set(title="Loss", xlabel="Epoch")
    b.set(title="AUPRC validasi (titik = epoch terpilih)", xlabel="Epoch")
    a.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.36))
    b.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.36))
    fig.tight_layout()
    save(fig, "pelatihan")


def curves(m, t):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3))
    for r in m["runs"]:
        c, p = COLOR[r["arch"]], t["prob_" + r["arch"]]
        fpr, tpr, _ = roc_curve(t.label, p)
        prec, rec, _ = precision_recall_curve(t.label, p)
        a.plot(fpr, tpr, color=c, label=f"{LABEL[r['arch']]} (AUROC {r['auroc']:.3f})".replace(".", ","))
        b.plot(rec[:-1], prec[:-1], color=c, label=f"{LABEL[r['arch']]} (AUPRC {r['auprc']:.3f})".replace(".", ","))
        for key, mk in (("at_05", "s"), ("at_recall", "o")):
            q = r[key]
            a.plot(1 - q["specificity"], q["recall"], mk, ms=8, color=c, mec="white", mew=1.5)
            b.plot(q["recall"], q["precision"], mk, ms=8, color=c, mec="white", mew=1.5)
    a.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls=(0, (6, 4)))
    b.axhline(t.label.mean(), color=MUTED, lw=1.2, ls=(0, (6, 4)))
    b.text(0.01, t.label.mean() + 0.02, "tebakan acak", fontsize=7.5, color=MUTED)
    a.set(title="Kurva ROC", xlabel="1 − spesifisitas", ylabel="Recall", xlim=(0, 1), ylim=(0, 1.01))
    b.set(title="Kurva precision–recall", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
    a.legend(fontsize=7.5, loc="lower right")
    b.legend(fontsize=7.5, loc="upper right")
    fig.text(0.5, -0.03, "■ ambang 0,5     ● ambang recall 90%", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, "roc_pr")


def localization(m):
    names = [LABEL[r["arch"]] for r in m["runs"]] + ["Posisi rata-rata\n(tanpa melihat citra)"]
    colors = [COLOR[r["arch"]] for r in m["runs"]] + [GRAY]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.9))
    for ax, key, title in zip(axes, ("hit", "iou"), ("Pointing game: puncak heatmap di dalam kotak", "IoU heatmap dengan kotak")):
        v = [r[key] for r in m["runs"]] + [m["prior"][key]]
        ax.barh(names, v, height=0.5, color=colors)
        for i, x in enumerate(v):
            ax.text(x - 0.012, i, (f"{x:.0%}" if key == "hit" else f"{x:.2f}").replace(".", ","), va="center", ha="right",
                    fontweight="bold", color=INK if i == len(v) - 1 else "white")
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 1 if key == "hit" else 0.85)
        ax.tick_params(axis="y", length=0)
    axes[0].xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    h = m["radiolog"]["iou"]
    axes[1].axvline(h, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    axes[1].text(h + 0.012, 0.5, f"antar-radiolog {h:.2f}".replace(".", ","), fontsize=7.5, color=MUTED, va="center")
    axes[1].set_yticklabels([])
    fig.tight_layout()
    save(fig, "lokalisasi")


def examples(m, t):
    """Empat kasus dipilih dengan aturan tetap, bukan dipilih manual."""
    images = np.load(ROOT / "data/images.npy", mmap_mode="r")
    model, ckpt = load_model(ROOT / "models/app_model.pt")
    tp, fn = t[(t.label == 1) & (t.pred == 1)], t[(t.label == 1) & (t.pred == 0)]
    fp = t[(t.label == 0) & (t.pred == 1)]
    near = lambda d, col, q: d.index[(d[col] - d[col].quantile(q)).abs().argmin()]
    picks = [("Terdeteksi, lokasi tepat", near(tp[tp.hit == 1], "iou", 0.75)), ("Terdeteksi, lokasi meleset", near(tp[tp.hit == 0], "prob", 0.75)),
             ("Terlewat (false negative)", near(fn, "prob", 0.5)), ("Alarm palsu (false positive)", near(fp, "prob", 0.75))]
    fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.9))
    for j, (title, i) in enumerate(picks):
        img = np.array(images[i])
        cam = gradcam(model, torch.from_numpy(img)[None, None].float() / 255, ckpt["cam_size"])
        show(ax[0, j], img, t.boxes[i], title=title)
        show(ax[1, j], img, t.boxes[i], cam[0].numpy(), f"skor {t.prob[i]:.2f}".replace(".", ","))
    fig.tight_layout(pad=0.4, h_pad=1.4)
    save(fig, "contoh_gradcam")


def dataset():
    df, images = pd.read_csv(ROOT / "data/metadata.csv"), np.load(ROOT / "data/images.npy", mmap_mode="r")
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.05))
    rows = [("Lung Opacity", 1, "Lung Opacity (satu sisi)"), ("Lung Opacity", 2, "Lung Opacity (dua sisi)"),
            ("No Lung Opacity / Not Normal", 0, "Tidak normal, bukan pneumonia"), ("Normal", 0, "Normal")]
    n = df.boxes.map(lambda b: len(json.loads(b)))
    for a, (cls, k, title) in zip(ax, rows):
        i = df[(df.cls == cls) & (n == k) & (df.split == "train") & (df["view"] == "PA")].sample(1, random_state=3).index[0]
        show(a, images[i], df.boxes[i], title=title)
    fig.tight_layout(pad=0.4)
    save(fig, "dataset")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    table = pd.read_csv(ROOT / "results/test_predictions.csv", index_col="idx")
    pipeline()
    dataset()
    training()
    curves(metrics, table)
    localization(metrics)
    examples(metrics, table)
