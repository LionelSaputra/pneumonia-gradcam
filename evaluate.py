"""Evaluasi DenseNet121 dan ResNet50: klasifikasi (fokus recall) dan Grad-CAM terhadap kotak radiolog.

Keluaran: results/metrics.json, results/test_predictions.csv, models/app_model.pt
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from model import SIZE, gradcam, load_model
from train import DEVICE, predict

ROOT = Path(__file__).parent
TARGET_RECALL = 0.90
TAUS = np.round(np.arange(0.1, 1, 0.1), 1)
CAM_SIZES = (320, 384, 448)  # ukuran citra untuk Grad-CAM yang dicoba pada data validasi


def box_mask(boxes, size=SIZE):
    """Gabungan kotak [x, y, lebar, tinggi] berskala 1024 piksel menjadi satu mask boolean."""
    m, k = np.zeros((size, size), bool), size / 1024
    for x, y, w, h in boxes:
        m[round(y * k):round((y + h) * k), round(x * k):round((x + w) * k)] = True
    return m


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def localization(cam, mask):
    """[pointing game, IoU pada tiap ambang TAUS] untuk satu heatmap 0-1 dan satu mask kotak."""
    peak = np.unravel_index(cam.argmax(), cam.shape)
    return [float(mask[peak] and cam.max() > 0)] + [iou(cam >= t, mask) for t in TAUS]


def threshold_for_recall(y, p, target):
    """Ambang tertinggi yang masih mencapai recall target."""
    pos = np.sort(p[y == 1])
    return float(pos[int((1 - target) * len(pos))])


def classification(y, p, t):
    d = p >= t
    tp, fp, fn, tn = (int(v.sum()) for v in (d & (y == 1), d & (y == 0), ~d & (y == 1), ~d & (y == 0)))
    rec, prec = tp / (tp + fn), tp / max(tp + fp, 1)
    return dict(threshold=t, tp=tp, fp=fp, fn=fn, tn=tn, recall=rec, precision=prec, specificity=tn / (tn + fp),
                f1=2 * prec * rec / max(prec + rec, 1e-9), accuracy=(tp + tn) / len(y))


def reader_iou(readers):
    """IoU antar-radiolog pada citra yang ditandai opasitas oleh lebih dari satu pembaca."""
    out = []
    for reads in readers:
        masks = [box_mask([b for _, b in r if b]) for r in reads]
        out += [iou(a, b) for a, b in combinations([m for m in masks if m.any()], 2)]
    return dict(iou=float(np.mean(out)), pasangan=len(out))


def main():
    df = pd.read_csv(ROOT / "data/metadata.csv")
    images = np.load(ROOT / "data/images.npy", mmap_mode="r")
    boxes, y = df.boxes.map(json.loads), df.label.to_numpy()
    val, test = (np.flatnonzero(df.split == s) for s in ("val", "test"))
    vpos, tpos = val[y[val] == 1], test[y[test] == 1]
    train = np.random.default_rng(0).choice(np.flatnonzero(df.split == "train"), len(test), replace=False)  # cek overfitting
    mask = {i: box_mask(boxes[i]) for i in np.concatenate([vpos, tpos])}

    def cams(model, idx, size):
        for b in np.split(idx, range(32, len(idx), 32)):
            yield from gradcam(model, torch.from_numpy(images[b]).to(DEVICE).unsqueeze(1).float() / 255, size).cpu().numpy()

    def table(heatmaps, idx):
        return np.array([localization(c, mask[i]) for c, i in zip(heatmaps, idx)])

    def pixel_auprc(heatmaps):
        """Rata-rata AUPRC per citra antara heatmap dan kotak, ukuran yang dipakai Arun dkk. (2021)."""
        return float(np.mean([average_precision_score(mask[i].ravel(), c.ravel()) for c, i in zip(heatmaps, tpos)]))

    def best_tau(t):
        """Kolom ambang IoU terbaik pada data validasi."""
        return 1 + int(t[:, 1:].mean(0).argmax())

    runs, keep = [], {}
    for arch in ("densenet121", "resnet50"):
        model, ckpt = load_model(ROOT / f"models/{arch}.pt", DEVICE)
        pv, pt = predict(model, images, val), predict(model, images, test)
        trial = []
        for size in CAM_SIZES:
            v = table(cams(model, vpos, size), vpos)
            trial.append(dict(size=size, hit=v[:, 0].mean(), iou=v[:, best_tau(v)].mean(), k=best_tau(v)))
        pick = max(trial, key=lambda r: r["hit"])
        size, k = pick["size"], pick["k"]
        loc = table(cams(model, tpos, size), tpos)[:, [0, k]]
        t = threshold_for_recall(y[val], pv, TARGET_RECALL)
        runs.append(dict(arch=arch, epoch=ckpt["epoch"], cam_size=size, resolusi=trial, val_hit=pick["hit"], val_auprc=average_precision_score(y[val], pv),
                         auroc=roc_auc_score(y[test], pt), auprc=average_precision_score(y[test], pt),
                         auroc_latih=roc_auc_score(y[train], predict(model, images, train)), auroc_validasi=roc_auc_score(y[val], pv),
                         at_05=classification(y[test], pt, 0.5), at_recall=classification(y[test], pt, t),
                         tau=float(TAUS[k - 1]), hit=loc[:, 0].mean(), iou=loc[:, 1].mean(),
                         auprc_piksel=pixel_auprc(cams(model, tpos, size))))
        keep[arch] = pt, loc
        print(json.dumps(runs[-1], default=float), flush=True)

    # AUPRC validasi yang selisihnya < 0,005 dianggap setara; penentunya ketepatan heatmap pada data validasi
    top = max(r["val_auprc"] for r in runs)
    best = max((r for r in runs if r["val_auprc"] > top - 0.005), key=lambda r: r["val_hit"])
    t = best["at_recall"]["threshold"]
    out = df.iloc[test].drop(columns=["split", "sop_uid", "readers"])
    for r in runs:
        out["prob_" + r["arch"]] = keep[r["arch"]][0]
    out["prob"] = keep[best["arch"]][0]
    out["pred"] = (out.prob >= t).astype(int)
    for j, col in enumerate(("hit", "iou")):
        out.loc[tpos, col] = keep[best["arch"]][1][:, j]
    out.loc[tpos, "area"] = [mask[i].mean() for i in tpos]
    out.to_csv(ROOT / "results/test_predictions.csv", index_label="idx")  # idx = baris di images.npy

    # Pembanding tanpa melihat citra: peta rata-rata posisi kotak pada data latih.
    prior = np.mean([box_mask(b) for b in boxes[(df.split == "train") & (y == 1)]], 0)
    prior /= prior.max()
    k = best_tau(table((prior for _ in vpos), vpos))
    prior_loc = table((prior for _ in tpos), tpos)[:, [0, k]]

    out["umur"] = pd.cut(out.age.where(out.age <= 100), [0, 17, 39, 59, 100], labels=["<18", "18-39", "40-59", ">=60"])
    subgroup = []
    for col in ("view", "sex", "umur"):
        for g, d in out.groupby(col, observed=True):
            m = classification(d.label.to_numpy(), d.prob.to_numpy(), t)
            subgroup.append(dict(kolom=col, grup=g, n=len(d), prevalensi=d.label.mean(), auroc=roc_auc_score(d.label, d.prob),
                                 recall=m["recall"], specificity=m["specificity"]))
    pos = out[out.label == 1].assign(ukuran=lambda d: pd.qcut(d.area, 3, labels=["kecil", "sedang", "besar"]))
    detail = {c: pos.groupby(c, observed=True).agg(n=("hit", "size"), hit=("hit", "mean"), iou=("iou", "mean"),
                                                   recall=("pred", "mean"), area=("area", "mean")).reset_index().to_dict("records")
              for c in ("pred", "ukuran")}
    readers = df.readers.map(json.loads)
    multi, easy = out[readers[test].map(len) >= 3], out[out.cls != "No Lung Opacity / Not Normal"]
    result = dict(
        utama=best["arch"], target_recall=TARGET_RECALL, runs=runs, subgrup=subgroup, rincian=detail,
        prior=dict(hit=prior_loc[:, 0].mean(), iou=prior_loc[:, 1].mean(), auprc_piksel=pixel_auprc(prior for _ in tpos)), luas_kotak=pos.area.mean(),
        radiolog=reader_iou(readers),
        tiga_pembaca=dict(n=len(multi), auroc=roc_auc_score(multi.label, multi.prob), auprc=average_precision_score(multi.label, multi.prob)),
        auroc_vs_normal=roc_auc_score(easy.label, easy.prob), auroc_posisi_saja=roc_auc_score(out.label, out["view"] == "AP"),
        fpr_kelas=out[out.label == 0].groupby("cls").pred.mean().to_dict(),
        data=df.groupby(["split", "cls"]).size().unstack().to_dict("index"),
        pasien=df.groupby("split").patient.nunique().to_dict())
    (ROOT / "results/metrics.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")

    ckpt = torch.load(ROOT / f"models/{best['arch']}.pt", weights_only=True)
    torch.save(dict(ckpt, threshold=t, tau=best["tau"], cam_size=best["cam_size"]), ROOT / "models/app_model.pt")
    print("model utama:", best["arch"])


if __name__ == "__main__":
    main()
