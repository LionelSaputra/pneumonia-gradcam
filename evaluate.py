"""Evaluasi DenseNet121, ResNet50, dan EfficientNet-B0: klasifikasi (fokus recall) dan Grad-CAM / Grad-CAM++ terhadap kotak radiolog.

Keluaran: results/metrics.json, results/test_predictions.csv, models/app_<arsitektur>.pt (satu per model, untuk aplikasi)
"""
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from model import SIZE, gradcam, load_model
from train import DEVICE, predict

ROOT = Path(__file__).parent
TARGET_RECALL = 0.90
TAUS = np.round(np.arange(0.1, 1, 0.1), 1)
CAM_SIZES = (320, 384, 448)  # ukuran citra untuk Grad-CAM yang dicoba pada data validasi
N_BOOT = 1000
ARCHS = ("densenet121", "resnet50", "efficientnet_b0")
BASELINE = "resnet50"  # CNN pembanding standar; model lain diukur selisihnya terhadap model ini
ABLATION = ("densenet121_scratch",)  # dilatih tanpa bobot ImageNet; hanya pembanding, tidak ikut dipilih sebagai model utama


def box_mask(boxes, size=SIZE):
    """Gabungan kotak [x, y, lebar, tinggi] berskala 1024 piksel menjadi satu mask boolean."""
    m, k = np.zeros((size, size), bool), size / 1024
    for x, y, w, h in boxes:
        m[round(y * k):round((y + h) * k), round(x * k):round((x + w) * k)] = True
    return m


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def localization(cam, mask):
    """[pointing game, energy ratio, IoU pada tiap ambang TAUS] untuk satu heatmap 0-1 dan satu mask kotak."""
    peak = np.unravel_index(cam.argmax(), cam.shape)
    energy = float((cam * mask).sum() / cam.sum()) if cam.sum() > 0 else 0.0  # porsi "panas" yang jatuh di dalam kotak
    return [float(mask[peak] and cam.max() > 0), energy] + [iou(cam >= t, mask) for t in TAUS]


def threshold_for_recall(y, p, target):
    """Ambang tertinggi yang masih mencapai recall target."""
    pos = np.sort(p[y == 1])
    return float(pos[int(round((1 - target) * len(pos), 9))])  # round: 1 - 0,9 = 0,0999... di floating point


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


def bootstrap(patients, stat, n=N_BOOT, seed=0):
    """Interval kepercayaan 95%: pasien diambil ulang secara acak, karena satu pasien bisa punya beberapa X-ray."""
    groups = list(pd.Series(patients).reset_index(drop=True).groupby(pd.Series(patients).to_numpy()).indices.values())
    rng = np.random.default_rng(seed)
    vals = [stat(np.concatenate([groups[k] for k in rng.integers(len(groups), size=len(groups))])) for _ in range(n)]
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def mcnemar(a, b):
    """Uji McNemar eksak: hanya citra yang hasil kena/melesetnya berbeda antara dua heatmap yang dihitung."""
    only_a, only_b = int((a > b).sum()), int((a < b).sum())
    return dict(hanya_a=only_a, hanya_b=only_b, p=float(binomtest(only_a, only_a + only_b).pvalue))


def cpu_seconds(model, cam_size, n=30):
    """Median waktu skor + Grad-CAM untuk satu X-ray pada CPU, dengan ukuran CAM yang dipakai aplikasi."""
    import model as net  # fungsi asli, bukan versi yang mungkin dibungkus untuk evaluasi berkelompok
    model, x, times = model.cpu(), torch.rand(1, 1, SIZE, SIZE), []
    for _ in range(n + 2):
        t0 = time.perf_counter()
        with torch.no_grad():
            model(x)
        net.gradcam(model, x, cam_size)
        times.append(time.perf_counter() - t0)
    return float(np.median(times[2:]))


def metadata_features(df, median_age):
    """Arah foto, jenis kelamin, dan umur: petunjuk yang tersedia tanpa melihat citra."""
    age = df.age.where(df.age <= 100).fillna(median_age) / 100  # umur > 100 tahun dianggap salah ketik
    return np.column_stack([df["view"] == "AP", df.sex == "M", age]).astype(float)


def main():
    df = pd.read_csv(ROOT / "data/metadata.csv")
    images = np.load(ROOT / "data/images.npy", mmap_mode="r")
    boxes, y = df.boxes.map(json.loads), df.label.to_numpy()
    val, test = (np.flatnonzero(df.split == s) for s in ("val", "test"))
    vpos, tpos = val[y[val] == 1], test[y[test] == 1]
    train_rows = np.flatnonzero(df.split == "train")
    train = np.random.default_rng(0).choice(train_rows, len(test), replace=False)  # cek overfitting
    mask = {i: box_mask(boxes[i]) for i in np.concatenate([vpos, tpos])}

    def cams(model, idx, size, plus=False):
        for b in np.split(idx, range(32, len(idx), 32)):
            yield from gradcam(model, torch.from_numpy(images[b]).to(DEVICE).unsqueeze(1).float() / 255, size, plus).cpu().numpy()

    def table(heatmaps, idx):
        return np.array([localization(c, mask[i]) for c, i in zip(heatmaps, idx)])

    def pixel_auprc(heatmaps):
        """Rata-rata AUPRC per citra antara heatmap dan kotak, ukuran yang dipakai Arun dkk. (2021)."""
        return float(np.mean([average_precision_score(mask[i].ravel(), c.ravel()) for c, i in zip(heatmaps, tpos)]))

    def best_tau(t):
        """Kolom ambang IoU terbaik pada data validasi."""
        return 2 + int(t[:, 2:].mean(0).argmax())

    runs, keep = [], {}
    for arch in ARCHS + tuple(a for a in ABLATION if (ROOT / f"models/{a}.pt").exists()):
        model, ckpt = load_model(ROOT / f"models/{arch}.pt", DEVICE)
        pv, pt = predict(model, images, val), predict(model, images, test)
        trial = []
        for size in CAM_SIZES:
            v = table(cams(model, vpos, size), vpos)
            trial.append(dict(size=size, hit=v[:, 0].mean(), iou=v[:, best_tau(v)].mean(), k=best_tau(v)))
        pick = max(trial, key=lambda r: r["hit"])
        size, k = pick["size"], pick["k"]
        loc = table(cams(model, tpos, size), tpos)[:, [0, 1, k]]
        k_pp = best_tau(table(cams(model, vpos, size, True), vpos))  # Grad-CAM++: ukuran sama, ambang IoU dari validasi
        loc_pp = table(cams(model, tpos, size, True), tpos)[:, [0, 1, k_pp]]
        t = threshold_for_recall(y[val], pv, TARGET_RECALL)
        runs.append(dict(arch=arch, epoch=ckpt["epoch"], cam_size=size, resolusi=trial, val_hit=pick["hit"], val_auprc=average_precision_score(y[val], pv),
                         auroc=roc_auc_score(y[test], pt), auprc=average_precision_score(y[test], pt),
                         auroc_latih=roc_auc_score(y[train], predict(model, images, train)), auroc_validasi=roc_auc_score(y[val], pv),
                         at_05=classification(y[test], pt, 0.5), at_recall=classification(y[test], pt, t),
                         tau=float(TAUS[k - 2]), hit=loc[:, 0].mean(), energi=loc[:, 1].mean(), iou=loc[:, 2].mean(),
                         auprc_piksel=pixel_auprc(cams(model, tpos, size)),
                         plus=dict(tau=float(TAUS[k_pp - 2]), hit=loc_pp[:, 0].mean(), energi=loc_pp[:, 1].mean(), iou=loc_pp[:, 2].mean())))
        runs[-1].update(param_juta=sum(p.numel() for p in model.parameters()) / 1e6, detik_cpu=cpu_seconds(model, size))
        keep[arch] = pt, loc, loc_pp
        print(json.dumps(runs[-1], default=float), flush=True)

    ablation = [r for r in runs if r["arch"] in ABLATION]
    runs = [r for r in runs if r["arch"] in ARCHS]
    # AUPRC validasi yang selisihnya < 0,005 dianggap setara; penentunya ketepatan heatmap pada data validasi
    top = max(r["val_auprc"] for r in runs)
    best = max((r for r in runs if r["val_auprc"] > top - 0.005), key=lambda r: r["val_hit"])
    t = best["at_recall"]["threshold"]
    out = df.iloc[test].drop(columns=["split", "sop_uid", "readers"])
    for r in runs + ablation:
        out["prob_" + r["arch"]] = keep[r["arch"]][0]
    out["prob"] = keep[best["arch"]][0]
    out["pred"] = (out.prob >= t).astype(int)
    out["n_kotak"] = boxes[test].map(len).to_numpy()
    for j, col in enumerate(("hit", "energi", "iou")):
        out.loc[tpos, col] = keep[best["arch"]][1][:, j]
        out.loc[tpos, col + "_pp"] = keep[best["arch"]][2][:, j]
    out.loc[tpos, "area"] = [mask[i].mean() for i in tpos]
    out.to_csv(ROOT / "results/test_predictions.csv", index_label="idx")  # idx = baris di images.npy

    # Pembanding tanpa melihat citra: peta rata-rata posisi kotak pada data latih, dan heatmap rata
    prior = np.mean([box_mask(b) for b in boxes[(df.split == "train") & (y == 1)]], 0)
    prior /= prior.max()
    k = best_tau(table((prior for _ in vpos), vpos))
    prior_loc = table((prior for _ in tpos), tpos)[:, [0, 1, k]]
    area = out.loc[tpos, "area"].to_numpy()  # heatmap rata: titik acak, energi, dan IoU semuanya = luas kotak

    # Uji statistik berpasangan pada citra positif yang sama
    pos = out.loc[tpos]
    gc, pp = pos[["hit", "energi", "iou"]].to_numpy(), pos[["hit_pp", "energi_pp", "iou_pp"]].to_numpy()
    tests = {}
    for name, ref in (("prior", prior_loc), ("gradcam_pp", pp)):
        tests[name] = dict(pointing=mcnemar(gc[:, 0], ref[:, 0]),
                           energi=float(wilcoxon(gc[:, 1], ref[:, 1]).pvalue), iou=float(wilcoxon(gc[:, 2], ref[:, 2]).pvalue))

    # Grad-CAM lawan Grad-CAM++ pada tiap model
    tests["gradcam_pp_model"] = {a: dict(pointing=mcnemar(keep[a][1][:, 0], keep[a][2][:, 0]), energi=float(wilcoxon(keep[a][1][:, 1], keep[a][2][:, 1]).pvalue),
                                         iou=float(wilcoxon(keep[a][1][:, 2], keep[a][2][:, 2]).pvalue)) for a in ARCHS}

    # Setiap model dibandingkan dengan baseline model pada X-ray positif yang sama
    base_loc = keep[BASELINE][1]
    tests["vs_baseline"] = {a: dict(pointing=mcnemar(keep[a][1][:, 0], base_loc[:, 0]), iou=float(wilcoxon(keep[a][1][:, 2], base_loc[:, 2]).pvalue))
                            for a in ARCHS if a != BASELINE}

    # Interval kepercayaan 95% (bootstrap per pasien)
    yt, pb, pbase = out.label.to_numpy(), out.prob.to_numpy(), out["prob_" + BASELINE].to_numpy()
    med_age = df.age[train_rows].where(df.age[train_rows] <= 100).median()
    meta = LogisticRegression().fit(metadata_features(df.iloc[train_rows], med_age), y[train_rows])
    p_meta = meta.predict_proba(metadata_features(df.iloc[test], med_age))[:, 1]
    cls_stats = dict(auroc=lambda b: roc_auc_score(yt[b], pb[b]), auprc=lambda b: average_precision_score(yt[b], pb[b]),
                     recall=lambda b: (pb[b][yt[b] == 1] >= t).mean(), spesifisitas=lambda b: (pb[b][yt[b] == 0] < t).mean(),
                     precision=lambda b: yt[b][pb[b] >= t].mean(),
                     auroc_metadata=lambda b: roc_auc_score(yt[b], p_meta[b]))
    for a in ARCHS:
        pa = out["prob_" + a].to_numpy()
        cls_stats["auroc_" + a] = lambda b, pa=pa: roc_auc_score(yt[b], pa[b])
        if a != BASELINE:
            cls_stats["selisih_" + a] = lambda b, pa=pa: roc_auc_score(yt[b], pa[b]) - roc_auc_score(yt[b], pbase[b])
    for r in ablation:  # manfaat pretrained: AUROC model pretrained dikurangi model dari nol
        pa, pp_ = out["prob_" + r["arch"]].to_numpy(), out["prob_" + r["arch"].replace("_scratch", "")].to_numpy()
        cls_stats["auroc_" + r["arch"]] = lambda b, pa=pa: roc_auc_score(yt[b], pa[b])
        cls_stats["manfaat_" + r["arch"]] = lambda b, pa=pa, pp_=pp_: roc_auc_score(yt[b], pp_[b]) - roc_auc_score(yt[b], pa[b])
    ci = {k: bootstrap(out.patient, f) for k, f in cls_stats.items()}
    loc_stats = dict(hit=gc[:, 0], energi=gc[:, 1], iou=gc[:, 2], hit_pp=pp[:, 0], energi_pp=pp[:, 1], iou_pp=pp[:, 2],
                     hit_prior=prior_loc[:, 0], iou_prior=prior_loc[:, 2])
    ci.update({k: bootstrap(pos.patient, lambda b, v=v: v[b].mean()) for k, v in loc_stats.items()})

    out["umur"] = pd.cut(out.age.where(out.age <= 100), [0, 17, 39, 59, 100], labels=["<18", "18-39", "40-59", ">=60"])
    subgroup = []
    for col in ("view", "sex", "umur"):
        for g, d in out.groupby(col, observed=True):
            m = classification(d.label.to_numpy(), d.prob.to_numpy(), t)
            subgroup.append(dict(kolom=col, grup=g, n=len(d), prevalensi=d.label.mean(), auroc=roc_auc_score(d.label, d.prob),
                                 recall=m["recall"], specificity=m["specificity"]))
    pos = pos.assign(ukuran=pd.qcut(pos.area, 3, labels=["kecil", "sedang", "besar"]),
                     kotak=np.where(pos.n_kotak == 1, "1 kotak", "2+ kotak"))
    detail = {c: pos.groupby(c, observed=True).agg(n=("hit", "size"), hit=("hit", "mean"), energi=("energi", "mean"), iou=("iou", "mean"),
                                                   recall=("pred", "mean"), area=("area", "mean")).reset_index().to_dict("records")
              for c in ("pred", "ukuran", "kotak")}
    readers = df.readers.map(json.loads)
    multi, easy = out[readers[test].map(len) >= 3], out[out.cls != "No Lung Opacity / Not Normal"]
    result = dict(
        utama=best["arch"], baseline=BASELINE, target_recall=TARGET_RECALL, runs=runs, ablasi=ablation, subgrup=subgroup, rincian=detail,
        prior=dict(hit=prior_loc[:, 0].mean(), energi=prior_loc[:, 1].mean(), iou=prior_loc[:, 2].mean(),
                   auprc_piksel=pixel_auprc(prior for _ in tpos)),
        rata=dict(hit=area.mean(), energi=area.mean(), iou=area.mean()), luas_kotak=area.mean(),
        uji=tests, ci=ci, n_boot=N_BOOT, radiolog=reader_iou(readers),
        tiga_pembaca=dict(n=len(multi), auroc=roc_auc_score(multi.label, multi.prob), auprc=average_precision_score(multi.label, multi.prob)),
        auroc_vs_normal=roc_auc_score(easy.label, easy.prob), auroc_posisi_saja=roc_auc_score(out.label, out["view"] == "AP"),
        auroc_metadata=roc_auc_score(yt, p_meta), fpr_kelas=out[out.label == 0].groupby("cls").pred.mean().to_dict(),
        data=df.groupby(["split", "cls"]).size().unstack().to_dict("index"),
        pasien=df.groupby("split").patient.nunique().to_dict())
    (ROOT / "results/metrics.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")

    for r in runs:  # bobot + ambang skrining + pengaturan heatmap, semuanya dipilih di data validasi
        ckpt = torch.load(ROOT / f"models/{r['arch']}.pt", weights_only=True)
        torch.save(dict(ckpt, threshold=r["at_recall"]["threshold"], tau=r["tau"], tau_pp=r["plus"]["tau"], cam_size=r["cam_size"]),
                   ROOT / f"models/app_{r['arch']}.pt")
    print("model utama:", best["arch"])


if __name__ == "__main__":
    main()
