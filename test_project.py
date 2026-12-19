"""Uji cepat: python test_project.py"""
import numpy as np
import torch

from evaluate import TAUS, bootstrap, box_mask, classification, localization, mcnemar, reader_iou, threshold_for_recall
from model import SIZE, PneumoniaNet, gradcam
from train import augment

# Kotak 1024 piksel diskalakan benar ke ukuran masukan model
mask = box_mask([[0, 0, 512, 512]])
assert mask.sum() == (SIZE // 2) ** 2 and mask[0, 0] and not mask[-1, -1]

# Heatmap yang persis sama dengan kotak: kena, energi 1, IoU 1; heatmap di sudut lain: meleset, energi 0, IoU 0
hit, energy, *ious = localization(mask.astype(np.float32), mask)
assert hit == 1 and energy == 1 and np.allclose(ious, 1) and len(ious) == len(TAUS)
hit, energy, *ious = localization(mask[::-1, ::-1].astype(np.float32), mask)
assert hit == 0 and energy == 0 and np.allclose(ious, 0)
assert localization(np.zeros_like(mask, np.float32), mask)[:2] == [0, 0]  # heatmap kosong bukan "kena"
assert abs(localization(np.ones_like(mask, np.float32), mask)[1] - 0.25) < 1e-6  # heatmap rata: energi = luas kotak

# Bootstrap mengambil ulang pasien utuh; McNemar hanya menghitung pasangan yang berbeda
assert bootstrap(np.array(["a", "a", "b"]), len, n=200) == [2.0, 4.0]
assert mcnemar(np.array([1, 1, 0, 0]), np.array([0, 1, 0, 1]))["p"] == 1

# Ambang mencapai recall target dan tidak lebih rendah dari yang perlu
rng = np.random.default_rng(0)
y = rng.random(5000) < 0.24
p = np.clip(rng.normal(0.4 + 0.2 * y, 0.15), 0, 1)
t = threshold_for_recall(y, p, 0.9)
assert classification(y, p, t)["recall"] >= 0.9 > classification(y, p, np.nextafter(t, 1))["recall"]
yy, pp = np.r_[np.ones(1000), np.zeros(50)].astype(bool), np.r_[np.linspace(0, 1, 1000), np.zeros(50)]
t = threshold_for_recall(yy, pp, 0.9)  # 1000 positif: tepat 900 ditemukan pada ambang tertinggi
assert classification(yy, pp, t)["recall"] == 0.9
m = classification(np.array([1, 1, 0, 0]), np.array([0.9, 0.1, 0.8, 0.2]), 0.5)
assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1) and m["recall"] == m["precision"] == 0.5

# Dua radiolog dengan kotak setengah beririsan: IoU 1/3; pembaca tanpa kotak diabaikan
a, b = [["Lung Opacity", [0, 0, 512, 512]]], [["Lung Opacity", [256, 0, 512, 512]]]
assert abs(reader_iou([[a, b, [["Normal", None]]]])["iou"] - 1 / 3) < 1e-6

x = torch.rand(2, 1, SIZE, SIZE)
aug = augment(x)
assert aug.shape == x.shape and 0 <= aug.min() and aug.max() <= 1
for arch in ("densenet121", "resnet50", "efficientnet_b0"):
    net = PneumoniaNet(arch, pretrained=False)
    assert net(x).shape == (2,)
    for size, plus in ((SIZE, False), (448, False), (448, True)):
        cam = gradcam(net, x, size, plus)
        assert cam.shape == (2, SIZE, SIZE) and 0 <= cam.min() and cam.max() <= 1
print("semua uji lulus")
