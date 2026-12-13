"""Uji cepat: python test_project.py"""
import numpy as np
import torch

from evaluate import TAUS, box_mask, classification, localization, reader_iou, threshold_for_recall
from model import SIZE, PneumoniaNet, gradcam
from train import augment

# Kotak 1024 piksel diskalakan benar ke ukuran masukan model
mask = box_mask([[0, 0, 512, 512]])
assert mask.sum() == (SIZE // 2) ** 2 and mask[0, 0] and not mask[-1, -1]

# Heatmap yang persis sama dengan kotak: kena dan IoU 1; heatmap di sudut lain: meleset dan IoU 0
hit, *ious = localization(mask.astype(np.float32), mask)
assert hit == 1 and np.allclose(ious, 1) and len(ious) == len(TAUS)
hit, *ious = localization(mask[::-1, ::-1].astype(np.float32), mask)
assert hit == 0 and np.allclose(ious, 0)
assert localization(np.zeros_like(mask, np.float32), mask)[0] == 0  # heatmap kosong bukan "kena"

# Ambang mencapai recall target dan tidak lebih rendah dari yang perlu
rng = np.random.default_rng(0)
y = rng.random(5000) < 0.24
p = np.clip(rng.normal(0.4 + 0.2 * y, 0.15), 0, 1)
t = threshold_for_recall(y, p, 0.9)
assert classification(y, p, t)["recall"] >= 0.9 > classification(y, p, np.nextafter(t, 1))["recall"]
m = classification(np.array([1, 1, 0, 0]), np.array([0.9, 0.1, 0.8, 0.2]), 0.5)
assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1) and m["recall"] == m["precision"] == 0.5

# Dua radiolog dengan kotak setengah beririsan: IoU 1/3; pembaca tanpa kotak diabaikan
a, b = [["Lung Opacity", [0, 0, 512, 512]]], [["Lung Opacity", [256, 0, 512, 512]]]
assert abs(reader_iou([[a, b, [["Normal", None]]]])["iou"] - 1 / 3) < 1e-6

x = torch.rand(2, 1, SIZE, SIZE)
aug = augment(x)
assert aug.shape == x.shape and 0 <= aug.min() and aug.max() <= 1
for arch in ("densenet121", "resnet50"):
    net = PneumoniaNet(arch, pretrained=False)
    assert net(x).shape == (2,)
    for size in (SIZE, 448):
        cam = gradcam(net, x, size)
        assert cam.shape == (2, SIZE, SIZE) and 0 <= cam.min() and cam.max() <= 1
print("semua uji lulus")
