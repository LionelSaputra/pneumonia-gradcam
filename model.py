"""Pengklasifikasi pneumonia (DenseNet121 / ResNet50 / EfficientNet-B0) dan Grad-CAM, dipakai bersama oleh train, evaluate, dan app."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

SIZE = 320  # sisi citra untuk pelatihan dan skor; peta fitur terakhir menjadi 10x10


def _native_bn(self, x):
    if self.training:
        self.num_batches_tracked.add_(1)
    return torch.native_batch_norm(x, self.weight, self.bias, self.running_mean, self.running_var,
                                   self.training, self.momentum, self.eps)[0]


if torch.version.hip:  # kernel batch norm MIOpen gagal dikompilasi di ROCm Windows 7.2; kernel native setara
    nn.BatchNorm2d.forward = _native_bn


class PneumoniaNet(nn.Module):
    def __init__(self, arch="densenet121", pretrained=True):
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained else None
        # backbone = seluruh hidden layer (konvolusi + batch norm + ReLU + pooling) dari torchvision
        if arch == "densenet121":  # 120 lapis konvolusi
            self.backbone = nn.Sequential(models.densenet121(weights=weights).features, nn.ReLU())
            channels = 1024
        elif arch == "resnet50":  # 49 lapis konvolusi + 4 shortcut
            self.backbone = nn.Sequential(*list(models.resnet50(weights=weights).children())[:-2])
            channels = 2048
        elif arch == "efficientnet_b0":  # 81 lapis konvolusi (MBConv + squeeze-and-excitation), 4 juta parameter
            # ReLU memotong nilai negatif SiLU (minimal -0,28) agar Grad-CAM++ berlaku, seperti ReLU pada DenseNet121
            self.backbone = nn.Sequential(models.efficientnet_b0(weights=weights).features, nn.ReLU())
            channels = 1280
        else:
            raise ValueError(f"arsitektur tidak dikenal: {arch}")
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(channels, 1))  # Linear = "Dense" di Keras, 1 neuron keluaran
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def features(self, x):
        """x: grayscale (N,1,H,W) pada rentang 0-1. Normalisasi ImageNet di sini agar latih dan aplikasi pasti sama."""
        return self.backbone((x - self.mean) / self.std)

    def classify(self, fmap):
        return self.head(fmap.mean((2, 3))).squeeze(1)  # global average pooling -> dropout -> dense

    def forward(self, x):
        return self.classify(self.features(x))


def gradcam(model, x, size=SIZE, plus=False):
    """Grad-CAM (Selvaraju dkk., 2017) atau Grad-CAM++ (Chattopadhay dkk., 2018) pada peta konvolusi terakhir.

    Hasilnya heatmap 0-1 seukuran x. Citra boleh diperbesar dulu ke `size` agar peta fitur, dan karena itu
    heatmap, lebih rapat.
    """
    model.eval()
    big = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0, 1)
    with torch.no_grad():
        fmap = model.features(big).float()
    fmap.requires_grad_()
    with torch.enable_grad():
        grad = torch.autograd.grad(model.classify(fmap).sum(), fmap)[0]
    if plus:  # bobot tiap posisi: alpha = g^2 / (2 g^2 + sum(A) g^3), hanya gradien positif yang dihitung
        g2 = grad ** 2
        denom = 2 * g2 + fmap.detach().sum((2, 3), keepdim=True) * grad ** 3
        alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
        weight = (alpha * F.relu(grad)).sum((2, 3), keepdim=True)
    else:  # bobot kanal = rata-rata gradien
        weight = grad.mean((2, 3), keepdim=True)
    cam = F.relu((weight * fmap).sum(1, keepdim=True)).detach()
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return (cam / cam.amax((2, 3), keepdim=True).clamp_min(1e-8)).squeeze(1)


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = PneumoniaNet(ckpt["arch"], pretrained=False)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["state"].items()})
    return model.to(device).eval(), ckpt
