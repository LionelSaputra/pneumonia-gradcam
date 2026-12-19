"""Latih satu model sampai AUPRC validasi berhenti naik; bobot terbaik ke models/, riwayat ke results/.

    python train.py densenet121
    python train.py resnet50
    python train.py efficientnet_b0
    python train.py densenet121 --scratch   # tanpa bobot ImageNet, untuk melihat manfaat pretrained
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from model import PneumoniaNet

ROOT = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_EPOCHS, PATIENCE, BATCH, LR, SEED = 15, 3, 32, 1e-4, 0
SCRATCH = dict(max_epochs=40, patience=5, lr=1e-3, lr_patience=1)  # tanpa pretrained butuh langkah lebih besar dan lebih lama


def augment(x):
    """Rotasi +-10 derajat, skala +-10%, geser +-5%, flip horizontal, kontras +-20%, kecerahan +-10%."""
    n = len(x)
    u = lambda r: (torch.rand(n, device=x.device) * 2 - 1) * r
    a, s = u(math.radians(10)), 1 + u(0.1)
    flip = torch.where(torch.rand(n, device=x.device) < 0.5, -1.0, 1.0)
    theta = torch.stack([torch.stack([flip * a.cos() / s, -a.sin() / s, u(0.1)], 1),
                         torch.stack([flip * a.sin() / s, a.cos() / s, u(0.1)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)
    return ((x - 0.5) * (1 + u(0.2)).view(-1, 1, 1, 1) + 0.5 + u(0.1).view(-1, 1, 1, 1)).clamp(0, 1)


@torch.no_grad()
def predict(model, images, idx, bs=64):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        x = torch.from_numpy(images[idx[i:i + bs]]).to(DEVICE).unsqueeze(1).float() / 255
        with torch.autocast(DEVICE, torch.float16, enabled=DEVICE == "cuda"):
            out.append(model(x).float().cpu())
    return torch.cat(out).sigmoid().numpy()


def main(arch, scratch=False):
    max_epochs, patience, lr, lr_patience = (SCRATCH.values() if scratch else (MAX_EPOCHS, PATIENCE, LR, 0))
    name = arch + ("_scratch" if scratch else "")
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(ROOT / "data/metadata.csv")
    images = np.load(ROOT / "data/images.npy", mmap_mode="r")
    train, val = (np.flatnonzero(df.split == s) for s in ("train", "val"))
    y = df.label.to_numpy(np.float32)
    x_train = torch.from_numpy(images[train]).to(DEVICE)  # +-2,1 GB uint8, muat di GPU: tidak perlu DataLoader
    y_train = torch.from_numpy(y[train]).to(DEVICE)
    pos_weight = (1 - y_train).sum() / y_train.sum()  # +-3,2: melewatkan pneumonia dihukum lebih berat

    model = PneumoniaNet(arch, pretrained=not scratch).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr, weight_decay=1e-4)
    steps = len(train) // BATCH
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.1, patience=lr_patience)  # seperti CheXNet
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    best, stale, history = -1.0, 0, []
    for epoch in range(1, max_epochs + 1):
        t0, total = time.time(), 0.0
        model.train()
        order = torch.from_numpy(rng.permutation(len(train))).to(DEVICE)
        for i in range(steps):
            b = order[i * BATCH:(i + 1) * BATCH]
            x = augment(x_train[b].unsqueeze(1).float() / 255)
            with torch.autocast(DEVICE, torch.float16, enabled=DEVICE == "cuda"):
                logit = model(x)
            loss = F.binary_cross_entropy_with_logits(logit.float(), y_train[b], pos_weight=pos_weight)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.detach()
        p = predict(model, images, val)
        w = np.where(y[val] == 1, pos_weight.item(), 1.0)
        row = dict(epoch=epoch, lr=opt.param_groups[0]["lr"], train_loss=float(total) / steps,
                   val_loss=float(np.mean(-w * np.log(np.clip(np.where(y[val] == 1, p, 1 - p), 1e-7, 1)))),
                   val_auroc=float(roc_auc_score(y[val], p)), val_auprc=float(average_precision_score(y[val], p)),
                   val_recall_05=float((p[y[val] == 1] >= 0.5).mean()), detik=round(time.time() - t0))
        history.append(row)
        pd.DataFrame(history).to_csv(ROOT / f"results/history_{name}.csv", index=False)
        print(name, {k: round(v, 6) for k, v in row.items()}, flush=True)
        sched.step(row["val_auprc"])
        stale += 1
        if row["val_auprc"] > best:
            best, stale = row["val_auprc"], 0
            state = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in model.state_dict().items()}
            torch.save(dict(arch=arch, epoch=epoch, state=state, scratch=scratch), ROOT / f"models/{name}.pt")
        if stale == patience:  # early stopping
            break


if __name__ == "__main__":
    main(sys.argv[1], "--scratch" in sys.argv)
