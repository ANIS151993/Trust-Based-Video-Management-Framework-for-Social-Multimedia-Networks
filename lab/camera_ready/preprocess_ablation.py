"""Input-normalisation ablation for VGG16 vs ResNet50 (camera-ready, Reviewer C #3).

Both backbones are trained under exactly the same conditions: same stratified
70/15/15 split and seed, same frozen ImageNet base (BatchNorm kept in inference
mode), same head (Flatten-Dense128-ReLU-Dropout0.5-Dense5), Adam lr=1e-3,
batch 32, same epochs and augmentation. Only the input normalisation changes:

  unit     : pixels scaled to [0, 1]  (the pipeline described in the paper)
  imagenet : [0, 1] followed by ImageNet mean/std standardisation
             (the statistics the pretrained weights were fitted on)

Run on the synthetic silhouette-proxy data, so absolute numbers are not
comparable with the paper's weapon-image results; the question here is only
whether ResNet50 is more sensitive than VGG16 to the normalisation choice.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASSES, DATA_DIR, RESULTS_DIR  # noqa: E402
from models.train import build_model, evaluate, stratified_split  # noqa: E402

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class DS(Dataset):
    def __init__(self, paths, labels, train, size, norm):
        ops = [transforms.Resize((size, size))]
        if train:
            ops += [
                transforms.RandomRotation(15),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2),
                transforms.RandomAffine(0, scale=(0.9, 1.1)),
            ]
        ops.append(transforms.ToTensor())  # -> [0, 1]
        if norm == "imagenet":
            ops.append(transforms.Normalize(MEAN, STD))
        self.tf = transforms.Compose(ops)
        self.paths, self.labels = paths, labels

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def run(name, norm, seed, size=128, epochs=8):
    torch.manual_seed(seed)
    np.random.seed(seed)
    (trp, trl), (vap, val), (tep, tel) = stratified_split(DATA_DIR, seed)
    tr = DataLoader(DS(trp, trl, True, size, norm), batch_size=32, shuffle=True)
    va = DataLoader(DS(vap, val, False, size, norm), batch_size=32)
    te = DataLoader(DS(tep, tel, False, size, norm), batch_size=32)
    model = build_model(name, len(CLASSES))
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    crit = nn.CrossEntropyLoss()
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        freeze_bn(model)
        tl, tc, n = 0.0, 0, 0
        for x, y in tr:
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            tc += (out.argmax(1) == y).sum().item()
            n += len(y)
        vm = evaluate(model, va, "cpu")
        hist.append({"epoch": ep, "train_loss": tl / n, "train_acc": tc / n, "val_acc": vm["accuracy"]})
    tm = evaluate(model, te, "cpu")
    return {"model": name, "norm": norm, "seed": seed, "history": hist, "test": tm}


if __name__ == "__main__":
    seeds = [int(s) for s in (sys.argv[1:] or ["42", "7", "123"])]
    out = RESULTS_DIR / "camera_ready"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in seeds:
        for name in ["vgg16", "resnet50"]:
            for norm in ["unit", "imagenet"]:
                t0 = time.time()
                r = run(name, norm, seed)
                r["seconds"] = time.time() - t0
                results.append(r)
                print(f"{name:9s} {norm:8s} seed={seed:<4d} train_acc={r['history'][-1]['train_acc']:.3f} "
                      f"test_acc={r['test']['accuracy']:.3f} ({r['seconds']:.0f}s)", flush=True)
                with open(out / "preprocess_ablation.json", "w") as f:
                    json.dump(results, f, indent=2)
