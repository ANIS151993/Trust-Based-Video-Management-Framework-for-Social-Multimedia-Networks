"""Batch-normalisation mode ablation for a frozen ResNet50 (camera-ready, Reviewer C #3).

Companion to preprocess_ablation.py. The convolutional weights stay frozen in
both settings; only the behaviour of the BatchNorm layers differs:

  inference : BN uses its stored ImageNet statistics in training and test
              (correct frozen-base fine-tuning).
  mismatch  : during training BN normalises with the statistics of each mini-batch,
              but its stored statistics are never updated (momentum = 0), so the test
              pass normalises with the original ImageNet statistics. This is the
              train/test discrepancy that a frozen base can silently suffer when its
              BN layers are left in training mode.

Same split, seeds, head, optimiser, epochs and augmentation as preprocess_ablation.py.
VGG16 has no BN layers and is unaffected, so only ResNet50 is run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CLASSES, DATA_DIR, RESULTS_DIR  # noqa: E402
from models.train import build_model, evaluate, stratified_split  # noqa: E402
from camera_ready.preprocess_ablation import DS, freeze_bn  # noqa: E402


def run(norm, bn_mode, seed, size=128, epochs=8):
    torch.manual_seed(seed)
    np.random.seed(seed)
    (trp, trl), (vap, val), (tep, tel) = stratified_split(DATA_DIR, seed)
    tr = DataLoader(DS(trp, trl, True, size, norm), batch_size=32, shuffle=True)
    va = DataLoader(DS(vap, val, False, size, norm), batch_size=32)
    te = DataLoader(DS(tep, tel, False, size, norm), batch_size=32)
    model = build_model("resnet50", len(CLASSES))
    if bn_mode == "mismatch":
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = 0.0  # running stats stay at their ImageNet values
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    crit = nn.CrossEntropyLoss()
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        if bn_mode == "inference":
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
    return {"model": "resnet50", "norm": norm, "bn_mode": bn_mode, "seed": seed,
            "history": hist, "test": evaluate(model, te, "cpu")}


if __name__ == "__main__":
    seeds = [int(s) for s in (sys.argv[1:] or ["42", "7", "123"])]
    out = RESULTS_DIR / "camera_ready"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in seeds:
        for norm in ["unit", "imagenet"]:
            t0 = time.time()
            r = run(norm, "mismatch", seed)
            r["seconds"] = time.time() - t0
            results.append(r)
            print(f"resnet50 {norm:8s} bn=mismatch seed={seed:<4d} train_acc={r['history'][-1]['train_acc']:.3f} "
                  f"test_acc={r['test']['accuracy']:.3f} ({r['seconds']:.0f}s)", flush=True)
            with open(out / "bn_ablation.json", "w") as f:
                json.dump(results, f, indent=2)
