"""Trust-weight sensitivity analysis and joint decision table (camera-ready, Reviewer C #4/#5).

Uses the same synthetic upload population as trust/trust_simulation.py and
measures how often the moderation decision changes when the weights
w1..w5 are perturbed, either one at a time (+/-10 %, +/-20 %) or all
jointly (1,000 random draws, each weight scaled by U(0.8, 1.2)).

The decision rule is the joint trust x classifier table from the paper
(Table "Joint moderation decision"):

    flag = p_max >= 0.7  (frame-level max pooling)
    T >= 75 : publish            | flagged -> hold for review
    50..75  : expedited review   | flagged -> priority review
    T < 50  : intensive review   | flagged -> reject (appealable)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RANDOM_SEED, RESULTS_DIR, TRUST_THRESHOLDS, TRUST_WEIGHTS  # noqa: E402
from trust.trust_simulation import simulate  # noqa: E402

KEYS = ["w1", "w2", "w3", "w4", "w5"]
HI, MID = TRUST_THRESHOLDS["high"], TRUST_THRESHOLDS["medium"]


def trust(df, w):
    t = w["w1"] * df.H + w["w2"] * df.Q + w["w3"] * df.F + w["w4"] * df.C - w["w5"] * df.V
    return np.clip(t.to_numpy(), 0, 100)


def decide(t, flag):
    tier = np.where(t >= HI, 2, np.where(t >= MID, 1, 0))
    # 0 publish, 1 expedited review, 2 priority review/hold, 3 intensive review, 4 reject
    out = np.empty(len(t), dtype=int)
    out[(tier == 2) & ~flag] = 0
    out[(tier == 2) & flag] = 2
    out[(tier == 1) & ~flag] = 1
    out[(tier == 1) & flag] = 2
    out[(tier == 0) & ~flag] = 3
    out[(tier == 0) & flag] = 4
    return out


NAMES = ["publish", "expedited_review", "priority_review", "intensive_review", "reject"]


def shares(d):
    return {NAMES[i]: round(float((d == i).mean() * 100), 2) for i in range(5)}


if __name__ == "__main__":
    df = simulate(10000)
    flag = df.flagged_by_classifier.to_numpy()
    base_t = trust(df, TRUST_WEIGHTS)
    base = decide(base_t, flag)
    res = {
        "n_uploads": len(df),
        "attainable_range": [0.0, 100 * sum(TRUST_WEIGHTS[k] for k in KEYS[:4])],
        "baseline_shares_pct": shares(base),
        "one_at_a_time": [],
    }
    # A decision can only flip when the score moves across a threshold; record how close uploads sit.
    res["pct_within_2pts_of_threshold"] = round(
        float(((np.abs(base_t - HI) < 2) | (np.abs(base_t - MID) < 2)).mean() * 100), 2)

    for k in KEYS:
        for f in (0.8, 0.9, 1.1, 1.2):
            w = dict(TRUST_WEIGHTS)
            w[k] = w[k] * f
            d = decide(trust(df, w), flag)
            res["one_at_a_time"].append({
                "weight": k, "factor": f,
                "flip_pct": round(float((d != base).mean() * 100), 2),
                "publish_pct": shares(d)["publish"],
                # flagged uploads are never published under any weight setting
                "flagged_published": int(((d == 0) & flag).sum()),
            })

    # Renormalised variant: after perturbing one positive weight, rescale w1..w4 so that
    # their sum stays 0.90. This isolates the *relative* importance of each factor from
    # a shift of the whole score scale.
    res["one_at_a_time_renormalised"] = []
    for k in KEYS[:4]:
        for f in (0.8, 1.2):
            w = dict(TRUST_WEIGHTS)
            w[k] = w[k] * f
            s = sum(w[j] for j in KEYS[:4])
            for j in KEYS[:4]:
                w[j] = w[j] * 0.90 / s
            d = decide(trust(df, w), flag)
            res["one_at_a_time_renormalised"].append({
                "weight": k, "factor": f,
                "flip_pct": round(float((d != base).mean() * 100), 2),
                "publish_pct": shares(d)["publish"],
                "flagged_published": int(((d == 0) & flag).sum()),
            })

    rng = np.random.default_rng(RANDOM_SEED)
    flips_n = []
    for _ in range(1000):
        w = {k: TRUST_WEIGHTS[k] * rng.uniform(0.8, 1.2) for k in KEYS}
        s = sum(w[j] for j in KEYS[:4])
        for j in KEYS[:4]:
            w[j] = w[j] * 0.90 / s
        flips_n.append((decide(trust(df, w), flag) != base).mean() * 100)
    flips_n = np.array(flips_n)
    res["joint_random_renormalised"] = {
        "draws": 1000,
        "flip_pct_mean": round(float(flips_n.mean()), 2),
        "flip_pct_p95": round(float(np.percentile(flips_n, 95)), 2),
        "flip_pct_max": round(float(flips_n.max()), 2),
    }

    rng = np.random.default_rng(RANDOM_SEED)
    flips, pub = [], []
    for _ in range(1000):
        w = {k: TRUST_WEIGHTS[k] * rng.uniform(0.8, 1.2) for k in KEYS}
        d = decide(trust(df, w), flag)
        flips.append((d != base).mean() * 100)
        pub.append((d == 0).mean() * 100)
    flips = np.array(flips)
    res["joint_random"] = {
        "draws": 1000,
        "flip_pct_mean": round(float(flips.mean()), 2),
        "flip_pct_p95": round(float(np.percentile(flips, 95)), 2),
        "flip_pct_max": round(float(flips.max()), 2),
        "publish_pct_min": round(float(np.min(pub)), 2),
        "publish_pct_max": round(float(np.max(pub)), 2),
    }

    out = RESULTS_DIR / "camera_ready"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "trust_sensitivity.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))
