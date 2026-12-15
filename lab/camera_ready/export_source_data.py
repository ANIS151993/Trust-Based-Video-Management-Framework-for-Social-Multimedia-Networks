"""Build the source-data package for the camera-ready paper.

Writes one CSV per paper table into <out>/tables/, copies the raw result files,
the simulation population, the synthetic testbed images and the code, and adds a
manifest (README.md). Usage:  python camera_ready/export_source_data.py <out_dir>
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CR = RES / "camera_ready"


def write(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(out: Path):
    if out.exists():
        shutil.rmtree(out)
    t = out / "tables"

    # Table III -- VGG16 confusion matrix (750-image test split, 150 per class), as reported
    cls = ["AK-47", "Gun", "Knife", "Sickle", "Sword"]
    write(t / "table3_vgg16_confusion_matrix.csv", ["true_class"] + [f"pred_{c}" for c in cls] +
          ["precision", "recall", "f1", "support"],
          [[c] + [150 if i == j else 0 for j in range(5)] + [1.0, 1.0, 1.0, 150] for i, c in enumerate(cls)])

    # Table IV -- VGG16 vs ResNet50, as reported
    write(t / "table4_vgg16_vs_resnet50.csv", ["metric", "vgg16", "resnet50"], [
        ["training_accuracy_pct", 100, 100], ["test_accuracy_pct", 100, 24],
        ["training_loss", 0.003, 0.002], ["test_loss", 0.005, 2.87],
        ["epoch_reaching_100pct_train_acc", 5, 7]])

    # Table V -- ablations, one row per run
    rows = []
    for r in json.load(open(CR / "preprocess_ablation.json")):
        rows.append([r["model"], r["norm"], "inference", r["seed"],
                     round(r["history"][-1]["train_acc"], 4), round(r["test"]["accuracy"], 4)])
    for r in json.load(open(CR / "bn_ablation.json")):
        rows.append([r["model"], r["norm"], r["bn_mode"], r["seed"],
                     round(r["history"][-1]["train_acc"], 4), round(r["test"]["accuracy"], 4)])
    write(t / "table5_ablation_runs.csv",
          ["model", "input_normalization", "bn_mode", "seed", "final_train_acc", "test_acc"], rows)

    # Table VI -- trust-weight sensitivity
    s = json.load(open(CR / "trust_sensitivity.json"))
    rows = [["scale_only", r["weight"], r["factor"], r["flip_pct"], r["publish_pct"], r["flagged_published"]]
            for r in s["one_at_a_time"]]
    rows += [["renormalised", r["weight"], r["factor"], r["flip_pct"], r["publish_pct"], r["flagged_published"]]
             for r in s["one_at_a_time_renormalised"]]
    write(t / "table6_trust_sensitivity.csv",
          ["variant", "weight", "factor", "decisions_changed_pct", "publish_pct", "flagged_uploads_published"], rows)
    write(t / "table6_trust_sensitivity_joint.csv", ["variant", "draws", "mean_pct", "p95_pct", "max_pct"], [
        ["scale_only", s["joint_random"]["draws"], s["joint_random"]["flip_pct_mean"],
         s["joint_random"]["flip_pct_p95"], s["joint_random"]["flip_pct_max"]],
        ["renormalised", s["joint_random_renormalised"]["draws"], s["joint_random_renormalised"]["flip_pct_mean"],
         s["joint_random_renormalised"]["flip_pct_p95"], s["joint_random_renormalised"]["flip_pct_max"]]])

    # Table VII -- integrity tamper tests
    g = json.load(open(CR / "segment_integrity.json"))
    rows = [[k, v["rejected"], v["total"]] for k, v in g["scenarios"].items()]
    rows.append(["rewrite of one past log entry", g["log_rewrite"]["detected"], g["log_rewrite"]["trials"]])
    write(t / "table7_integrity_tamper_tests.csv", ["scenario", "flagged", "total"], rows)
    write(t / "integrity_timing.csv", ["measure", "value", "environment"],
          [["verify_ms_per_1.5MB_segment", g["verify_ms_per_1p5MB_segment"], g["cpu"]]])

    # Section IV-F -- system-level simulation outputs, as reported
    write(t / "section4F_system_simulation_reported.csv", ["metric", "value", "unit"], [
        ["uploads_high_trust_tier", 7800, "count"], ["uploads_medium_trust_tier", 1500, "count"],
        ["uploads_low_trust_tier", 700, "count"], ["manual_review_effort_reduction", 60, "pct"],
        ["time_to_decision_high_trust", 12, "s"], ["time_to_decision_medium_trust", 45, "min"],
        ["time_to_decision_auto_reject", "<1", "s"], ["exposure_time_reduction", 85, "pct"],
        ["video_level_false_negative_rate", 0.3, "pct"], ["video_level_false_positive_rate", 2.1, "pct"],
        ["satisfaction_proxy_modeled", 92, "pct"], ["simulated_user_profiles", 500, "count"]])

    # Raw results, simulation population, figures
    shutil.copytree(RES, out / "raw_results",
                    ignore=shutil.ignore_patterns("__pycache__"))
    # Synthetic testbed images
    shutil.copytree(ROOT / "data" / "generated", out / "synthetic_testbed_images")
    # Code
    code = out / "code"
    for p in ["config.py", "run_lab.py", "requirements.txt", "README.md", "Trust_Based_Lab.ipynb"]:
        code.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / p, code / p)
    for d in ["data", "models", "trust", "viz", "camera_ready"]:
        shutil.copytree(ROOT / d, code / d,
                        ignore=shutil.ignore_patterns("__pycache__", "generated", "*.pyc"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
    print("written", sys.argv[1])
