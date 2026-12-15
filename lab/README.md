# 🧪 Trust-Based Framework — Validation Lab

A runnable, reproducible testbed that implements the ML and trust-scoring
pipeline described in the paper, so anyone can validate the methodology
without needing a sensitive or license-restricted weapon-image dataset.

> **What this is / is not.** This lab trains VGG16 and ResNet50 (transfer
> learning, ImageNet weights, frozen base, the same custom head and
> hyperparameters described in the paper) against a **synthetic
> silhouette-proxy dataset** (`data/synthetic_dataset.py`) — procedurally
> generated line-art shapes standing in for the five weapon categories. It
> also runs the dynamic trust-scoring simulation independently, over
> synthetic uploads. It is a methodology-validation testbed for the pipeline
> itself (data loading, transfer-learning setup, training loop, evaluation,
> trust routing), **not** a reproduction of the original paper's reported
> field results, which were obtained on a real, non-public image corpus.

## Quick start

```bash
cd lab
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
python run_lab.py                                       # ~120 imgs/class, 128px, 8 epochs — a few minutes on CPU
```

For a closer-to-paper-scale run (slower, ideally with a GPU):

```bash
python run_lab.py --full   # 224px input, 1000+ imgs/class, 10 epochs
```

Everything lands in `lab/results/`:

```
results/
├── vgg16_results.json / resnet50_results.json   # per-epoch history + test metrics
├── trust_simulation.csv                          # raw simulated uploads
├── trust_simulation_summary.json                 # routing distribution, workload stats
├── summary.json                                  # everything, aggregated
└── figures/
    ├── distplot_trust_scores.png
    ├── pie_content_routing.png
    ├── violin_trust_factors.png
    ├── heatmap_trust_correlation.png
    ├── pairplot_trust_factors.png
    ├── jointplot_quality_vs_trust.png
    ├── training_curves.png
    ├── confusion_matrix_vgg16.png / confusion_matrix_resnet50.png
    └── comparison_bar_test_accuracy.png
```

## Layout

| File | Purpose |
|---|---|
| `config.py` | Shared constants: class labels, trust weights/thresholds, color palette |
| `data/synthetic_dataset.py` | Procedural 5-class silhouette-proxy image generator |
| `models/train.py` | VGG16 / ResNet50 transfer learning, training loop, evaluation |
| `trust/trust_simulation.py` | Dynamic trust-score formula + upload-routing simulation |
| `viz/generate_charts.py` | All chart figures (dist/pie/violin/heatmap/pairplot/jointplot + training curves) |
| `run_lab.py` | Orchestrates the full pipeline end-to-end |

## Run it in your browser (no local setup)

Open `Trust_Based_Lab.ipynb` in Google Colab or Jupyter and run all cells —
useful for visitors who just want to see the pipeline work without cloning
and installing locally.

## Extending to a real dataset

Point `models/train.py`'s `stratified_split()` at your own `data_dir`
containing `<class_name>/*.png` (or `.jpg`) subfolders matching
`config.CLASSES`, and the rest of the pipeline (training, evaluation, trust
simulation, charts) works unchanged.

## Camera-ready experiments (`camera_ready/`)

Added to answer the reviewers of the accepted paper. Every number they produce is reported in
Section IV of the camera-ready paper (`paper/camera-ready/main.tex`) and saved under
`results/camera_ready/`.

| Script | Reviewer point | What it does | Runtime (4-core CPU) |
|---|---|---|---|
| `trust_sensitivity.py` | #4, #5 | Applies the joint trust × classifier decision table to 10,000 simulated uploads, then perturbs the weights (one at a time and 1,000 random joint draws, with and without renormalization) and counts decision flips | ~5 s |
| `segment_integrity.py` | #7 | Per-segment SHA-256 bound to video/rendition/index, HMAC-authenticated manifest, hash-chained log; injects 7 tampering attacks plus a control over 10,000 uploads and times a 1.5 MB segment check | ~50 s |
| `preprocess_ablation.py` | #3 | VGG16 vs ResNet50 under identical settings, varying only input normalization ([0,1] vs ImageNet mean/std), 3 seeds | ~45 min |
| `bn_ablation.py` | #3 | Frozen ResNet50 with BatchNorm in inference mode vs. batch-statistics-in-training / stored-statistics-at-test, 3 seeds | ~20 min |

```bash
cd lab
python camera_ready/trust_sensitivity.py
python camera_ready/segment_integrity.py
python camera_ready/preprocess_ablation.py   # optional seeds: 42 7 123
python camera_ready/bn_ablation.py
```

The ablations run on the synthetic silhouette data, so their absolute accuracies are not
comparable with the paper's weapon-image results; they only test *why* a frozen ResNet50 can
collapse to near-chance accuracy while VGG16 does not.
