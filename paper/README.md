# Code, splits and results of the article

*Leakage, seed variance and explanation faithfulness in multi-label photovoltaic defect classification from electroluminescence images.*

This folder extends the thesis code in the rest of the repository. It contains everything needed to reproduce the tables and figures of the article: the experiment scripts, the data splits, the per-image predictions and explanation metrics, and the figure scripts. All commands are run from the **repository root**.

| Folder | Content |
| --- | --- |
| `experiments/` | Experiment scripts (Python) and the SLURM job scripts that ran them on one NVIDIA H100 GPU |
| `splits/` | Group-aware PVEL-AD split, image-level (naive) PVEL-AD split and UCF-EL split, as gzipped JSON |
| `results/summary/` | Tables behind every number in the article (CSV/JSON) |
| `results/predictions/` | Per-image logits (`val.npz`, `test.npz`: `ids`, `labels`, `logits`) and `run.json` of every trained model, and per-pair explanation records (`*.jsonl.gz`) |
| `figures/` | Scripts that draw the figures of the article into `figures/out/` |

Model weights (2.1 GB) are not stored in the repository; they are available from the authors on request.

## 1. Environment

The main environment is the one of the repository (Python 3.12, PyTorch 2.9.1 with CUDA 12.8):

```bash
uv sync --locked --extra cuda
```

The detection baseline needs Ultralytics in a separate environment, because its dependency pins differ:

```bash
python3.12 -m venv .venv-yolo
.venv-yolo/bin/pip install ultralytics==8.4.216
```

YOLO11s weights pre-trained on COCO (`yolo11s.pt`) are expected in `.tools/yolo_weights/` (or pass `--weights`).

## 2. Data

* **PVEL-AD** (EL2021 release): place it in `data/raw/pvel_ad/EL2021/` as described in the main README.
* **UCF-EL-Defect**: `git clone https://github.com/ucf-photovoltaics/UCF-EL-Defect data/ext/ucf`.

The splits used in the article can be restored directly:

```bash
mkdir -p data/prepared
for f in paper/splits/*.json.gz; do gunzip -c "$f" > "data/prepared/$(basename "${f%.gz}")"; done
```

or regenerated: `paper/experiments/prep.py` rebuilds the group-aware split and stops if its fingerprint differs from the one of the article (`2f14794c…`), `naive_split.py` builds the image-level split and `ucf_prep.py` the UCF-EL split.

## 3. Pipeline

The job scripts are SLURM examples for a single GPU shared by several processes (`xargs -P`); adapt the partition names and resources to your cluster, or run the listed Python commands directly. Times are wall-clock on one H100; the whole pipeline takes about 13 GPU-hours.

| Step | Job script | What it does | Output | Article |
| --- | --- | --- | --- | --- |
| 1 | `prep.sh` (CPU, 6 min) | Duplicate groups, group-aware split, audit of the official PVEL-AD split | `data/prepared/pvel6-eda-v1.json`, `outputs/prep/leakage.json` | Tables 1–2 |
| 2 | `ref.sh` (5 h) | EfficientNet-B0, ConvNeXt-T and Swin-T, seeds 42–46 (`queue_ref.txt`, `train_ref.py`) | `outputs/runs/` | Table 3, Fig. 4 |
| 3 | `var.sh` (1.3 h) | Global–regional variant and its ablations, five seeds (`queue_var.txt`, `variant.py`) | `outputs/variant/` | Table 3, Fig. 4 |
| 4 | `leak.sh` (35 min) | Inference cost (`cost.py`), image-level split and three ConvNeXt-T on it, then `leak_eval.py`; afterwards `leak_fair.py` (CPU) | `outputs/runs_naive/`, `outputs/summary/` | Section 4.2, Fig. 3, Table 3 (cost) |
| 5 | `xy.sh` (2.7 h) | YOLO11s baseline (`yolo_prep.py`, `yolo_train.py`), explanations on 1,615 test pairs (`xai_scale.py`), statistics (`xai_eval.py`) and aggregation with the 2×ConvNeXt-T ensemble and paired tests (`aggregate.py`) | `outputs/xai/`, `outputs/summary/` | Tables 3–4, Figs. 4–5 |
| 6 | `ucfprep.sh` (CPU) + `ucf.sh` (3.5 h) | UCF-EL split and audit, zero-shot transfer (`ucf_zeroshot.py`), fine-tuning (`ucf_finetune.py`, `ucf_eval.py`) and explanations under domain shift | `data/prepared/ucf.json`, `outputs/ucf_ft/`, `outputs/xai_ucf/` | Table 5, Fig. 5b |
| 7 | `xq.sh` (CPU, 2 min) | Saliency maps of the examples in Fig. 6 (`xai_examples.py`) | `outputs/xai_examples/` | Fig. 6 |

`agg.sh` re-runs only the aggregation. Figures are then drawn on a CPU with

```bash
python paper/figures/fig_results.py     # Figs. 3, 4, 5
python paper/figures/fig_data.py        # Fig. 2 (reads the raw PVEL-AD images)
python paper/figures/fig_cams.py        # Fig. 6
pdflatex -output-directory paper/figures/out paper/figures/fig_overview.tex   # Fig. 1
```

The figure scripts read the tables from `paper/results/summary/`; to draw them from a new run, copy `outputs/summary/*` there first.

### Recomputing the tables without training

The released predictions are enough to recompute every statistic of the article on a CPU:

```bash
mkdir -p outputs && cp -r paper/results/predictions/* outputs/
find outputs -name "*.jsonl.gz" -exec gunzip {} +
uv run python paper/experiments/aggregate.py        # Table 3, paired tests, ensemble (Fig. 4)
uv run python paper/experiments/leak_fair.py        # Section 4.2, Fig. 3
uv run python paper/experiments/xai_eval.py         # Table 4, Fig. 5a
uv run python paper/experiments/xai_eval.py outputs/xai_ucf xai_ucf   # Fig. 5b
uv run python paper/experiments/ucf_eval.py         # Table 5B
```

The zero-shot logits on UCF-EL (Table 5A) are in `results/summary/ucf_zeroshot_logits.npz`.

## 4. Notes on reproducibility

* Every configuration was trained with seeds 42–46 (three seeds for the image-level split and for fine-tuning on UCF-EL, one for YOLO11s). Data-loader workers and GPU kernels are not bit-wise deterministic, so individual runs can differ slightly from the ones reported; means and paired comparisons should be stable.
* The seed also controls the order of the label-pattern sampler. In the original thesis notebooks that order was fixed to 42 regardless of the training seed.
* For EfficientNet-B0, batch-normalisation statistics are re-estimated on non-augmented training images before every evaluation, including during fine-tuning on UCF-EL.
* `leak_eval.py` also reports AP on the leaked and clean test subsets. These subset APs are **not** comparable (they depend on prevalence and are set to zero for absent classes); the article uses the prevalence-independent analysis of `leak_fair.py`.

## 5. Licence and citation

Code is released under the MIT licence of the repository. PVEL-AD and UCF-EL-Defect belong to their authors and must be obtained from them. If you use this material, please cite the article (reference to be added upon publication).
