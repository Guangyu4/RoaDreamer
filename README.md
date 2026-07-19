# DreamTS: Dreaming at Two Scales

This repository contains the implementation of **DreamTS**
(**Dream**ing at **T**wo **S**cales), a graph world model for high-frequency urban
dispatch.

## A New Task

Given the current inventory $s_0$ and a prospective dispatch sequence
$\mathcal{A}_{0:H-1}$, where each action $(o, d, c)$ relocates $c$ bikes from station $o$
to station $d$, the world model $\mathcal{M}$ rolls out the resulting user flow over $H$
steps,

$$
\mathcal{M}\colon \bigl(s_0,\,\mathcal{A}_{0:H-1}\bigr)
\;\longmapsto\; z_{1:H}
\;\longmapsto\; p\bigl(f_{1:H}\bigr),
$$

where $z_{1:H}$ is the inferred latent trajectory and
$f_{1:H}\in\mathbb{R}_{\ge 0}^{H\times N\times 2}$ collects the arrivals and departures at
every station.

## A New Method

DreamTS lifts the recurrent state-space design onto the station graph and injects every
dispatch action at the station level and at a learned community level.

![DreamTS architecture](assets/mainfig.png)

*One rollout step of DreamTS from step 0 to step 1. Dispatch actions are injected at the
station level and at a learned community level, a node-wise GRU advances all latent states,
and the decoder outputs form the training losses.*

## A New Dataset

The dispatch events of four cities over two years are reconstructed purely from open
records by an extended Edmonds-Karp procedure, with no private data involved. This
repository releases the processed Bay Area part.

| City | Stations | Samples | Action Edges |
|---|---:|---:|---:|
| DC | 862 | 62,157 | 4,447,061 |
| Chicago | 2,069 | 62,162 | 3,329,751 |
| NYC | 2,390 | 62,157 | 39,514,193 |
| Bay Area | 654 | 62,169 | 4,254,207 |

See [data/README.md](data/README.md) for schemas and split sizes.

## Main Results

DreamTS outperforms spatio-temporal forecasters, conditional generators, and adapted world
models on every metric in all four cities.

![Main results across four cities](assets/image.png)

## Repository Structure

```text
.
├── assets/
│   ├── mainfig.png         # Architecture figure
│   └── image.png           # Main results table
├── dreamts/
│   ├── data.py             # HDF5 loading and chronological splits
│   ├── distributions.py    # Distribution helpers
│   ├── experiment.py       # Training, evaluation, metrics, and checkpoints
│   └── model.py            # DreamTS architecture
├── data/
│   ├── graphs/             # Static travel-time graphs
│   ├── bayarea.h5          # Complete Bay Area dataset
│   ├── README.md
│   └── SHA256SUMS
├── tests/
│   └── test_model.py
├── train.py
├── evaluate.py
├── requirements.txt
└── pyproject.toml
```

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

For an editable installation:

```bash
pip install -e .
```

## Training

The default configuration uses AdamW, an initial learning rate of `3e-4`, batch size `64`,
at most `50` epochs, and early stopping after `8` stale validation epochs. The learning-rate
scheduler is `ReduceLROnPlateau` on validation NRMSE with factor `0.5`, patience `3`, and
minimum learning rate `1e-5`.

Train on Bay Area:

```bash
python train.py \
  --city bayarea \
  --data-dir data \
  --graph-dir data/graphs \
  --out-dir outputs
```

Use `--batch-size` and `--eval-batch-size` to adapt memory usage. CUDA AMP is enabled by
default when a CUDA device is selected. Add `--no-amp` to disable it.

Resume from the last checkpoint:

```bash
python train.py \
  --city bayarea \
  --data-dir data \
  --graph-dir data/graphs \
  --out-dir outputs \
  --resume-checkpoint outputs/bayarea/dreamts/checkpoint_last.pt
```

The output directory contains `checkpoint_best.pt`, `checkpoint_last.pt`, `metrics.json`,
and `run.log`. Full prediction tensors are written only when `--save-predictions` is set.

## Evaluation

```bash
python evaluate.py \
  --checkpoint outputs/bayarea/dreamts/checkpoint_best.pt \
  --out-dir outputs/evaluation
```

The evaluation command runs the complete model used by the main experiment.

## Reproducibility Notes

- Random seed defaults to `233`.
- Samples are split chronologically in an 80/10/10 ratio.
- Training data are shuffled within the training split each epoch.
- Validation NRMSE selects the best checkpoint.
- Test metrics are computed after restoring the best validation checkpoint.
- Deterministic evaluation uses the prior mean; stochastic rollout is available through the
  model API with `sample=True`.
