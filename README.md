# RoaDreamer: Dream to Dispatch

This repository contains the implementation of **RoaDreamer**, a graph world model that
dreams **R**ebalancing **o**perations **a**cross **D**istricts, together with the benchmark
of recovered dispatch events on which it is trained.

Public satisfaction with urban services depends on the decisions its operator makes at high
frequency, and the impact of each action reaches far beyond the moment it is made. Existing
forecasting and generative methods cannot reveal how the system will evolve once such a
decision takes effect. RoaDreamer answers that question by rolling out the consequence of a
prospective dispatch.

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

RoaDreamer lifts the recurrent state-space design onto the station graph and routes every
dispatch action through a station level and a learned district level, so interventions of
different reach operate at their respective scales.

![RoaDreamer architecture](assets/mainfig.png)

*One rollout step of RoaDreamer from step 0 to step 1. Dispatch actions are injected at the
station level and at a learned district level, a node-wise GRU advances all latent states,
and the decoder outputs form the training losses.*

RoaDreamer lifts the recurrent state-space design onto the station graph. Each dispatch
action is injected at the station level as a directed message weighted by the relocated
count, and the share that crosses a district boundary is deferred to a coarse level whose
districts come from a soft assignment recomputed at every step. A geographic prior derived
from the travel-time graph anchors that assignment, a node-wise GRU advances all latent
states, and the decoders yield the flow and the inventory.

| Component | Role | Code |
|---|---|---|
| `EdgeFlowMessagePassing` | Station-level injection of the OD actions and the directional mass statistics | `roadreamer/model.py` |
| `GeographicPrior` | Spectral position on the travel-time graph plus a learned per-station embedding | `roadreamer/model.py` |
| `DistrictHierarchy` | Soft assignment, the two-level split of every edge, and the assignment regularisers | `roadreamer/model.py` |
| `DistrictGraphBlock`, `DistrictFlowBlock` | Propagation over the coarsened static graph and over the district flow | `roadreamer/model.py` |
| `ZINBDecoder`, `StateDeltaDecoder` | Flow and inventory decoders | `roadreamer/model.py` |
| `RoaDreamer.loss` | Flow term, mass-conserving dynamics term, and balanced KL | `roadreamer/model.py` |

## A New Dataset

The dispatch events of four cities over two years are reconstructed purely from open records
by an extended Edmonds-Karp procedure, with no private data involved.

| City | Stations | Samples | Action Edges |
|---|---:|---:|---:|
| DC | 862 | 62,157 | 4,447,061 |
| Chicago | 2,069 | 62,162 | 3,329,751 |
| NYC | 2,390 | 62,157 | 39,514,193 |
| Bay Area | 654 | 62,169 | 4,254,207 |

Upload limits keep the complete benchmark out of this repository. `data/bayarea.h5` holds
every hundredth sample of the Bay Area part, 622 samples with 42,409 action edges, taken at
a fixed stride so the retained samples still span the whole two years. The schema, the
loader, and the chronological 80/10/10 split are those of the complete file, so a run on the
sample exercises the same code path at a fraction of the cost. See
[data/README.md](data/README.md) for schemas and split sizes.

## Main Results

RoaDreamer outperforms spatio-temporal forecasters, conditional generators, and adapted
world models on every metric in all four cities.

![Main results across four cities](assets/image.png)

## Repository Structure

```text
.
├── assets/
│   ├── mainfig.png         # Architecture figure
│   └── image.png           # Main results table
├── roadreamer/
│   ├── data.py             # HDF5 loading and chronological splits
│   ├── distributions.py    # Distribution helpers
│   ├── experiment.py       # Training, evaluation, metrics, and checkpoints
│   └── model.py            # RoaDreamer architecture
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
minimum learning rate `1e-5`. Gradient norms are clipped at `5.0`.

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
  --resume-checkpoint outputs/bayarea/roadreamer/checkpoint_last.pt
```

The output directory contains `checkpoint_best.pt`, `checkpoint_last.pt`, `metrics.json`,
and `run.log`. Full prediction tensors are written only when `--save-predictions` is set.

### District and geographic options

| Flag | Default | Meaning |
|---|---:|---|
| `--n-districts` | `16` | Number of district slots. |
| `--district-link-weight` | `0.01` | Weight of the link term that draws adjacent stations into one district. |
| `--district-balance-weight` | `0.05` | Weight of the term that discourages empty and dominant districts. |
| `--district-entropy-weight` | `0.001` | Weight of the term that sharpens each membership. |
| `--geo-spectral-dim` | `8` | Number of Laplacian eigenvectors kept as the spectral position. |
| `--geo-embedding-dim` | `16` | Width of the learned per-station embedding. |
| `--geo-strength` | `0.1` | Blending weight of the geographic prior. |

Setting `--geo-strength 0` removes the prior and reduces the assignment to the node states
and the time features alone.

## Evaluation

```bash
python evaluate.py \
  --checkpoint outputs/bayarea/roadreamer/checkpoint_best.pt \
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
- The spectral position is computed once from the static graph and stored as a buffer, so a
  checkpoint reproduces the same geographic prior without recomputing the eigendecomposition.
