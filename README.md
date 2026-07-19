# DreamTS: Dreaming at Two Scales

This repository contains the implementation of **DreamTS**
(**Dream**ing at **T**wo **S**cales), a graph world model for high-frequency urban
dispatch, introduced in the AAAI 2027 submission
*Dreaming at Two Scales: A Graph World Model for High-Frequency Urban Dispatch*.

![DreamTS architecture](assets/mainfig.png)

*One rollout step of DreamTS from step 0 to step 1. Dispatch actions are injected at the
station level and at a learned community level, a node-wise GRU advances all latent states,
and the decoder outputs form the training losses.*

## Overview

High-frequency dispatch decisions, such as rebalancing a bike-sharing system, keep
reshaping a city long after each intervention is issued. Forecasting models leave the
action outside their inputs, and conditional generators never observe the state the system
currently occupies. DreamTS instead rolls the system forward from its current state under
the actions a decision maker contemplates.

The model lifts the recurrent state-space design onto the station graph and splits every
dispatch action between two scales.

- **Station level.** Each OD dispatch edge builds a directed message between its endpoint
  embeddings, and every station aggregates its incoming and outgoing messages weighted by
  the dispatched count, on top of a static travel-time backbone.
- **Community level.** A soft assignment, recomputed at every step from the station
  embeddings and periodic time features, groups stations into communities. A learnable gate
  splits each dispatch edge into its intra-community part, injected among the stations, and
  its inter-community part, injected on a coarsened flow between communities, so the sparse
  relocations that bridge distant regions are not diluted by dense local traffic.

A Transformer encoder maps the initial inventory into per-node embeddings, and the graph is
augmented with a transit buffer node that holds bikes collected but not yet delivered. At
every step a diagonal Gaussian prior produces a stochastic latent per node, with a
posterior additionally conditioning on the node observation during training, and a shared
node-wise GRU carries all states to the next step. Flow is decoded with a zero-inflated
negative-binomial distribution, the inventory decoder is anchored to the flow conservation
identity, and a balanced KL term regularises the latent.

## Main Results

DreamTS is evaluated on twenty-four months of operation in Washington, D.C., Chicago, New
York City, and the Bay Area, against three families of baselines, namely spatio-temporal
forecasters (STGCN, AGCRN, STSSL, STResNet, STEVE, MegaCRN, STAEformer, HimNet),
conditional generators (T2S, VerbalTS, Diffusion-TS, Net-Ev²), and adapted world models
(Dreamer, TD-MPC2, DIAMOND). Metrics are the Euclidean distance (ED), the Jensen-Shannon
divergence (JSD), and the normalised root mean squared error (NRMSE). DreamTS improves all
metrics in every city.

<!-- TODO: save a screenshot of the main results table as assets/main_results.png,
     then replace this whole comment block with the single line:
![Main results across four cities](assets/main_results.png)
-->

## Release Scope

This release contains the complete training and evaluation code of the world model, unit
tests, the processed Bay Area dataset, and its static travel-time graph. The single-city
release keeps every repository file below GitHub's regular 100 MB upload limit. No
pretrained checkpoints or experiment logs are included, and the reinforcement-learning
dispatch agent described in the paper is not part of this code release.

## Repository Structure

```text
.
├── assets/
│   └── mainfig.png         # Architecture figure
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

## Data

The release contains 62,169 preconstructed Bay Area samples. Every sample pairs the current
station state with the raw OD dispatch actions and an eight-step arrival/departure target.
Raw OD actions have the form

```text
[step, origin, destination, count]
```

where internal node ID `0` is the transit-buffer virtual node and real stations use IDs
`1..G`.

| City | Samples | Real nodes |
|---|---:|---:|
| Bay Area | 62,169 | 654 |

See [data/README.md](data/README.md) for schemas and split sizes. The Bay Area HDF5 file is
approximately 91 MiB. OD actions use a lossless compressed CSR layout so the complete
dataset can be committed without Git LFS.

After cloning, verify the files with

```bash
sha256sum -c data/SHA256SUMS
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

## Tests and Code Quality

```bash
python -m unittest discover -s tests -v
ruff check .
black --check .
```

The tests cover edge-order and padding invariance, invalid actions, community permutation
equivariance, virtual-node handling, zero-initialized community equivalence, stochastic and
deterministic rollout behavior, ZINB stability, graph preprocessing, checkpoint validation,
and end-to-end loss/backpropagation shapes.

## Reproducibility Notes

- Random seed defaults to `233`.
- Samples are split chronologically in an 80/10/10 ratio.
- Training data are shuffled within the training split each epoch.
- Validation NRMSE selects the best checkpoint.
- Test metrics are computed after restoring the best validation checkpoint.
- Deterministic evaluation uses the prior mean; stochastic rollout is available through the
  model API with `sample=True`.
