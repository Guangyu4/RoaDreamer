# Community Graph-RSSM

This repository contains an anonymous research implementation of a hierarchical graph
recurrent state-space model for multi-step station-level flow forecasting. The release
includes the complete training and evaluation code, unit tests, one processed dataset,
and its static travel-time graph. The single-city release keeps every repository file below
GitHub's regular 100 MB upload limit.

No pretrained checkpoints or experiment logs are included.

## Model overview

The model maintains deterministic and stochastic latent vectors for every real station and
for one virtual external-system node. Each transition combines four graph paths:

1. Node-level propagation on a static travel-time graph.
2. Node-level propagation on the current OD edge-flow graph.
3. Community-level propagation on a dynamically pooled static graph.
4. Community-level propagation on a dynamically pooled OD flow graph.

A time-conditioned soft assignment matrix maps real stations to community slots. Community
message-passing layers share parameters across all slots and are permutation equivariant;
there are no community-index embeddings. Edges touching virtual node `0` remain entirely at
the node level. The learned community residual and flow-partition strength start at zero, so
the initial transition is equivalent to the node-level model.

The recurrent transition uses a shared node-wise GRU. Flow is decoded with a zero-inflated
negative-binomial distribution, while state is produced by a learned nonnegative residual
decoder. Raw OD actions have the form:

```text
[step, origin, destination, count]
```

No dense action tensor or separately engineered `action_raw` feature is used.

## Repository structure

```text
.
├── community_graph_rssm/
│   ├── data.py             # HDF5 loading and chronological splits
│   ├── distributions.py    # Distribution helpers
│   ├── experiment.py       # Training, evaluation, metrics, and checkpoints
│   └── model.py            # Community Graph-RSSM architecture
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

The release contains 62,169 preconstructed Bay Area samples. Every sample contains the current
station state, raw OD actions, and an eight-step arrival/departure target.

| City | Samples | Real nodes |
|---|---:|---:|
| Bay Area | 62,169 | 654 |

See [data/README.md](data/README.md) for schemas and split sizes.

The Bay Area HDF5 file is approximately 91 MiB. OD actions use a lossless compressed CSR
layout so the complete dataset can be committed without Git LFS.

After cloning, verify the files with:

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
  --resume-checkpoint outputs/bayarea/community_graph_rssm/checkpoint_last.pt
```

The output directory contains `checkpoint_best.pt`, `checkpoint_last.pt`, `metrics.json`,
and `run.log`. Full prediction tensors are written only when `--save-predictions` is set.

## Evaluation

```bash
python evaluate.py \
  --checkpoint outputs/bayarea/community_graph_rssm/checkpoint_best.pt \
  --out-dir outputs/evaluation
```

The evaluation command runs the complete model used by the main experiment.

## Tests and code quality

```bash
python -m unittest discover -s tests -v
ruff check .
black --check .
```

The tests cover edge-order and padding invariance, invalid actions, community permutation
equivariance, virtual-node handling, zero-initialized community equivalence, stochastic and
deterministic rollout behavior, ZINB stability, graph preprocessing, checkpoint validation,
and end-to-end loss/backpropagation shapes.

## Reproducibility notes

- Random seed defaults to `233`.
- Samples are split chronologically in an 80/10/10 ratio.
- Training data are shuffled within the training split each epoch.
- Validation NRMSE selects the best checkpoint.
- Test metrics are computed after restoring the best validation checkpoint.
- Deterministic evaluation uses the prior mean; stochastic rollout is available through the
  model API with `sample=True`.
