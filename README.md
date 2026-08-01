# RoaDreamer: Dream to Dispatch

This repository contains the implementation of **RoaDreamer**, a graph world model that
dreams **R**ebalancing **o**perations **a**cross **D**istricts, together with the benchmark
of recovered dispatch events on which it is trained.

Public satisfaction with urban services depends on the decisions its operator makes at high
frequency, and the impact of each action reaches far beyond the moment it is made. Existing
forecasting and generative methods cannot reveal how the system will evolve once such a
decision takes effect. RoaDreamer answers that question by rolling out the consequence of a
prospective dispatch, and **RoaD-Agent** turns those imagined rollouts into dispatch
policies.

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

### Injecting actions between stations

For each active edge $e=(o,d,c)$ a directed message is built from its endpoints, where the
flags $\iota_e$ separate genuine relocations from exchanges with the transit buffer node,

$$
m_e=\phi_{\mathrm{e}}\bigl([\,h_t^{o}\,\|\,h_t^{d}\,\|\,\iota_e\,]\bigr),
\qquad \iota_e=\bigl(\mathbb{1}[o{=}0],\,\mathbb{1}[d{=}0]\bigr).
$$

Each node aggregates its incoming and outgoing messages into $u_i^{\mathrm{in}}$ and
$u_i^{\mathrm{out}}$, two means weighted by the dispatched count, and the directional mass
statistics $r_i$ enter as $\log(1+r_i)$,

$$
a_t^{i}=[\,u_i^{\mathrm{in}}\,\|\,u_i^{\mathrm{out}}\,\|\,\log(1{+}r_i)\,],
\qquad
\tilde h_t^{i}=\mathrm{LN}\Bigl(h_t^{i}+\phi_{\mathrm{u}}\bigl([\,h_t^{i}\,\|\,a_t^{i}\,]\bigr)\Bigr).
$$

Implemented by `EdgeFlowMessagePassing` in `roadreamer/model.py`.

### Forming the districts

A geographic prior anchors the soft assignment. Its topological component is read from the
symmetrically normalised Laplacian of the static travel-time graph,

$$
L=I-\mathrm{Deg}(W)^{-1/2}\,W\,\mathrm{Deg}(W)^{-1/2},
\qquad
P=[\,v_2,\dots,v_{K+1}\,]\in\mathbb{R}^{N\times K},
$$

where $v_j$ is the eigenvector of the $j$-th smallest eigenvalue of $L$ and the trivial
$v_1$ is excluded, so the row $P_i$ places station $i$ along the $K$ smoothest modes of the
road network. The descriptor $g_i$ joins this fixed spectral position with a per-station
embedding $\omega_i$ that trains with the model, an encoder $\phi_{\mathrm{geo}}$ maps
$g_i$ to the node width, and a small weight $\alpha$ blends the prior into the state,

$$
g_i=[\,P_i\,\|\,\omega_i\,],
\qquad
\hat h_t^{i}=h_t^{i}+\alpha\,\phi_{\mathrm{geo}}(g_i).
$$

A shared head then predicts the membership over $C$ districts from the augmented states and
the periodic time features $\tau_t$,

$$
S_t=\operatorname{softmax}\bigl(\psi([\,\hat h_t^{\mathcal{V}}\,\|\,\tau_t\,]))\in[0,1]^{N\times C}.
$$

The transit buffer node is excluded from $S_t$. Implemented by `GeographicPrior` and
`DistrictHierarchy` in `roadreamer/model.py`.

> **Deviation from the paper.** The paper writes the descriptor as
> $g_i=[\,\ell_i\,\|\,P_i\,\|\,\omega_i\,]$, whose first part $\ell_i$ holds the
> standardised station coordinates. Releasing coordinates would identify the individual
> docks of each city, so this implementation derives the whole geographic component from
> the released travel-time adjacency and omits $\ell_i$. No further input is required, and
> the spectral position already encodes the layout of the road network. This is the only
> place where the released code departs from the formulation of the paper.

### Injecting actions between districts

Writing $\pi_e=\sum_{k} S_t[o,k]\,S_t[d,k]$ for the probability that an edge stays inside a
district, a learnable gate $\beta\in[0,1]$ reduces the count injected at the station level
to $c\bigl(1-\beta(1-\pi_e)\bigr)$ and defers the withdrawn share to the district flow,

$$
F_{\mathrm{dis}}[k,l]=\beta\sum_{(o,d,c)\in\mathcal{A}_t} c\,S_t[o,k]\,S_t[d,l],
\qquad k\neq l .
$$

The static graph is coarsened by the same memberships into
$W_{\mathrm{dis}}=S_t^\top W S_t$, the two matrices form the mixed district graph
$\mathcal{G}_t$, and the output of the chained blocks returns to the stations through
$S_t$,

$$
\bar h_t^{\mathcal{V}}=\tilde h_t^{\mathcal{V}}
+\rho\bigl(S_t\,\phi_{\mathrm{dis}}(S_t^{\top} h_t^{\mathcal{V}},\,\mathcal{G}_t)\bigr),
$$

where $\rho$ is initialised at zero so the district pathway takes effect gradually.
Implemented by `DistrictGraphBlock`, `DistrictFlowBlock`, and `DistrictHierarchy`.

### Assignment regularisers

Three terms act on $\pi_{ij}=\sum_{k} S_t[i,k]S_t[j,k]$ and are added to the objective with
the weights `0.01`, `0.05`, and `0.001`,

$$
\mathcal{L}_{\mathrm{link}}
=\tfrac{1}{2}\Bigl(-\operatorname*{mean}_{(i,j)\in\mathcal{P}}\log \pi_{ij}
-\operatorname*{mean}_{(i,j)\in\mathcal{N}}\log(1-\pi_{ij})\Bigr),
$$

$$
\mathcal{L}_{\mathrm{bal}}=\sum_{k=1}^{C}\Bigl(\bar u_k-\tfrac{1}{C}\Bigr)^{2},
\qquad
\mathcal{L}_{\mathrm{sharp}}=-\operatorname*{mean}_{i}\sum_{k=1}^{C} S_t[i,k]\log S_t[i,k].
$$

The positive set $\mathcal{P}$ collects the pairs joined by an edge of the static graph and
the negative set $\mathcal{N}$ draws an equal number of non-adjacent pairs under a fixed
seed. Implemented by `DistrictHierarchy.regularization`.

### Learning objective

A flow term scores the ZINB decoder under both latents and adds a point loss on the observed
counts, a dynamics term supervises the inventory decoder against the mass-conserving
reference $s_{t+1}=s_t+f_t^{\mathrm{in}}-f_t^{\mathrm{out}}+\delta_t$, and a balanced KL
regularises the latent,

$$
\mathcal{L}=\mathcal{L}_{\mathrm{flow}}
+\lambda_{\mathrm{dyn}}\mathcal{L}_{\mathrm{dyn}}
+\lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}} .
$$

Implemented by `RoaDreamer.loss`.

## A New Dataset

The dispatch events of four cities over two years are reconstructed purely from open records
by an extended Edmonds-Karp procedure, with no private data involved. This repository
releases the processed Bay Area part.

| City | Stations | Samples | Action Edges |
|---|---:|---:|---:|
| DC | 862 | 62,157 | 4,447,061 |
| Chicago | 2,069 | 62,162 | 3,329,751 |
| NYC | 2,390 | 62,157 | 39,514,193 |
| Bay Area | 654 | 62,169 | 4,254,207 |

See [data/README.md](data/README.md) for schemas and split sizes.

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
| `--n-districts` | `16` | Number of district slots $C$. |
| `--district-link-weight` | `0.01` | Weight of $\mathcal{L}_{\mathrm{link}}$. |
| `--district-balance-weight` | `0.05` | Weight of $\mathcal{L}_{\mathrm{bal}}$. |
| `--district-entropy-weight` | `0.001` | Weight of $\mathcal{L}_{\mathrm{sharp}}$. |
| `--geo-spectral-dim` | `8` | Number of Laplacian eigenvectors $K$. |
| `--geo-embedding-dim` | `16` | Width of the per-station embedding $\omega_i$. |
| `--geo-strength` | `0.1` | Blending weight $\alpha$ of the geographic prior. |

Setting `--geo-strength 0` removes the prior and reduces the assignment to the node states
and the time features alone.

## Evaluation

```bash
python evaluate.py \
  --checkpoint outputs/bayarea/roadreamer/checkpoint_best.pt \
  --out-dir outputs/evaluation
```

The evaluation command runs the complete model used by the main experiment.

## Dispatch Policies

The trained world model serves as the environment of a closed loop in which **RoaD-Agent**
is post-trained. Every parameter of RoaDreamer is frozen, the agent proposes relocations in
the same row format `[step, origin, destination, count]` that the world model consumes, the
model advances one step and decodes the outcome, and a reward penalises unmet pickups,
returns blocked by full docks, inventories outside the safe interval, and dispatch expense.
PPO optimises an actor and a value critic over the eight imagined steps of the horizon, and
no gradient flows into the frozen model. The agent code is not part of this release.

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
