# Processed datasets

The directory contains the complete processed Bay Area dataset and its static travel-time graph.

## HDF5 schema

The `data/bayarea.h5` file contains:

| Field | Shape | Description |
|---|---|---|
| `current_state` | `(S, G, 1)` | Station inventory at the beginning of a sample. |
| `future_state` | `(S, G, 8, 2)` | Future arrivals and departures for eight steps. |
| `action_values` | `(A, 4)` | Concatenated rows `[step, origin, destination, count]`. |
| `action_offsets` | `(S + 1,)` | CSR offsets; sample `i` uses rows `offsets[i]:offsets[i+1]`. |

`origin` and `destination` use internal IDs `0..G`. ID `0` is the external-system
virtual node; real stations use IDs `1..G`.

Samples are split chronologically using an 80/10/10 train/validation/test split.

## Dataset sizes

| City | Samples | Real nodes | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|
| Bay Area | 62,169 | 654 | 49,735 | 6,216 | 6,218 |

## Graph schema

The `data/graphs/bayarea.npz` file contains only the arrays used during training:

- `edge_index`: directed station graph edges with zero-based real-station IDs.
- `edge_time_s`: travel time associated with each edge.
- `n_nodes`: number of real stations.
- `city`: dataset key.

This graph is the only geographic input the model receives. The symmetrically normalised
Laplacian of its station subgraph supplies the spectral position of every station, so no
station coordinate is released and none is required to train or evaluate the model.
