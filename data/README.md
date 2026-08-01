# Processed datasets

The directory contains a subsample of the processed Bay Area dataset and its static
travel-time graph. Upload limits keep the complete file out of the repository, so
`data/bayarea.h5` retains every hundredth sample at a fixed stride and still spans the
whole two years.

## HDF5 schema

The `data/bayarea.h5` file contains:

| Field | Shape | Description |
|---|---|---|
| `current_state` | `(S, G, 1)` | Station inventory at the beginning of a sample. |
| `future_state` | `(S, G, 8, 2)` | Future arrivals and departures for eight steps. |
| `action_values` | `(A, 4)` | Concatenated rows `[step, origin, destination, count]`. |
| `action_offsets` | `(S + 1,)` | CSR offsets; sample `i` uses rows `offsets[i]:offsets[i+1]`. |
| `source_s` | `(S,)` | Absolute time index of every retained sample. |

The `source_s` dataset carries the time index because the retained samples are no longer
consecutive. A complete file omits it, and the loader then derives the index from the
sample position and the `source_start_offset` attribute.

`origin` and `destination` use internal IDs `0..G`. ID `0` is the external-system
virtual node; real stations use IDs `1..G`.

Samples are split chronologically using an 80/10/10 train/validation/test split.

## Dataset sizes

| City | Samples | Real nodes | Action rows | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|---:|
| Bay Area, complete | 62,169 | 654 | 4,254,207 | 49,735 | 6,216 | 6,218 |
| Bay Area, released sample | 622 | 654 | 42,409 | 497 | 62 | 63 |

## Graph schema

The `data/graphs/bayarea.npz` file contains only the arrays used during training:

- `edge_index`: directed station graph edges with zero-based real-station IDs.
- `edge_time_s`: travel time associated with each edge.
- `n_nodes`: number of real stations.
- `city`: dataset key.

The symmetrically normalised Laplacian of the station subgraph supplies the spectral
position of every station used by the geographic prior.
