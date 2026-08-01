#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import h5py
import numpy as np
import torch

from .data import BatchLoader, h5_path, read_action_rows, source_time_index, split_ranges
from .model import ARCHITECTURE, SCHEMA_VERSION, RoaDreamer

ROOT = Path(__file__).resolve().parent
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class Tee:
    def __init__(self, *files) -> None:
        self.files = files

    def write(self, data: str) -> None:
        for file in self.files:
            file.write(data)
            file.flush()

    def flush(self) -> None:
        for file in self.files:
            file.flush()


class ScalarScaler:
    def __init__(self, mean: float, std: float) -> None:
        self.mean_np = np.asarray([mean], dtype=np.float32)
        self.std_np = np.asarray([max(float(std), 1e-6)], dtype=np.float32)
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None

    def to(self, device: torch.device) -> ScalarScaler:
        self.mean = torch.from_numpy(self.mean_np).to(device)
        self.std = torch.from_numpy(self.std_np).to(device)
        return self

    def transform_torch(self, value: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            raise RuntimeError("scaler must be moved to a device before use")
        return (value - self.mean) / self.std

    def inverse_torch(self, value: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            raise RuntimeError("scaler must be moved to a device before use")
        return value * self.std + self.mean


class ChannelScaler:
    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean_np = np.asarray(mean, dtype=np.float32)
        self.std_np = np.maximum(np.asarray(std, dtype=np.float32), 1e-6)
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None

    def to(self, device: torch.device) -> ChannelScaler:
        self.mean = torch.from_numpy(self.mean_np).to(device)
        self.std = torch.from_numpy(self.std_np).to(device)
        return self

    def transform_torch(self, value: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            raise RuntimeError("scaler must be moved to a device before use")
        shape = (1,) * (value.ndim - 1) + (self.mean.shape[0],)
        return (value - self.mean.reshape(shape)) / self.std.reshape(shape)

    def inverse_torch(self, value: torch.Tensor) -> torch.Tensor:
        if self.mean is None or self.std is None:
            raise RuntimeError("scaler must be moved to a device before use")
        shape = (1,) * (value.ndim - 1) + (self.mean.shape[0],)
        return value * self.std.reshape(shape) + self.mean.reshape(shape)

    def inverse_numpy(self, value: np.ndarray) -> np.ndarray:
        shape = (1,) * (value.ndim - 1) + (self.mean_np.shape[0],)
        return value * self.std_np.reshape(shape) + self.mean_np.reshape(shape)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_runtime_threads(num_threads: int) -> None:
    if num_threads <= 0:
        return
    for key in THREAD_ENV_VARS:
        os.environ[key] = str(int(num_threads))
    torch.set_num_threads(int(num_threads))
    try:
        torch.set_num_interop_threads(max(1, min(2, int(num_threads))))
    except RuntimeError:
        pass


def jsonable_args(args: argparse.Namespace) -> dict:
    return {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }


def setup_logging(out_dir: Path, *, append: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(out_dir / "run.log", "a" if append else "w", buffering=1)
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)


def tensor_from_numpy(value: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(value)).to(device, non_blocking=True).float()


def current_to_model(current_state: np.ndarray | torch.Tensor) -> torch.Tensor:
    value = (
        torch.from_numpy(current_state) if isinstance(current_state, np.ndarray) else current_state
    )
    value = value.float()
    return value[:, :, 0].contiguous() if value.ndim == 3 else value.contiguous()


def future_to_model_np(future_state: np.ndarray) -> np.ndarray:
    return np.asarray(future_state, dtype=np.float32).transpose(0, 2, 1, 3).copy()


def model_to_h5_shape(value: np.ndarray) -> np.ndarray:
    if value.ndim == 3:
        return value[:, :, :, None].transpose(0, 2, 1, 3)
    if value.ndim == 4:
        return value.transpose(0, 2, 1, 3)
    raise ValueError(f"expected (B,H,G) or (B,H,G,C), got {value.shape}")


def coalesce_action_rows(rows: np.ndarray, n_nodes: int, horizon: int) -> np.ndarray:
    array = np.asarray(rows, dtype=np.int64).reshape(-1, 4)
    if array.size == 0:
        return np.empty((0, 4), dtype=np.int32)
    step, origin, destination, count = array.T
    valid = (
        (step >= 0)
        & (step < int(horizon))
        & (origin >= 0)
        & (origin <= int(n_nodes))
        & (destination >= 0)
        & (destination <= int(n_nodes))
        & (count >= 0)
    )
    if not np.all(valid):
        bad = array[~valid][0].tolist()
        raise ValueError(
            f"invalid action row {bad}; expected step 0..{horizon - 1}, node 0..{n_nodes}, count >= 0"
        )
    array = array[count > 0]
    if array.size == 0:
        return np.empty((0, 4), dtype=np.int32)
    keys = array[:, :3]
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    totals = np.zeros(unique.shape[0], dtype=np.int64)
    np.add.at(totals, inverse, array[:, 3])
    result = np.concatenate([unique, totals[:, None]], axis=1)
    if result[:, 3].max(initial=0) > np.iinfo(np.int32).max:
        raise OverflowError("coalesced action count exceeds int32")
    return result.astype(np.int32)


def decode_action_rows_batch(values, n_nodes: int, horizon: int) -> list[np.ndarray]:
    rows = []
    for item in values:
        array = np.asarray(item, dtype=np.int32)
        if array.size % 4 != 0:
            raise ValueError("action row entry length is not divisible by 4")
        rows.append(coalesce_action_rows(array.reshape(-1, 4), n_nodes, horizon))
    return rows


def rows_to_object_array(rows: list[np.ndarray]) -> np.ndarray:
    output = np.empty(len(rows), dtype=object)
    for index, item in enumerate(rows):
        output[index] = item
    return output


def action_rows_batch_to_tensor(values, device: torch.device) -> torch.Tensor:
    rows = list(values)
    max_rows = max((np.asarray(item).reshape(-1, 4).shape[0] for item in rows), default=0)
    output = torch.zeros(len(rows), max(1, max_rows), 4, dtype=torch.float32, device=device)
    for index, item in enumerate(rows):
        array = np.asarray(item, dtype=np.int32).reshape(-1, 4)
        if array.size:
            output[index, : array.shape[0]] = torch.from_numpy(array).to(
                device=device, dtype=torch.float32
            )
    return output


def edge_delta_numpy(rows: np.ndarray, n_nodes: int, horizon: int) -> np.ndarray:
    delta = np.zeros((horizon, n_nodes), dtype=np.float32)
    if rows.size == 0:
        return delta
    step, origin, destination, count = rows.T
    origin_mask = origin > 0
    destination_mask = destination > 0
    np.add.at(
        delta, (step[origin_mask], origin[origin_mask] - 1), -count[origin_mask].astype(np.float32)
    )
    np.add.at(
        delta,
        (step[destination_mask], destination[destination_mask] - 1),
        count[destination_mask].astype(np.float32),
    )
    return delta


def rollout_target_states_numpy(
    current_state: np.ndarray,
    target_flow: np.ndarray,
    action_rows: np.ndarray,
    n_nodes: int,
    horizon: int,
) -> np.ndarray:
    states = np.empty((current_state.shape[0], horizon, n_nodes), dtype=np.float32)
    state = np.asarray(current_state, dtype=np.float32).copy()
    for batch_index, rows in enumerate(action_rows):
        delta = edge_delta_numpy(np.asarray(rows, dtype=np.int32).reshape(-1, 4), n_nodes, horizon)
        sample_state = state[batch_index].copy()
        for step in range(horizon):
            sample_state = np.maximum(
                sample_state
                + target_flow[batch_index, step, :, 0]
                - target_flow[batch_index, step, :, 1]
                + delta[step],
                0.0,
            )
            states[batch_index, step] = sample_state
    return states


def make_loader(
    args: argparse.Namespace,
    split: str,
    *,
    batch_size: int | None = None,
    shuffle: bool = False,
    seed: int | None = None,
) -> BatchLoader:
    return BatchLoader(
        h5_path(args.data_dir, args.city),
        split=split,
        batch_size=batch_size or args.batch_size,
        shuffle=shuffle,
        seed=args.seed if seed is None else seed,
        fields=("current_state", "future_state", "action"),
        as_torch=False,
    )


class StreamWMLoader:
    def __init__(self, base: BatchLoader) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __iter__(self):
        for batch in self.base:
            rows = decode_action_rows_batch(batch["action"], self.base.n_nodes, self.base.horizon)
            yield {
                "current_state": np.asarray(batch["current_state"], dtype=np.float32)[:, :, 0],
                "action_rows": rows_to_object_array(rows),
                "target_flow": future_to_model_np(batch["future_state"]),
                "sample_index": batch["sample_index"],
                "source_s": batch["source_s"],
                "city": batch["city"],
                "split": batch["split"],
            }


class MemoryWMLoader:
    def __init__(
        self, data: dict, *, split: str, batch_size: int, shuffle: bool, seed: int
    ) -> None:
        self.data = data
        self.split = split
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)

    def __len__(self) -> int:
        return (self.data["current_state"].shape[0] + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = np.arange(self.data["current_state"].shape[0], dtype=np.int64)
        if self.shuffle:
            np.random.default_rng(self.seed).shuffle(order)
        for start in range(0, order.size, self.batch_size):
            positions = order[start : start + self.batch_size]
            yield {
                "current_state": self.data["current_state"][positions],
                "action_rows": self.data["action_rows"][positions],
                "target_flow": self.data["target_flow"][positions],
                "sample_index": self.data["sample_index"][positions],
                "source_s": self.data["source_s"][positions],
                "city": self.data["city"],
                "split": self.split,
            }


def load_split_to_memory(args: argparse.Namespace, split: str) -> dict:
    path = h5_path(args.data_dir, args.city)
    with h5py.File(path, "r") as handle:
        split_range = split_ranges(int(handle["current_state"].shape[0]))[split]
        sample_slice = slice(split_range.start, split_range.stop)
        n_nodes = int(handle["current_state"].shape[1])
        horizon = int(handle.attrs.get("horizon", handle["future_state"].shape[2]))
        current = np.asarray(handle["current_state"][sample_slice], dtype=np.float32)[:, :, 0]
        target_flow = future_to_model_np(
            np.asarray(handle["future_state"][sample_slice], dtype=np.float32)
        )
        rows = decode_action_rows_batch(read_action_rows(handle, sample_slice), n_nodes, horizon)
        source_offset = int(handle.attrs.get("source_start_offset", 0))
        source_index = (
            np.asarray(handle["source_s"][:], dtype=np.int64) if "source_s" in handle else None
        )
        city = str(handle.attrs.get("city", args.city))
    sample_index = np.arange(split_range.start, split_range.stop, dtype=np.int64)
    print(
        f"[model] preloaded {args.city}/{split}: samples={sample_index.size} current={current.shape} flow={target_flow.shape}",
        flush=True,
    )
    return {
        "current_state": current,
        "action_rows": rows_to_object_array(rows),
        "target_flow": target_flow,
        "sample_index": sample_index,
        "source_s": source_time_index(sample_index, source_index, source_offset),
        "city": city,
    }


def build_memory_cache(args: argparse.Namespace) -> dict[str, dict] | None:
    if args.no_cache_data:
        return None
    return {split: load_split_to_memory(args, split) for split in ("train", "val", "test")}


def iter_batches(
    args: argparse.Namespace,
    split: str,
    *,
    memory_cache: dict[str, dict] | None,
    batch_size: int | None = None,
    shuffle: bool = False,
    seed: int | None = None,
):
    effective_seed = args.seed if seed is None else int(seed)
    if memory_cache is not None:
        return MemoryWMLoader(
            memory_cache[split],
            split=split,
            batch_size=batch_size or args.batch_size,
            shuffle=shuffle,
            seed=effective_seed,
        )
    return StreamWMLoader(
        make_loader(args, split, batch_size=batch_size, shuffle=shuffle, seed=effective_seed)
    )


def fit_scalers(
    args: argparse.Namespace, memory_cache: dict[str, dict] | None
) -> tuple[ScalarScaler, ChannelScaler]:
    state_sum = state_sum2 = 0.0
    state_count = 0
    flow_sum = np.zeros(2, dtype=np.float64)
    flow_sum2 = np.zeros(2, dtype=np.float64)
    flow_count = 0
    loader = iter_batches(
        args, "train", memory_cache=memory_cache, batch_size=args.scaler_batch_size, shuffle=False
    )
    for batch_index, batch in enumerate(loader):
        if args.max_scaler_batches and batch_index >= args.max_scaler_batches:
            break
        current = np.asarray(batch["current_state"], dtype=np.float32)
        flow = np.asarray(batch["target_flow"], dtype=np.float32)
        states = rollout_target_states_numpy(
            current, flow, batch["action_rows"], current.shape[1], flow.shape[1]
        )
        state_sum += float(current.sum(dtype=np.float64) + states.sum(dtype=np.float64))
        state_sum2 += float(
            np.square(current).sum(dtype=np.float64) + np.square(states).sum(dtype=np.float64)
        )
        state_count += int(current.size + states.size)
        flat_flow = flow.reshape(-1, 2).astype(np.float64, copy=False)
        flow_sum += flat_flow.sum(axis=0)
        flow_sum2 += np.square(flat_flow).sum(axis=0)
        flow_count += flat_flow.shape[0]
    state_mean = state_sum / max(state_count, 1)
    state_std = np.sqrt(max(state_sum2 / max(state_count, 1) - state_mean**2, 1e-4))
    flow_mean = flow_sum / max(flow_count, 1)
    flow_std = np.sqrt(np.maximum(flow_sum2 / max(flow_count, 1) - np.square(flow_mean), 1e-4))
    print(
        f"[data] state_mean={state_mean:.6f} state_std={state_std:.6f} flow_mean={flow_mean.tolist()} flow_std={flow_std.tolist()}",
        flush=True,
    )
    return ScalarScaler(state_mean, state_std), ChannelScaler(flow_mean, flow_std)


def _district_link_edges(
    src: np.ndarray, dst: np.ndarray, n_nodes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    undirected = {
        (min(int(s), int(d)), max(int(s), int(d))) for s, d in zip(src, dst, strict=False) if s != d
    }
    positive_pairs = sorted(undirected)
    positive = (
        torch.tensor(positive_pairs, dtype=torch.long).t().contiguous()
        if positive_pairs
        else torch.empty(2, 0, dtype=torch.long)
    )
    rng = np.random.default_rng(233)
    negative_pairs: set[tuple[int, int]] = set()
    all_pair_count = n_nodes * (n_nodes - 1) // 2
    target_count = min(len(positive_pairs), max(0, all_pair_count - len(undirected)))
    while len(negative_pairs) < target_count:
        draw_count = max(1024, (target_count - len(negative_pairs)) * 2)
        left = rng.integers(0, n_nodes, size=draw_count)
        right = rng.integers(0, n_nodes, size=draw_count)
        for a, b in zip(left, right, strict=False):
            if a == b:
                continue
            pair = (min(int(a), int(b)), max(int(a), int(b)))
            if pair not in undirected:
                negative_pairs.add(pair)
                if len(negative_pairs) == target_count:
                    break
    negative_list = sorted(negative_pairs)
    negative = (
        torch.tensor(negative_list, dtype=torch.long).t().contiguous()
        if negative_list
        else torch.empty(2, 0, dtype=torch.long)
    )
    return positive, negative


def load_static_graph(
    graph_path: Path, n_nodes: int, top_k: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with np.load(graph_path, allow_pickle=False) as graph:
        graph_nodes = int(np.asarray(graph["n_nodes"]).item())
        if graph_nodes != n_nodes:
            raise ValueError(f"graph node mismatch: graph={graph_nodes} dataset={n_nodes}")
        edge_index = np.asarray(graph["edge_index"], dtype=np.int64)
        edge_time = np.asarray(graph["edge_time_s"], dtype=np.float32)
    src, dst = edge_index
    valid = (
        np.isfinite(edge_time)
        & (edge_time > 0)
        & (src >= 0)
        & (src < n_nodes)
        & (dst >= 0)
        & (dst < n_nodes)
    )
    src, dst, edge_time = src[valid], dst[valid], edge_time[valid]
    order = np.lexsort((edge_time, dst))
    sorted_dst = dst[order]
    keep_indices = []
    for destination in range(n_nodes):
        start = int(np.searchsorted(sorted_dst, destination, side="left"))
        stop = int(np.searchsorted(sorted_dst, destination, side="right"))
        keep_indices.append(order[start : min(stop, start + top_k)])
    selected = np.concatenate(keep_indices) if keep_indices else np.empty(0, dtype=np.int64)
    src, dst, edge_time = src[selected], dst[selected], edge_time[selected]
    link_positive, link_negative = _district_link_edges(src, dst, n_nodes)
    median_time = float(np.median(edge_time)) if edge_time.size else 1.0
    weights = np.clip(median_time / np.maximum(edge_time, 1.0), 0.05, 10.0).astype(np.float32)

    internal_src = src + 1
    internal_dst = dst + 1
    self_nodes = np.arange(n_nodes + 1, dtype=np.int64)
    internal_src = np.concatenate([internal_src, self_nodes])
    internal_dst = np.concatenate([internal_dst, self_nodes])
    weights = np.concatenate([weights, np.ones(n_nodes + 1, dtype=np.float32)])
    row_sum = np.zeros(n_nodes + 1, dtype=np.float32)
    np.add.at(row_sum, internal_dst, weights)
    weights = weights / np.maximum(row_sum[internal_dst], 1e-12)
    adjacency_index = torch.from_numpy(np.stack([internal_dst, internal_src], axis=0)).long()
    adjacency_weight = torch.from_numpy(weights).float()
    print(
        f"[graph] path={graph_path} nodes={n_nodes + 1} top_k={top_k} nnz={adjacency_weight.numel()}",
        flush=True,
    )
    return adjacency_index, adjacency_weight, link_positive, link_negative


def instantiate_model(
    args: argparse.Namespace,
    n_nodes: int,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    link_positive_index: torch.Tensor | None = None,
    link_negative_index: torch.Tensor | None = None,
) -> RoaDreamer:
    return RoaDreamer(
        n_nodes,
        static_edge_index=edge_index,
        static_edge_weight=edge_weight,
        node_dim=args.node_dim,
        latent_dim=args.latent_dim,
        graph_layers=args.graph_layers,
        horizon=args.horizon,
        dropout=args.dropout,
        kl_weight=args.kl_weight,
        posterior_weight=args.posterior_weight,
        point_weight=args.point_weight,
        state_weight=args.state_weight,
        consistency_weight=args.consistency_weight,
        kl_balance=args.kl_balance,
        free_nats=args.free_nats,
        n_districts=args.n_districts,
        district_link_weight=args.district_link_weight,
        district_balance_weight=args.district_balance_weight,
        district_entropy_weight=args.district_entropy_weight,
        geo_spectral_dim=args.geo_spectral_dim,
        geo_embedding_dim=args.geo_embedding_dim,
        geo_strength=args.geo_strength,
        district_link_positive_index=link_positive_index,
        district_link_negative_index=link_negative_index,
    )


def flatten_for_metrics(value: np.ndarray) -> np.ndarray:
    return value if value.ndim == 3 else value.reshape(value.shape[0], value.shape[1], -1)


def compute_ed(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.linalg.norm(y_true - y_pred, axis=1).mean())


def compute_jsd(
    y_true: np.ndarray, y_pred: np.ndarray, bins: int = 100, max_percentile: float = 99.9
) -> float:
    true_flat = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred_flat = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    cap = float(np.percentile(true_flat[np.isfinite(true_flat)], max_percentile))
    if not np.isfinite(cap) or cap <= 0:
        cap = 1.0
    edges = np.concatenate(([-np.inf], np.linspace(0.0, cap, max(4, bins) - 1), [np.inf]))
    p = np.histogram(true_flat, bins=edges)[0].astype(np.float64) + 1e-12
    q = np.histogram(pred_flat, bins=edges)[0].astype(np.float64) + 1e-12
    p /= p.sum()
    q /= q.sum()
    midpoint = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / midpoint)) + 0.5 * np.sum(q * np.log2(q / midpoint)))


def compute_nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rmse = float(
        np.sqrt(
            np.mean(
                np.square(
                    np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
                )
            )
        )
    )
    return rmse / max(float(np.std(y_true)), 1e-8)


def eval_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, args: argparse.Namespace
) -> dict[str, float]:
    true_flat, pred_flat = flatten_for_metrics(y_true), flatten_for_metrics(y_pred)
    return {
        "ED": compute_ed(true_flat, pred_flat),
        "JSD": compute_jsd(true_flat, pred_flat, args.jsd_bins, args.jsd_max_percentile),
        "NRMSE": compute_nrmse(true_flat, pred_flat),
    }


def checkpoint_payload(
    args: argparse.Namespace,
    model: RoaDreamer,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    best_val: float,
    stale_epochs: int,
    state_scaler: ScalarScaler,
    flow_scaler: ChannelScaler,
) -> dict:
    adjacency = model.static_adjacency.coalesce()
    return {
        "schema_version": SCHEMA_VERSION,
        "architecture": ARCHITECTURE,
        "model_name": "roadreamer",
        "city": args.city,
        "model_config": model.model_config,
        "static_edge_index": adjacency.indices().cpu(),
        "static_edge_weight": adjacency.values().cpu(),
        "district_link_positive_index": model.district.link_positive_index.cpu(),
        "district_link_negative_index": model.district.link_negative_index.cpu(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": int(epoch),
        "best_val": float(best_val),
        "stale_epochs": int(stale_epochs),
        "state_scaler_mean": state_scaler.mean_np,
        "state_scaler_std": state_scaler.std_np,
        "flow_scaler_mean": flow_scaler.mean_np,
        "flow_scaler_std": flow_scaler.std_np,
        "args": jsonable_args(args),
    }


def validate_checkpoint(checkpoint: dict) -> None:
    if (
        checkpoint.get("schema_version") != SCHEMA_VERSION
        or checkpoint.get("architecture") != ARCHITECTURE
    ):
        raise ValueError(
            f"incompatible checkpoint: expected schema_version={SCHEMA_VERSION} architecture={ARCHITECTURE!r}; "
            "checkpoints from other architectures are not compatible"
        )


def batch_tensors(
    batch: dict, state_scaler: ScalarScaler, flow_scaler: ChannelScaler, device: torch.device
):
    init_state = state_scaler.transform_torch(tensor_from_numpy(batch["current_state"], device))
    action_edges = action_rows_batch_to_tensor(batch["action_rows"], device)
    target_flow = flow_scaler.transform_torch(tensor_from_numpy(batch["target_flow"], device))
    time_index = tensor_from_numpy(batch["source_s"], device)
    return init_state, action_edges, target_flow, time_index


@torch.no_grad()
def evaluate_split(
    args: argparse.Namespace,
    model: RoaDreamer,
    split: str,
    state_scaler: ScalarScaler,
    flow_scaler: ChannelScaler,
    device: torch.device,
    memory_cache: dict[str, dict] | None,
    *,
    save_dir: Path | None = None,
) -> dict[str, float]:
    model.eval()
    loader = iter_batches(
        args, split, memory_cache=memory_cache, batch_size=args.eval_batch_size, shuffle=False
    )
    save_predictions = bool(getattr(args, "save_predictions", False)) and save_dir is not None
    true_values: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    predicted_states: list[np.ndarray] = []
    sample_indices: list[np.ndarray] = []
    source_indices: list[np.ndarray] = []
    for batch_index, batch in enumerate(loader):
        if args.max_eval_batches and batch_index >= args.max_eval_batches:
            break
        init_state, action_edges, _, time_index = batch_tensors(
            batch, state_scaler, flow_scaler, device
        )
        with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
            pred_std, state_std = model.rollout_with_states(
                init_state,
                action_edges,
                state_scaler,
                flow_scaler,
                time_index=time_index,
                sample=False,
            )
        predictions.append(
            flow_scaler.inverse_numpy(pred_std.float().cpu().numpy()).astype(np.float32)
        )
        if save_predictions:
            predicted_states.append(
                state_scaler.inverse_torch(state_std.float()).cpu().numpy().astype(np.float32)
            )
            sample_indices.append(batch["sample_index"])
            source_indices.append(batch["source_s"])
        true_values.append(np.asarray(batch["target_flow"], dtype=np.float32))
    y_true = np.concatenate(true_values, axis=0)
    y_pred = np.concatenate(predictions, axis=0)
    metrics = eval_metrics(y_true, y_pred, args)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        if save_predictions:
            np.savez_compressed(
                save_dir / "predictions.npz",
                y_true=model_to_h5_shape(y_true).astype(np.float32),
                y_pred=model_to_h5_shape(y_pred).astype(np.float32),
                pred_state=model_to_h5_shape(np.concatenate(predicted_states, axis=0)).astype(
                    np.float32
                ),
                sample_index=np.concatenate(sample_indices),
                source_s=np.concatenate(source_indices),
                metrics_json=np.array(json.dumps(metrics, sort_keys=True)),
                state_scaler_mean=state_scaler.mean_np,
                state_scaler_std=state_scaler.std_np,
                flow_scaler_mean=flow_scaler.mean_np,
                flow_scaler_std=flow_scaler.std_np,
            )
            metrics = {**metrics, "npz_path": str(save_dir / "predictions.npz")}
        (save_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    return metrics


def train_model(
    args: argparse.Namespace,
    model: RoaDreamer,
    state_scaler: ScalarScaler,
    flow_scaler: ChannelScaler,
    device: torch.device,
    out_dir: Path,
    memory_cache: dict[str, dict] | None,
    resume_checkpoint: dict | None = None,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
    )
    grad_scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    start_epoch = 0
    best_val = float("inf")
    stale_epochs = 0
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        scheduler.load_state_dict(resume_checkpoint["scheduler"])
        start_epoch = int(resume_checkpoint.get("epoch", 0))
        best_val = float(resume_checkpoint.get("best_val", float("inf")))
        stale_epochs = int(resume_checkpoint.get("stale_epochs", 0))
        print(
            f"[model] resumed epoch={start_epoch} best_val={best_val:.6f} stale_epochs={stale_epochs}",
            flush=True,
        )
    for epoch in range(start_epoch, args.epochs):
        model.train()
        loader = iter_batches(
            args,
            "train",
            memory_cache=memory_cache,
            shuffle=True,
            seed=args.seed + epoch,
        )
        scalar_parts: dict[str, list[float]] = {}
        sample_count = 0
        start = time.perf_counter()
        for batch_index, batch in enumerate(loader):
            if args.max_train_batches and batch_index >= args.max_train_batches:
                break
            init_state, action_edges, target_flow, time_index = batch_tensors(
                batch, state_scaler, flow_scaler, device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, enabled=args.amp and device.type == "cuda"
            ):
                output = model.loss(
                    init_state,
                    action_edges,
                    target_flow,
                    state_scaler,
                    flow_scaler,
                    time_index=time_index,
                )
            grad_scaler.scale(output["loss"]).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            grad_scaler.step(optimizer)
            grad_scaler.update()
            sample_count += init_state.shape[0]
            for key, value in output.items():
                if value.ndim == 0:
                    scalar_parts.setdefault(key, []).append(float(value.detach().cpu()))
        val_metrics = evaluate_split(
            args, model, "val", state_scaler, flow_scaler, device, memory_cache
        )
        scheduler.step(val_metrics["NRMSE"])
        elapsed = time.perf_counter() - start
        part_text = " ".join(
            f"{key}={np.mean(values):.5f}" for key, values in sorted(scalar_parts.items())
        )
        print(
            f"[model] epoch={epoch + 1}/{args.epochs} samples={sample_count} {part_text} "
            f"val_NRMSE={val_metrics['NRMSE']:.6f} lr={optimizer.param_groups[0]['lr']:.2e} elapsed_s={elapsed:.1f}",
            flush=True,
        )
        if val_metrics["NRMSE"] < best_val:
            best_val = val_metrics["NRMSE"]
            stale_epochs = 0
            is_best = True
        else:
            stale_epochs += 1
            is_best = False
            if stale_epochs >= args.early_stopping_patience:
                print(f"[model] early stopping after {stale_epochs} stale epochs", flush=True)
        payload = checkpoint_payload(
            args,
            model,
            optimizer,
            scheduler,
            epoch + 1,
            best_val,
            stale_epochs,
            state_scaler,
            flow_scaler,
        )
        if is_best:
            torch.save(payload, out_dir / "checkpoint_best.pt")
        torch.save(payload, out_dir / "checkpoint_last.pt")
        if stale_epochs >= args.early_stopping_patience:
            break


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the RoaDreamer world model on raw OD edge flows."
    )
    parser.add_argument("--city", default="bayarea")
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--graph-dir", type=Path, default=ROOT.parent / "data" / "graphs")
    parser.add_argument("--out-dir", type=Path, default=ROOT.parent / "outputs")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-checkpoint", type=Path, default=None)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--scaler-batch-size", type=int, default=64)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--max-scaler-batches", type=int, default=0)
    parser.add_argument("--node-dim", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--graph-layers", type=int, default=2)
    parser.add_argument("--graph-topk", type=int, default=16)
    parser.add_argument("--n-districts", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--kl-weight", type=float, default=0.02)
    parser.add_argument("--posterior-weight", type=float, default=0.5)
    parser.add_argument("--point-weight", type=float, default=0.1)
    parser.add_argument("--state-weight", type=float, default=1.0)
    parser.add_argument("--consistency-weight", type=float, default=0.05)
    parser.add_argument("--district-link-weight", type=float, default=0.01)
    parser.add_argument("--district-balance-weight", type=float, default=0.05)
    parser.add_argument("--district-entropy-weight", type=float, default=0.001)
    parser.add_argument("--geo-spectral-dim", type=int, default=8)
    parser.add_argument("--geo-embedding-dim", type=int, default=16)
    parser.add_argument("--geo-strength", type=float, default=0.1)
    parser.add_argument("--kl-balance", type=float, default=0.8)
    parser.add_argument("--free-nats", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-cache-data", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--jsd-bins", type=int, default=100)
    parser.add_argument("--jsd-max-percentile", type=float, default=99.9)
    parser.add_argument("--seed", type=int, default=233)
    parser.add_argument("--num-threads", type=int, default=8)
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, float]:
    out_dir = args.out_dir / args.city / "roadreamer"
    setup_logging(out_dir, append=args.resume_checkpoint is not None)
    seed_everything(args.seed)
    device = torch.device(
        args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu"
    )
    with h5py.File(h5_path(args.data_dir, args.city), "r") as handle:
        n_nodes = int(handle["current_state"].shape[1])
        args.horizon = int(handle.attrs.get("horizon", handle["future_state"].shape[2]))
    memory_cache = build_memory_cache(args)

    checkpoint_path = args.eval_checkpoint or args.resume_checkpoint
    checkpoint = None
    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        validate_checkpoint(checkpoint)
        config = checkpoint["model_config"]
        for key in (
            "node_dim",
            "latent_dim",
            "graph_layers",
            "horizon",
            "dropout",
            "kl_weight",
            "posterior_weight",
            "point_weight",
            "state_weight",
            "consistency_weight",
            "kl_balance",
            "free_nats",
            "n_districts",
            "district_link_weight",
            "district_balance_weight",
            "district_entropy_weight",
            "geo_spectral_dim",
            "geo_embedding_dim",
            "geo_strength",
        ):
            setattr(args, key, config[key])
        state_scaler = ScalarScaler(
            checkpoint["state_scaler_mean"][0], checkpoint["state_scaler_std"][0]
        ).to(device)
        flow_scaler = ChannelScaler(
            checkpoint["flow_scaler_mean"], checkpoint["flow_scaler_std"]
        ).to(device)
        edge_index = checkpoint["static_edge_index"]
        edge_weight = checkpoint["static_edge_weight"]
        model = instantiate_model(
            args,
            n_nodes,
            edge_index,
            edge_weight,
            checkpoint["district_link_positive_index"],
            checkpoint["district_link_negative_index"],
        ).to(device)
        model.load_state_dict(checkpoint["model"], strict=True)
    if args.eval_checkpoint is None:
        if checkpoint is None:
            state_scaler, flow_scaler = fit_scalers(args, memory_cache)
            state_scaler.to(device)
            flow_scaler.to(device)
            edge_index, edge_weight, link_positive, link_negative = load_static_graph(
                args.graph_dir / f"{args.city}.npz", n_nodes, args.graph_topk
            )
            model = instantiate_model(
                args, n_nodes, edge_index, edge_weight, link_positive, link_negative
            ).to(device)
        assert checkpoint is None or args.resume_checkpoint is not None
        print(
            f"[model] architecture={ARCHITECTURE} params={sum(parameter.numel() for parameter in model.parameters()):,}",
            flush=True,
        )
        train_model(
            args,
            model,
            state_scaler,
            flow_scaler,
            device,
            out_dir,
            memory_cache,
            resume_checkpoint=checkpoint if args.resume_checkpoint is not None else None,
        )
        best_checkpoint = torch.load(
            out_dir / "checkpoint_best.pt", map_location=device, weights_only=False
        )
        validate_checkpoint(best_checkpoint)
        model.load_state_dict(best_checkpoint["model"], strict=True)
    elif checkpoint is None:
        raise RuntimeError("eval checkpoint was not loaded")

    metrics = evaluate_split(
        args, model, "test", state_scaler, flow_scaler, device, memory_cache, save_dir=out_dir
    )
    print(
        f"[model] test ED={metrics['ED']:.6f} JSD={metrics['JSD']:.6f} NRMSE={metrics['NRMSE']:.6f}",
        flush=True,
    )
    return metrics


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    configure_runtime_threads(args.num_threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
