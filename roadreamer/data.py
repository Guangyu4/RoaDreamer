"""Batch loader for the compact world-model H5 datasets.

The H5 files already store training samples along axis 0, so this loader does
not create sliding windows. It only splits the sample axis in chronological
order and reads mini-batches from the selected split.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

DEFAULT_CITIES = ("bayarea",)
DEFAULT_FIELDS = ("current_state", "action", "future_state")
VALID_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitRange:
    """Half-open sample range for one chronological split."""

    name: str
    start: int
    stop: int

    @property
    def size(self) -> int:
        return self.stop - self.start


def h5_path(data_dir: str | Path, city: str) -> Path:
    return Path(data_dir) / f"{city}.h5"


def split_ranges(
    n_samples: int, train_ratio: float = 0.8, val_ratio: float = 0.1
) -> dict[str, SplitRange]:
    """Return chronological 8:1:1 split ranges over the sample axis."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1:
        raise ValueError("ratios must satisfy train_ratio > 0, val_ratio >= 0, and train + val < 1")

    train_stop = int(n_samples * train_ratio)
    val_stop = train_stop + int(n_samples * val_ratio)
    return {
        "train": SplitRange("train", 0, train_stop),
        "val": SplitRange("val", train_stop, val_stop),
        "test": SplitRange("test", val_stop, n_samples),
    }


def source_time_index(
    indices: np.ndarray, source_index: np.ndarray | None, start_offset: int
) -> np.ndarray:
    """Absolute time index of the requested samples.

    A subsampled file stores the index of every retained sample in ``source_s``, since its
    samples are no longer consecutive. A complete file omits the dataset and the index
    follows from the sample position and the start offset.
    """
    if source_index is not None:
        return np.asarray(source_index, dtype=np.int64)[indices]
    return (indices + int(start_offset)).astype(np.int64, copy=False)


def _is_contiguous(indices: np.ndarray) -> bool:
    return indices.size > 0 and int(indices[-1]) - int(indices[0]) + 1 == indices.size


def _read_indices(ds, indices: np.ndarray) -> np.ndarray:
    """Read arbitrary sample indices while preserving their requested order."""
    if indices.size == 0:
        return np.empty((0,) + ds.shape[1:], dtype=ds.dtype)
    if _is_contiguous(indices):
        return ds[int(indices[0]) : int(indices[-1]) + 1]

    order = np.argsort(indices)
    sorted_indices = indices[order]
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    return ds[sorted_indices][inverse]


def _to_torch(batch: dict):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("as_torch=True requires torch to be installed") from exc

    converted = {}
    for key, value in batch.items():
        if isinstance(value, np.ndarray):
            converted[key] = torch.from_numpy(value)
        else:
            converted[key] = value
    return converted


def _decode_action_values(values) -> list[np.ndarray]:
    """Decode vlen flat action rows into a list of (A_i, 4) int32 arrays."""
    decoded = []
    for flat in values:
        arr = np.asarray(flat, dtype=np.int32)
        if arr.size % 4 != 0:
            raise ValueError("action vlen entry length is not divisible by 4")
        decoded.append(arr.reshape(-1, 4))
    return decoded


def read_action_rows(
    handle: h5py.File,
    indices: np.ndarray | slice,
    *,
    offsets: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Read per-sample OD rows from either supported on-disk action layout."""
    if isinstance(indices, slice):
        start, stop, step = indices.indices(int(handle["current_state"].shape[0]))
        sample_indices = np.arange(start, stop, step, dtype=np.int64)
    else:
        sample_indices = np.asarray(indices, dtype=np.int64).reshape(-1)

    if "action" in handle:
        return _decode_action_values(_read_indices(handle["action"], sample_indices))
    if "action_values" not in handle or "action_offsets" not in handle:
        raise KeyError("H5 file must contain action or action_values/action_offsets datasets")

    if sample_indices.size == 0:
        return []
    n_samples = int(handle["current_state"].shape[0])
    if np.any(sample_indices < 0) or np.any(sample_indices >= n_samples):
        raise IndexError("action sample index is outside the H5 sample axis")

    action_offsets = (
        np.asarray(handle["action_offsets"][:], dtype=np.int64)
        if offsets is None
        else np.asarray(offsets, dtype=np.int64)
    )
    if action_offsets.shape != (n_samples + 1,):
        raise ValueError(
            f"expected action_offsets shape {(n_samples + 1,)}, got {action_offsets.shape}"
        )

    order = np.argsort(sample_indices)
    sorted_indices = sample_indices[order]
    decoded: list[np.ndarray | None] = [None] * sample_indices.size
    run_start = 0
    while run_start < sorted_indices.size:
        run_stop = run_start + 1
        while (
            run_stop < sorted_indices.size
            and sorted_indices[run_stop] == sorted_indices[run_stop - 1] + 1
        ):
            run_stop += 1

        run_indices = sorted_indices[run_start:run_stop]
        value_start = int(action_offsets[run_indices[0]])
        value_stop = int(action_offsets[run_indices[-1] + 1])
        block = np.asarray(handle["action_values"][value_start:value_stop], dtype=np.int32)
        for position, sample_index in zip(order[run_start:run_stop], run_indices, strict=True):
            local_start = int(action_offsets[sample_index]) - value_start
            local_stop = int(action_offsets[sample_index + 1]) - value_start
            decoded[position] = block[local_start:local_stop]
        run_start = run_stop

    return [np.asarray(rows, dtype=np.int32).reshape(-1, 4) for rows in decoded]


class BatchLoader:
    """Iterate over one city/split as ready-to-train mini-batches.

    Returned batches contain:

    - `current_state`: `(B, G, 1)` float32
    - `action`: length-B list of `(A_i, 4)` int32 OD rows
    - `future_state`: `(B, G, H, 2)` int32
    - `sample_index`: `(B,)` int64, index on the H5 sample axis
    - `source_s`: `(B,)` int64, original source time index when available
    """

    def __init__(
        self,
        path: str | Path,
        *,
        split: str,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int | None = None,
        fields: Sequence[str] = DEFAULT_FIELDS,
        as_torch: bool = False,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self.path = Path(path)
        self.split = split
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = seed
        self.fields = tuple(fields)
        self.as_torch = bool(as_torch)

        if not self.path.exists():
            raise FileNotFoundError(self.path)
        with h5py.File(self.path, "r") as h:
            for field in self.fields:
                if field == "action":
                    has_action = "action" in h or ("action_values" in h and "action_offsets" in h)
                    if not has_action:
                        raise KeyError(f"{self.path} does not contain a supported action layout")
                elif field not in h:
                    raise KeyError(f"{self.path} does not contain dataset {field!r}")
            self.city = str(h.attrs.get("city", self.path.stem))
            self.n_samples = int(h["current_state"].shape[0])
            self.n_nodes = int(h["current_state"].shape[1])
            self.horizon = int(h.attrs.get("horizon", h["future_state"].shape[2]))
            self.source_start_offset = int(h.attrs.get("source_start_offset", 0))
            self.source_index = (
                np.asarray(h["source_s"][:], dtype=np.int64) if "source_s" in h else None
            )
            self.action_offsets = (
                np.asarray(h["action_offsets"][:], dtype=np.int64)
                if "action_offsets" in h
                else None
            )

        self.ranges = split_ranges(self.n_samples)
        self.range = self.ranges[self.split]

    @property
    def num_samples(self) -> int:
        return self.range.size

    @property
    def num_batches(self) -> int:
        if self.drop_last:
            return self.num_samples // self.batch_size
        return math.ceil(self.num_samples / self.batch_size)

    def __len__(self) -> int:
        return self.num_batches

    def iter_indices(self) -> Iterator[np.ndarray]:
        indices = np.arange(self.range.start, self.range.stop, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed)
            rng.shuffle(indices)

        for lo in range(0, indices.size, self.batch_size):
            batch_indices = indices[lo : lo + self.batch_size]
            if self.drop_last and batch_indices.size < self.batch_size:
                continue
            yield batch_indices

    def __iter__(self) -> Iterator[dict]:
        with h5py.File(self.path, "r") as h:
            for indices in self.iter_indices():
                batch = {}
                for field in self.fields:
                    if field == "action":
                        values = read_action_rows(h, indices, offsets=self.action_offsets)
                    else:
                        values = _read_indices(h[field], indices)
                    batch[field] = values
                batch["sample_index"] = indices.copy()
                batch["source_s"] = source_time_index(
                    indices, self.source_index, self.source_start_offset
                )
                batch["city"] = self.city
                batch["split"] = self.split
                if self.as_torch:
                    batch = _to_torch(batch)
                yield batch

    def summary(self) -> dict[str, int | str | bool]:
        return {
            "city": self.city,
            "path": str(self.path),
            "split": self.split,
            "batch_size": self.batch_size,
            "num_samples": self.num_samples,
            "num_batches": self.num_batches,
            "n_nodes": self.n_nodes,
            "horizon": self.horizon,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
        }


def make_loaders(
    city: str,
    *,
    data_dir: str | Path | None = None,
    batch_size: int,
    shuffle_train: bool = False,
    drop_last_train: bool = False,
    seed: int | None = 0,
    as_torch: bool = False,
) -> dict[str, BatchLoader]:
    """Create train/val/test loaders for one city."""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parents[1] / "data"
    path = h5_path(data_dir, city)
    return {
        "train": BatchLoader(
            path,
            split="train",
            batch_size=batch_size,
            shuffle=shuffle_train,
            drop_last=drop_last_train,
            seed=seed,
            as_torch=as_torch,
        ),
        "val": BatchLoader(path, split="val", batch_size=batch_size, as_torch=as_torch),
        "test": BatchLoader(path, split="test", batch_size=batch_size, as_torch=as_torch),
    }


def describe_city(data_dir: str | Path, city: str) -> dict[str, int | str]:
    path = h5_path(data_dir, city)
    with h5py.File(path, "r") as h:
        n_samples = int(h["current_state"].shape[0])
        ranges = split_ranges(n_samples)
        return {
            "city": city,
            "path": str(path),
            "S": n_samples,
            "G": int(h["current_state"].shape[1]),
            "horizon": int(h.attrs.get("horizon", h["future_state"].shape[2])),
            "train": ranges["train"].size,
            "val": ranges["val"].size,
            "test": ranges["test"].size,
            "source_start_offset": int(h.attrs.get("source_start_offset", 0)),
        }
