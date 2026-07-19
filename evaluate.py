#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import torch

from community_graph_rssm.data import h5_path
from community_graph_rssm.experiment import (
    ChannelScaler,
    ScalarScaler,
    configure_runtime_threads,
    evaluate_split,
    instantiate_model,
    validate_checkpoint,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Community Graph-RSSM checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--num-threads", type=int, default=4)
    return parser.parse_args()


def main() -> int:
    cli = parse_args()
    configure_runtime_threads(cli.num_threads)
    checkpoint = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    validate_checkpoint(checkpoint)
    saved_args = argparse.Namespace(**checkpoint["args"])
    saved_args.data_dir = cli.data_dir or Path(saved_args.data_dir)
    saved_args.out_dir = cli.out_dir
    saved_args.device = cli.device
    saved_args.eval_batch_size = cli.eval_batch_size
    saved_args.max_eval_batches = cli.max_eval_batches
    saved_args.save_predictions = cli.save_predictions
    saved_args.amp = bool(getattr(saved_args, "amp", True))
    device = torch.device(
        cli.device if torch.cuda.is_available() or not cli.device.startswith("cuda") else "cpu"
    )
    with h5py.File(h5_path(saved_args.data_dir, saved_args.city), "r") as handle:
        n_nodes = int(handle["current_state"].shape[1])
        saved_args.horizon = int(handle.attrs.get("horizon", handle["future_state"].shape[2]))
    model = instantiate_model(
        saved_args,
        n_nodes,
        checkpoint["static_edge_index"],
        checkpoint["static_edge_weight"],
        checkpoint["community_link_positive_index"],
        checkpoint["community_link_negative_index"],
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    state_scaler = ScalarScaler(
        checkpoint["state_scaler_mean"][0], checkpoint["state_scaler_std"][0]
    ).to(device)
    flow_scaler = ChannelScaler(checkpoint["flow_scaler_mean"], checkpoint["flow_scaler_std"]).to(
        device
    )
    output = cli.out_dir / saved_args.city / "community_graph_rssm"
    metrics = evaluate_split(
        saved_args, model, "test", state_scaler, flow_scaler, device, None, save_dir=output
    )
    print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
