from __future__ import annotations

import torch


def normal_kl(
    mean_q: torch.Tensor,
    std_q: torch.Tensor,
    mean_p: torch.Tensor,
    std_p: torch.Tensor,
) -> torch.Tensor:
    var_q = std_q.square()
    var_p = std_p.square()
    return torch.log(std_p / std_q) + (var_q + (mean_q - mean_p).square()) / (2.0 * var_p) - 0.5
