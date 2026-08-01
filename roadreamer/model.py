from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .distributions import normal_kl

ARCHITECTURE = "roadreamer_v1"
SCHEMA_VERSION = 2


def mlp(
    in_dim: int, hidden_dim: int, out_dim: int, layers: int = 2, dropout: float = 0.0
) -> nn.Sequential:
    modules: list[nn.Module] = []
    current = int(in_dim)
    for _ in range(max(1, int(layers))):
        modules.extend(
            [
                nn.Linear(current, int(hidden_dim)),
                nn.LayerNorm(int(hidden_dim)),
                nn.SiLU(),
                nn.Dropout(float(dropout)),
            ]
        )
        current = int(hidden_dim)
    modules.append(nn.Linear(current, int(out_dim)))
    return nn.Sequential(*modules)


def zero_last_linear(module: nn.Module) -> None:
    for child in reversed(list(module.modules())):
        if isinstance(child, nn.Linear):
            nn.init.zeros_(child.weight)
            nn.init.zeros_(child.bias)
            return


def build_sparse_adjacency(
    n_graph_nodes: int,
    edge_index: torch.Tensor | None,
    edge_weight: torch.Tensor | None,
) -> torch.Tensor:
    if edge_index is None:
        nodes = torch.arange(n_graph_nodes, dtype=torch.long)
        edge_index = torch.stack([nodes, nodes], dim=0)
        edge_weight = torch.ones(n_graph_nodes, dtype=torch.float32)
    edge_index = torch.as_tensor(edge_index, dtype=torch.long)
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"static edge_index must have shape (2,E), got {tuple(edge_index.shape)}")
    edge_weight = (
        torch.ones(edge_index.shape[1], dtype=torch.float32)
        if edge_weight is None
        else torch.as_tensor(edge_weight, dtype=torch.float32)
    )
    if edge_weight.ndim != 1 or edge_weight.shape[0] != edge_index.shape[1]:
        raise ValueError("static edge_weight must have shape (E,)")
    if edge_index.numel() and ((edge_index < 0).any() or (edge_index >= n_graph_nodes).any()):
        raise ValueError("static edge_index contains an out-of-range node id")
    adjacency = torch.sparse_coo_tensor(
        edge_index, edge_weight, (n_graph_nodes, n_graph_nodes)
    ).coalesce()
    return adjacency


def sparse_graph_mm(adjacency: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    batch_size, n_nodes, feature_dim = hidden.shape
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        flattened = hidden.float().permute(1, 0, 2).reshape(n_nodes, batch_size * feature_dim)
        aggregated = torch.sparse.mm(adjacency.float(), flattened)
    return (
        aggregated.to(dtype=hidden.dtype)
        .reshape(n_nodes, batch_size, feature_dim)
        .permute(1, 0, 2)
        .contiguous()
    )


def station_subgraph(adjacency: torch.Tensor, n_nodes: int) -> torch.Tensor:
    adjacency = adjacency.coalesce()
    index = adjacency.indices()
    keep = (index[0] > 0) & (index[1] > 0)
    station_index = index[:, keep] - 1
    return torch.sparse_coo_tensor(
        station_index,
        adjacency.values()[keep],
        (n_nodes, n_nodes),
        dtype=adjacency.dtype,
        device=adjacency.device,
    ).coalesce()


def laplacian_positional_encoding(station_adjacency: torch.Tensor, k: int) -> torch.Tensor:
    """Eigenvectors v_2..v_{K+1} of the symmetrically normalised Laplacian L = I - D^-1/2 W D^-1/2.

    The travel-time graph is the only geographic input, so the spectral position is
    derived from the released adjacency alone and no station coordinate is required.
    """
    weight = station_adjacency.coalesce().to_dense().float()
    n_nodes = weight.shape[0]
    weight = 0.5 * (weight + weight.t())
    weight.fill_diagonal_(0.0)
    weight = weight.clamp_min(0.0)
    degree = weight.sum(dim=1)
    inverse_sqrt = torch.where(
        degree > 0, degree.clamp_min(1e-12).rsqrt(), torch.zeros_like(degree)
    )
    laplacian = torch.eye(n_nodes) - inverse_sqrt.unsqueeze(1) * weight * inverse_sqrt.unsqueeze(0)
    laplacian = 0.5 * (laplacian + laplacian.t())
    _, vectors = torch.linalg.eigh(laplacian)
    # eigh returns ascending eigenvalues, so column 0 is the trivial mode v_1 and is dropped
    available = max(0, min(int(k), n_nodes - 1))
    encoding = vectors[:, 1 : 1 + available]
    if available:
        pivot = encoding.abs().argmax(dim=0, keepdim=True)
        sign = torch.sign(encoding.gather(0, pivot))
        encoding = encoding * torch.where(sign == 0, torch.ones_like(sign), sign)
    if available < int(k):
        encoding = torch.cat(
            [encoding, encoding.new_zeros(n_nodes, int(k) - available)], dim=-1
        )
    return encoding.contiguous()


class GeographicPrior(nn.Module):
    """Anchors the district assignment with a geographic descriptor of every station.

    The descriptor g_i concatenates the fixed spectral position P_i of station i on the
    travel-time graph with a per-station embedding omega_i that trains with the model.
    An encoder phi_geo maps g_i to the node width and a small weight alpha blends the
    prior into the state, h_hat = h + alpha * phi_geo(g).
    """

    def __init__(
        self,
        n_nodes: int,
        node_dim: int,
        station_adjacency: torch.Tensor,
        spectral_dim: int,
        embedding_dim: int,
        strength: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.spectral_dim = max(0, int(spectral_dim))
        self.embedding_dim = max(0, int(embedding_dim))
        self.strength = float(strength)
        self.register_buffer(
            "spectral_position",
            laplacian_positional_encoding(station_adjacency, self.spectral_dim),
        )
        self.embedding = nn.Parameter(torch.empty(self.n_nodes, self.embedding_dim))
        nn.init.normal_(self.embedding, std=0.02)
        self.encoder = mlp(
            self.spectral_dim + self.embedding_dim,
            node_dim,
            node_dim,
            layers=1,
            dropout=dropout,
        )

    def descriptor(self, dtype: torch.dtype) -> torch.Tensor:
        return torch.cat(
            [self.spectral_position.to(dtype=dtype), self.embedding.to(dtype=dtype)], dim=-1
        )

    def forward(self, station_hidden: torch.Tensor) -> torch.Tensor:
        if self.strength == 0.0 or self.spectral_dim + self.embedding_dim == 0:
            return station_hidden
        prior = self.encoder(self.descriptor(station_hidden.dtype))
        return station_hidden + self.strength * prior.unsqueeze(0)


class StaticGraphBlock(nn.Module):
    def __init__(self, node_dim: int, dropout: float) -> None:
        super().__init__()
        self.self_proj = nn.Linear(node_dim, node_dim)
        self.neighbor_proj = nn.Linear(node_dim, node_dim, bias=False)
        self.graph_norm = nn.LayerNorm(node_dim)
        self.virtual_update = mlp(node_dim * 2, node_dim, node_dim, layers=1, dropout=dropout)
        self.virtual_gate = nn.Linear(node_dim * 2, node_dim)
        self.virtual_proj = nn.Linear(node_dim, node_dim, bias=False)
        self.ffn = mlp(node_dim, node_dim * 2, node_dim, layers=1, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(node_dim)

    def forward(self, hidden: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        neighbor = sparse_graph_mm(adjacency, self.neighbor_proj(hidden))
        hidden = self.graph_norm(hidden + self.self_proj(hidden) + neighbor)

        virtual = hidden[:, :1]
        station_mean = hidden[:, 1:].mean(dim=1, keepdim=True)
        virtual = virtual + self.virtual_update(torch.cat([virtual, station_mean], dim=-1))
        stations = hidden[:, 1:]
        gate = torch.sigmoid(
            self.virtual_gate(torch.cat([stations, virtual.expand_as(stations)], dim=-1))
        )
        stations = stations + gate * self.virtual_proj(virtual)
        hidden = torch.cat([virtual, stations], dim=1)
        return self.ffn_norm(hidden + self.ffn(hidden))


class StateEncoder(nn.Module):
    def __init__(self, n_nodes: int, node_dim: int, graph_layers: int, dropout: float) -> None:
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.graph_nodes = self.n_nodes + 1
        self.node_dim = int(node_dim)
        self.value_proj = nn.Linear(1, self.node_dim)
        self.node_embedding = nn.Parameter(torch.empty(self.graph_nodes, self.node_dim))
        self.virtual_token = nn.Parameter(torch.zeros(self.node_dim))
        nn.init.normal_(self.node_embedding, std=0.02)
        self.blocks = nn.ModuleList(
            [StaticGraphBlock(self.node_dim, dropout) for _ in range(int(graph_layers))]
        )

    def forward(self, state: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        if state.ndim == 3 and state.shape[-1] == 1:
            state = state.squeeze(-1)
        if state.ndim != 2 or state.shape[1] != self.n_nodes:
            raise ValueError(f"expected state shape (B,{self.n_nodes}), got {tuple(state.shape)}")
        virtual_value = state.mean(dim=1, keepdim=True)
        values = torch.cat([virtual_value, state], dim=1).unsqueeze(-1)
        hidden = self.value_proj(values) + self.node_embedding.unsqueeze(0).to(dtype=values.dtype)
        hidden[:, 0] = hidden[:, 0] + self.virtual_token.to(dtype=hidden.dtype)
        for block in self.blocks:
            hidden = block(hidden, adjacency)
        return hidden


class EdgeFlowMessagePassing(nn.Module):
    def __init__(self, n_nodes: int, node_dim: int, dropout: float) -> None:
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.graph_nodes = self.n_nodes + 1
        self.node_dim = int(node_dim)
        self.edge_mlp = mlp(node_dim * 2 + 2, node_dim, node_dim, layers=1, dropout=dropout)
        self.update_mlp = mlp(node_dim * 3 + 4, node_dim * 2, node_dim, layers=1, dropout=dropout)
        self.norm = nn.LayerNorm(node_dim)

    def validate(self, action_edges: torch.Tensor) -> None:
        if action_edges.ndim != 3 or action_edges.shape[-1] != 4:
            raise ValueError(
                f"expected action_edges shape (B,E,4), got {tuple(action_edges.shape)}"
            )
        count = action_edges[..., 3]
        active = count != 0
        if (count < 0).any():
            raise ValueError("action edge count must be nonnegative")
        if active.any():
            step = action_edges[..., 0][active]
            origin = action_edges[..., 1][active]
            destination = action_edges[..., 2][active]
            if (
                not torch.equal(step, step.round())
                or not torch.equal(origin, origin.round())
                or not torch.equal(destination, destination.round())
            ):
                raise ValueError("action step/origin/destination must be integer-valued")
            if (
                (origin < 0).any()
                or (origin > self.n_nodes).any()
                or (destination < 0).any()
                or (destination > self.n_nodes).any()
            ):
                raise ValueError("action edge contains an out-of-range node id")

    def forward(
        self,
        hidden: torch.Tensor,
        action_edges: torch.Tensor,
        step: int,
        *,
        edge_scale: torch.Tensor | None = None,
        enabled: bool = True,
        validate_edges: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden.ndim != 3 or hidden.shape[1:] != (self.graph_nodes, self.node_dim):
            raise ValueError(
                f"expected hidden shape (B,{self.graph_nodes},{self.node_dim}), got {tuple(hidden.shape)}"
            )
        if validate_edges:
            self.validate(action_edges)
        batch_size = hidden.shape[0]
        stats = hidden.new_zeros(batch_size, self.graph_nodes, 4)
        if not enabled or action_edges.shape[1] == 0:
            return hidden, stats

        step_id = action_edges[..., 0].long()
        origin = action_edges[..., 1].long()
        destination = action_edges[..., 2].long()
        count = action_edges[..., 3].to(dtype=hidden.dtype)
        if edge_scale is not None:
            if edge_scale.shape != count.shape:
                raise ValueError(
                    f"expected edge_scale shape {tuple(count.shape)}, got {tuple(edge_scale.shape)}"
                )
            count = count * edge_scale.to(dtype=hidden.dtype)
        valid = (step_id == int(step)) & (count > 0)
        safe_origin = origin.masked_fill(~valid, 0)
        safe_destination = destination.masked_fill(~valid, 0)
        gather_shape = (-1, -1, self.node_dim)
        source = hidden.gather(1, safe_origin.unsqueeze(-1).expand(gather_shape))
        target = hidden.gather(1, safe_destination.unsqueeze(-1).expand(gather_shape))
        flags = torch.stack(
            [(origin == 0).to(hidden.dtype), (destination == 0).to(hidden.dtype)], dim=-1
        )
        base_message = self.edge_mlp(torch.cat([source, target, flags], dim=-1))
        weighted_message = base_message * count.unsqueeze(-1) * valid.unsqueeze(-1).to(hidden.dtype)

        incoming = hidden.new_zeros(hidden.shape)
        outgoing = hidden.new_zeros(hidden.shape)
        incoming.scatter_add_(
            1, safe_destination.unsqueeze(-1).expand_as(weighted_message), weighted_message
        )
        outgoing.scatter_add_(
            1, safe_origin.unsqueeze(-1).expand_as(weighted_message), weighted_message
        )

        in_count = hidden.new_zeros(batch_size, self.graph_nodes)
        out_count = hidden.new_zeros(batch_size, self.graph_nodes)
        in_virtual = hidden.new_zeros(batch_size, self.graph_nodes)
        out_virtual = hidden.new_zeros(batch_size, self.graph_nodes)
        selected_count = count * valid.to(hidden.dtype)
        in_count.scatter_add_(1, safe_destination, selected_count)
        out_count.scatter_add_(1, safe_origin, selected_count)
        in_virtual.scatter_add_(
            1, safe_destination, selected_count * (origin == 0).to(hidden.dtype)
        )
        out_virtual.scatter_add_(
            1, safe_origin, selected_count * (destination == 0).to(hidden.dtype)
        )

        incoming = incoming / in_count.clamp_min(1.0).unsqueeze(-1)
        outgoing = outgoing / out_count.clamp_min(1.0).unsqueeze(-1)
        stats = torch.stack([in_count, out_count, in_virtual, out_virtual], dim=-1)
        stats = torch.log1p(stats)
        update = self.update_mlp(torch.cat([hidden, incoming, outgoing, stats], dim=-1))
        return self.norm(hidden + update), stats


class DistrictGraphBlock(nn.Module):
    """Permutation-equivariant propagation over content-defined district slots."""

    def __init__(self, node_dim: int, dropout: float) -> None:
        super().__init__()
        self.self_proj = nn.Linear(node_dim, node_dim)
        self.neighbor_proj = nn.Linear(node_dim, node_dim, bias=False)
        self.graph_norm = nn.LayerNorm(node_dim)
        self.ffn = mlp(node_dim, node_dim * 2, node_dim, layers=1, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(node_dim)

    def forward(self, hidden: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 3 or adjacency.shape != hidden.shape[:2] + (hidden.shape[1],):
            raise ValueError("district hidden/adjacency shape mismatch")
        neighbor = torch.bmm(adjacency, self.neighbor_proj(hidden))
        hidden = self.graph_norm(hidden + self.self_proj(hidden) + neighbor)
        return self.ffn_norm(hidden + self.ffn(hidden))


class DistrictFlowBlock(nn.Module):
    """Shared-parameter directed message passing over a dense district flow graph."""

    def __init__(self, node_dim: int, dropout: float) -> None:
        super().__init__()
        self.edge_mlp = mlp(node_dim * 2 + 1, node_dim, node_dim, layers=1, dropout=dropout)
        self.update_mlp = mlp(node_dim * 3 + 2, node_dim * 2, node_dim, layers=1, dropout=dropout)
        self.norm = nn.LayerNorm(node_dim)

    def forward(self, hidden: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        batch_size, districts, node_dim = hidden.shape
        if flow.shape != (batch_size, districts, districts):
            raise ValueError("district flow shape mismatch")
        source = hidden.unsqueeze(2).expand(-1, -1, districts, -1)
        target = hidden.unsqueeze(1).expand(-1, districts, -1, -1)
        log_flow = torch.log1p(flow.clamp_min(0.0))
        message = self.edge_mlp(torch.cat([source, target, log_flow.unsqueeze(-1)], dim=-1))
        weighted = message * log_flow.unsqueeze(-1)
        outgoing_mass = log_flow.sum(dim=2).clamp_min(1.0)
        incoming_mass = log_flow.sum(dim=1).clamp_min(1.0)
        outgoing = weighted.sum(dim=2) / outgoing_mass.unsqueeze(-1)
        incoming = weighted.sum(dim=1) / incoming_mass.unsqueeze(-1)
        stats = torch.stack([incoming_mass, outgoing_mass], dim=-1)
        update = self.update_mlp(
            torch.cat([hidden, incoming, outgoing, torch.log1p(stats)], dim=-1)
        )
        return self.norm(hidden + update)


class DistrictHierarchy(nn.Module):
    def __init__(
        self,
        n_nodes: int,
        node_dim: int,
        n_districts: int,
        station_adjacency: torch.Tensor,
        link_positive_index: torch.Tensor | None,
        link_negative_index: torch.Tensor | None,
        dropout: float,
        geo_spectral_dim: int = 8,
        geo_embedding_dim: int = 16,
        geo_strength: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.node_dim = int(node_dim)
        self.n_districts = int(n_districts)
        if self.n_districts < 1:
            raise ValueError("n_districts must be positive")
        self.register_buffer("station_adjacency", station_adjacency.coalesce())
        empty = torch.empty(2, 0, dtype=torch.long)
        self.register_buffer(
            "link_positive_index",
            empty if link_positive_index is None else link_positive_index.long(),
        )
        self.register_buffer(
            "link_negative_index",
            empty if link_negative_index is None else link_negative_index.long(),
        )
        self.geographic_prior = GeographicPrior(
            self.n_nodes,
            self.node_dim,
            station_adjacency,
            geo_spectral_dim,
            geo_embedding_dim,
            geo_strength,
            dropout,
        )
        self.assignment = mlp(node_dim * 2, node_dim, self.n_districts, layers=1, dropout=dropout)
        self.static_block = DistrictGraphBlock(node_dim, dropout)
        self.flow_block = DistrictFlowBlock(node_dim, dropout)
        self.broadcast = mlp(node_dim, node_dim, node_dim, layers=1, dropout=dropout)
        zero_last_linear(self.broadcast)
        self.flow_split_strength = nn.Parameter(torch.zeros(()))

    def effective_flow_strength(self) -> torch.Tensor:
        clipped = self.flow_split_strength.clamp(0.0, 1.0)
        return self.flow_split_strength + (clipped - self.flow_split_strength).detach()

    def assignments(self, station_hidden: torch.Tensor, station_time: torch.Tensor) -> torch.Tensor:
        anchored = self.geographic_prior(station_hidden)
        return torch.softmax(
            self.assignment(torch.cat([anchored, station_time], dim=-1)), dim=-1
        )

    def edge_partition(
        self,
        assignment: torch.Tensor,
        action_edges: torch.Tensor,
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = action_edges.shape[0]
        step_id = action_edges[..., 0].long()
        origin = action_edges[..., 1].long()
        destination = action_edges[..., 2].long()
        count = action_edges[..., 3].to(dtype=assignment.dtype)
        valid = (step_id == int(step)) & (count > 0)
        real_edge = valid & (origin > 0) & (destination > 0)
        safe_origin = (origin - 1).masked_fill(~real_edge, 0)
        safe_destination = (destination - 1).masked_fill(~real_edge, 0)
        gather_shape = (-1, -1, self.n_districts)
        source_assignment = assignment.gather(1, safe_origin.unsqueeze(-1).expand(gather_shape))
        target_assignment = assignment.gather(
            1, safe_destination.unsqueeze(-1).expand(gather_shape)
        )
        intra_probability = (source_assignment * target_assignment).sum(dim=-1)
        intra_probability = torch.where(
            real_edge, intra_probability, torch.ones_like(intra_probability)
        )

        strength = self.effective_flow_strength()
        node_edge_scale = 1.0 + strength * (intra_probability - 1.0)
        district_count = count * real_edge.to(count.dtype) * strength
        district_flow = torch.einsum(
            "bec,bed,be->bcd", source_assignment, target_assignment, district_count
        )
        diagonal = torch.eye(self.n_districts, dtype=torch.bool, device=assignment.device)
        district_flow = district_flow.masked_fill(diagonal.unsqueeze(0), 0.0)
        if district_flow.shape != (batch_size, self.n_districts, self.n_districts):
            raise RuntimeError("invalid district flow shape")
        return node_edge_scale, district_flow

    def coarse_static_adjacency(self, assignment: torch.Tensor) -> torch.Tensor:
        propagated_assignment = sparse_graph_mm(self.station_adjacency, assignment)
        adjacency = torch.bmm(assignment.transpose(1, 2), propagated_assignment)
        return adjacency / adjacency.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    @staticmethod
    def pool(hidden: torch.Tensor, assignment: torch.Tensor) -> torch.Tensor:
        mass = assignment.sum(dim=1).clamp_min(1e-6)
        return torch.bmm(assignment.transpose(1, 2), hidden) / mass.unsqueeze(-1)

    def regularization(self, assignment: torch.Tensor) -> dict[str, torch.Tensor]:
        def same_probability(index: torch.Tensor) -> torch.Tensor:
            if index.shape[1] == 0:
                return assignment.new_empty(assignment.shape[0], 0)
            left = assignment[:, index[0]]
            right = assignment[:, index[1]]
            return (left * right).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)

        positive = same_probability(self.link_positive_index)
        negative = same_probability(self.link_negative_index)
        link_terms = []
        if positive.numel():
            link_terms.append(-torch.log(positive).mean())
        if negative.numel():
            link_terms.append(-torch.log1p(-negative).mean())
        link = torch.stack(link_terms).mean() if link_terms else assignment.new_zeros(())
        usage = assignment.mean(dim=1)
        balance = ((usage - 1.0 / self.n_districts) ** 2).mean() * self.n_districts
        entropy = (
            -(assignment.clamp_min(1e-8) * assignment.clamp_min(1e-8).log()).sum(dim=-1).mean()
        )
        active = (usage > (0.1 / self.n_districts)).to(assignment.dtype).sum(dim=-1).mean()
        return {
            "district_link": link,
            "district_balance": balance,
            "district_entropy": entropy,
            "district_active": active,
            "district_usage_max": usage.max(dim=-1).values.mean(),
        }

    def forward(
        self,
        node_hidden: torch.Tensor,
        time_context: torch.Tensor,
        action_edges: torch.Tensor,
        step: int,
        compute_regularization: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        station_hidden = node_hidden[:, 1:]
        assignment = self.assignments(station_hidden, time_context[:, 1:])
        node_edge_scale, district_flow = self.edge_partition(assignment, action_edges, step)
        district_hidden = self.pool(station_hidden, assignment)
        district_adjacency = self.coarse_static_adjacency(assignment)
        district_hidden = self.static_block(district_hidden, district_adjacency)
        district_hidden = self.flow_block(district_hidden, district_flow)
        broadcast = torch.bmm(assignment, district_hidden)
        station_delta = self.broadcast(broadcast)
        delta = torch.cat([torch.zeros_like(node_hidden[:, :1]), station_delta], dim=1)
        regularization = self.regularization(assignment) if compute_regularization else {}
        return delta, node_edge_scale, assignment, regularization


class TimeContext(nn.Module):
    def __init__(self, node_dim: int, horizon: int) -> None:
        super().__init__()
        self.proj = mlp(8, node_dim, node_dim, layers=1)
        self.step_embedding = nn.Parameter(torch.zeros(int(horizon), int(node_dim)))

    @staticmethod
    def periodic_features(time_index: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        time = time_index.to(dtype=dtype)
        two_pi = 2.0 * math.pi
        day = two_pi * torch.remainder(time, 96.0) / 96.0
        week = two_pi * torch.remainder(time, 672.0) / 672.0
        return torch.stack(
            [
                torch.sin(day),
                torch.cos(day),
                torch.sin(2.0 * day),
                torch.cos(2.0 * day),
                torch.sin(week),
                torch.cos(week),
                torch.sin(2.0 * week),
                torch.cos(2.0 * week),
            ],
            dim=-1,
        )

    def forward(
        self,
        batch_size: int,
        graph_nodes: int,
        step: int,
        dtype: torch.dtype,
        device: torch.device,
        time_index: torch.Tensor | None,
    ) -> torch.Tensor:
        if time_index is None:
            context = torch.zeros(
                batch_size, self.step_embedding.shape[1], dtype=dtype, device=device
            )
        else:
            context = self.proj(self.periodic_features(time_index + int(step), dtype))
        context = context + self.step_embedding[int(step)].to(dtype=dtype, device=device)
        return context.unsqueeze(1).expand(-1, graph_nodes, -1)


class ZINBDecoder(nn.Module):
    def __init__(self, in_dim: int, node_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = mlp(in_dim, node_dim, 6, layers=2, dropout=dropout)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.net(features)
        zero_logits, raw_mu, raw_theta = raw.chunk(3, dim=-1)
        mu = F.softplus(raw_mu) + 1e-4
        theta = F.softplus(raw_theta) + 1e-4
        return zero_logits, mu, theta

    @staticmethod
    def expected(zero_logits: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        return (1.0 - torch.sigmoid(zero_logits)) * mu

    @staticmethod
    def nll(
        target: torch.Tensor, zero_logits: torch.Tensor, mu: torch.Tensor, theta: torch.Tensor
    ) -> torch.Tensor:
        with torch.autocast(device_type=target.device.type, enabled=False):
            target = target.float().clamp_min(0.0)
            zero_logits = zero_logits.float()
            mu = mu.float()
            theta = theta.float()
            log_theta_mu = torch.log(theta + mu)
            nb_log_prob = (
                torch.lgamma(target + theta)
                - torch.lgamma(theta)
                - torch.lgamma(target + 1.0)
                + theta * (torch.log(theta) - log_theta_mu)
                + target * (torch.log(mu) - log_theta_mu)
            )
            log_zero = -F.softplus(-zero_logits)
            log_nonzero = -F.softplus(zero_logits)
            zero_case = torch.logaddexp(log_zero, log_nonzero + nb_log_prob)
            nonzero_case = log_nonzero + nb_log_prob
            return -torch.where(target <= 0, zero_case, nonzero_case).mean()


class StateDeltaDecoder(nn.Module):
    def __init__(self, in_dim: int, node_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = mlp(in_dim, node_dim, 1, layers=2, dropout=dropout)
        zero_last_linear(self.net)

    def forward(self, features: torch.Tensor, previous_raw: torch.Tensor) -> torch.Tensor:
        delta = self.net(features).squeeze(-1)
        return F.softplus(previous_raw + delta, beta=5.0)


class RoaDreamer(nn.Module):
    def __init__(
        self,
        n_nodes: int,
        *,
        static_edge_index: torch.Tensor | None = None,
        static_edge_weight: torch.Tensor | None = None,
        node_dim: int = 64,
        latent_dim: int = 16,
        graph_layers: int = 2,
        horizon: int = 8,
        dropout: float = 0.1,
        kl_weight: float = 0.02,
        posterior_weight: float = 0.5,
        point_weight: float = 0.1,
        state_weight: float = 1.0,
        consistency_weight: float = 0.05,
        kl_balance: float = 0.8,
        free_nats: float = 1.0,
        n_districts: int = 16,
        district_link_weight: float = 0.01,
        district_balance_weight: float = 0.05,
        district_entropy_weight: float = 0.001,
        district_link_positive_index: torch.Tensor | None = None,
        district_link_negative_index: torch.Tensor | None = None,
        geo_spectral_dim: int = 8,
        geo_embedding_dim: int = 16,
        geo_strength: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_nodes = int(n_nodes)
        self.graph_nodes = self.n_nodes + 1
        self.node_dim = int(node_dim)
        self.latent_dim = int(latent_dim)
        self.graph_layers = int(graph_layers)
        self.horizon = int(horizon)
        self.dropout = float(dropout)
        self.kl_weight = float(kl_weight)
        self.posterior_weight = float(posterior_weight)
        self.point_weight = float(point_weight)
        self.state_weight = float(state_weight)
        self.consistency_weight = float(consistency_weight)
        self.kl_balance = float(kl_balance)
        self.free_nats = float(free_nats)
        self.n_districts = int(n_districts)
        self.district_link_weight = float(district_link_weight)
        self.district_balance_weight = float(district_balance_weight)
        self.district_entropy_weight = float(district_entropy_weight)
        self.geo_spectral_dim = int(geo_spectral_dim)
        self.geo_embedding_dim = int(geo_embedding_dim)
        self.geo_strength = float(geo_strength)

        adjacency = build_sparse_adjacency(self.graph_nodes, static_edge_index, static_edge_weight)
        self.register_buffer("static_adjacency", adjacency)
        self.state_encoder = StateEncoder(
            self.n_nodes, self.node_dim, self.graph_layers, self.dropout
        )
        self.transition_graph = StaticGraphBlock(self.node_dim, self.dropout)
        self.edge_flow = EdgeFlowMessagePassing(self.n_nodes, self.node_dim, self.dropout)
        self.time_context = TimeContext(self.node_dim, self.horizon)
        self.district = DistrictHierarchy(
            self.n_nodes,
            self.node_dim,
            self.n_districts,
            station_subgraph(adjacency, self.n_nodes),
            district_link_positive_index,
            district_link_negative_index,
            self.dropout,
            self.geo_spectral_dim,
            self.geo_embedding_dim,
            self.geo_strength,
        )
        self.initial_stats = nn.Linear(self.node_dim, self.latent_dim * 2)
        self.node_gru = nn.GRUCell(self.node_dim * 2 + self.latent_dim, self.node_dim)
        self.prior = nn.Linear(self.node_dim, self.latent_dim * 2)
        self.observation_encoder = mlp(
            3, self.node_dim, self.node_dim, layers=1, dropout=self.dropout
        )
        self.posterior = nn.Linear(self.node_dim * 2, self.latent_dim * 2)
        decoder_dim = self.node_dim + self.latent_dim
        self.flow_decoder = ZINBDecoder(decoder_dim, self.node_dim, self.dropout)
        state_decoder_dim = decoder_dim + 1 + 2 + 4 + self.node_dim
        self.state_decoder = StateDeltaDecoder(state_decoder_dim, self.node_dim, self.dropout)

    @property
    def model_config(self) -> dict[str, int | float | bool | str]:
        return {
            "architecture": ARCHITECTURE,
            "schema_version": SCHEMA_VERSION,
            "n_nodes": self.n_nodes,
            "node_dim": self.node_dim,
            "latent_dim": self.latent_dim,
            "graph_layers": self.graph_layers,
            "horizon": self.horizon,
            "dropout": self.dropout,
            "kl_weight": self.kl_weight,
            "posterior_weight": self.posterior_weight,
            "point_weight": self.point_weight,
            "state_weight": self.state_weight,
            "consistency_weight": self.consistency_weight,
            "kl_balance": self.kl_balance,
            "free_nats": self.free_nats,
            "n_districts": self.n_districts,
            "district_link_weight": self.district_link_weight,
            "district_balance_weight": self.district_balance_weight,
            "district_entropy_weight": self.district_entropy_weight,
            "geo_spectral_dim": self.geo_spectral_dim,
            "geo_embedding_dim": self.geo_embedding_dim,
            "geo_strength": self.geo_strength,
        }

    @staticmethod
    def stats(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, raw_std = raw.chunk(2, dim=-1)
        return mean, F.softplus(raw_std) + 0.1

    def initial_latent(
        self, init_state: torch.Tensor, *, sample: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.state_encoder(init_state, self.static_adjacency)
        mean, std = self.stats(self.initial_stats(hidden))
        latent = mean + std * torch.randn_like(std) if sample else mean
        return hidden, latent

    def transition(
        self,
        hidden: torch.Tensor,
        latent: torch.Tensor,
        action_edges: torch.Tensor,
        step: int,
        time_index: torch.Tensor | None,
        *,
        compute_district_regularization: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        graph_hidden = self.transition_graph(hidden, self.static_adjacency)
        time_context = self.time_context(
            hidden.shape[0], self.graph_nodes, step, hidden.dtype, hidden.device, time_index
        )
        district_delta, edge_scale, _, district_aux = self.district(
            graph_hidden,
            time_context,
            action_edges,
            step,
            compute_regularization=compute_district_regularization,
        )
        edge_hidden, edge_stats = self.edge_flow(
            graph_hidden,
            action_edges,
            step,
            edge_scale=edge_scale,
            validate_edges=False,
        )
        edge_hidden = edge_hidden + district_delta
        gru_input = torch.cat([edge_hidden, latent, time_context], dim=-1)
        next_hidden = self.node_gru(
            gru_input.reshape(-1, gru_input.shape[-1]), hidden.reshape(-1, self.node_dim)
        ).reshape_as(hidden)
        return next_hidden, edge_stats, time_context, district_aux

    def decode_flow_raw(
        self, hidden: torch.Tensor, latent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = torch.cat([hidden[:, 1:], latent[:, 1:]], dim=-1)
        zero_logits, mu, theta = self.flow_decoder(features)
        expected = self.flow_decoder.expected(zero_logits, mu)
        return expected, zero_logits, mu, theta

    def decode_state(
        self,
        hidden: torch.Tensor,
        latent: torch.Tensor,
        previous_state_std: torch.Tensor,
        flow_raw: torch.Tensor,
        edge_stats: torch.Tensor,
        time_context: torch.Tensor,
        state_scaler,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        previous_raw = state_scaler.inverse_torch(previous_state_std)
        features = torch.cat(
            [
                hidden[:, 1:],
                latent[:, 1:],
                previous_raw.unsqueeze(-1),
                flow_raw,
                edge_stats[:, 1:],
                time_context[:, 1:],
            ],
            dim=-1,
        )
        next_raw = self.state_decoder(features, previous_raw)
        return state_scaler.transform_torch(next_raw), next_raw

    def edge_action_delta(self, action_edges: torch.Tensor, step: int) -> torch.Tensor:
        step_id = action_edges[..., 0].long()
        origin = action_edges[..., 1].long()
        destination = action_edges[..., 2].long()
        count = action_edges[..., 3]
        valid = (step_id == int(step)) & (count > 0)
        delta = action_edges.new_zeros(action_edges.shape[0], self.n_nodes)
        origin_mask = valid & (origin > 0)
        destination_mask = valid & (destination > 0)
        delta.scatter_add_(
            1, (origin - 1).masked_fill(~origin_mask, 0), -count * origin_mask.to(count.dtype)
        )
        delta.scatter_add_(
            1,
            (destination - 1).masked_fill(~destination_mask, 0),
            count * destination_mask.to(count.dtype),
        )
        return delta

    def target_state_sequence(
        self,
        init_state: torch.Tensor,
        action_edges: torch.Tensor,
        target_flow: torch.Tensor,
        state_scaler,
        flow_scaler,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state_raw = state_scaler.inverse_torch(init_state)
        flow_raw = flow_scaler.inverse_torch(target_flow).clamp_min(0.0)
        raw_states = []
        std_states = []
        for step in range(target_flow.shape[1]):
            delta = self.edge_action_delta(action_edges, step).to(
                dtype=state_raw.dtype, device=state_raw.device
            )
            state_raw = (
                state_raw + flow_raw[:, step, :, 0] - flow_raw[:, step, :, 1] + delta
            ).clamp_min(0.0)
            raw_states.append(state_raw)
            std_states.append(state_scaler.transform_torch(state_raw))
        return torch.stack(std_states, dim=1), torch.stack(raw_states, dim=1)

    def balanced_kl(
        self,
        posterior_mean: torch.Tensor,
        posterior_std: torch.Tensor,
        prior_mean: torch.Tensor,
        prior_std: torch.Tensor,
    ) -> torch.Tensor:
        dynamic = normal_kl(
            posterior_mean.detach(), posterior_std.detach(), prior_mean, prior_std
        ).sum(dim=-1)
        representation = normal_kl(
            posterior_mean, posterior_std, prior_mean.detach(), prior_std.detach()
        ).sum(dim=-1)
        dynamic = dynamic.clamp_min(self.free_nats).mean()
        representation = representation.clamp_min(self.free_nats).mean()
        return self.kl_balance * dynamic + (1.0 - self.kl_balance) * representation

    def loss(
        self,
        init_state: torch.Tensor,
        action_edges: torch.Tensor,
        target_flow: torch.Tensor,
        state_scaler,
        flow_scaler,
        *,
        time_index: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        self.edge_flow.validate(action_edges)
        if target_flow.ndim != 4 or target_flow.shape[1:] != (self.horizon, self.n_nodes, 2):
            raise ValueError(
                f"expected target_flow shape (B,{self.horizon},{self.n_nodes},2), got {tuple(target_flow.shape)}"
            )
        target_flow_raw = flow_scaler.inverse_torch(target_flow).clamp_min(0.0)
        target_state_std, target_state_raw = self.target_state_sequence(
            init_state, action_edges, target_flow, state_scaler, flow_scaler
        )
        hidden, latent = self.initial_latent(init_state, sample=True)
        previous_state_std = init_state
        previous_state_raw = state_scaler.inverse_torch(init_state)

        prior_nlls = []
        posterior_nlls = []
        point_losses = []
        state_losses = []
        consistency_losses = []
        kl_losses = []
        district_link_losses = []
        district_balance_losses = []
        district_entropy_losses = []
        district_active_values = []
        district_usage_max_values = []
        predictions = []
        predicted_states = []

        for step in range(self.horizon):
            hidden, edge_stats, time_context, district_aux = self.transition(
                hidden,
                latent,
                action_edges,
                step,
                time_index,
                compute_district_regularization=True,
            )
            if district_aux:
                district_link_losses.append(district_aux["district_link"])
                district_balance_losses.append(district_aux["district_balance"])
                district_entropy_losses.append(district_aux["district_entropy"])
                district_active_values.append(district_aux["district_active"])
                district_usage_max_values.append(district_aux["district_usage_max"])
            prior_mean, prior_std = self.stats(self.prior(hidden))

            observation = torch.cat(
                [target_flow[:, step], target_state_std[:, step].unsqueeze(-1)], dim=-1
            )
            virtual_observation = observation.mean(dim=1, keepdim=True)
            observation = torch.cat([virtual_observation, observation], dim=1)
            observation_embedding = self.observation_encoder(observation)
            posterior_mean, posterior_std = self.stats(
                self.posterior(torch.cat([hidden, observation_embedding], dim=-1))
            )
            posterior_latent = posterior_mean + posterior_std * torch.randn_like(posterior_std)

            prior_flow_raw, prior_zero, prior_mu, prior_theta = self.decode_flow_raw(
                hidden, prior_mean
            )
            _, posterior_zero, posterior_mu, posterior_theta = self.decode_flow_raw(
                hidden, posterior_latent
            )
            predicted_state_std, predicted_state_raw = self.decode_state(
                hidden,
                prior_mean,
                previous_state_std,
                prior_flow_raw,
                edge_stats,
                time_context,
                state_scaler,
            )

            target_raw = target_flow_raw[:, step]
            prior_nlls.append(self.flow_decoder.nll(target_raw, prior_zero, prior_mu, prior_theta))
            posterior_nlls.append(
                self.flow_decoder.nll(target_raw, posterior_zero, posterior_mu, posterior_theta)
            )
            point_losses.append(
                F.smooth_l1_loss(torch.log1p(prior_flow_raw), torch.log1p(target_raw))
            )
            state_losses.append(F.smooth_l1_loss(predicted_state_std, target_state_std[:, step]))
            action_delta = self.edge_action_delta(action_edges, step).to(
                dtype=predicted_state_raw.dtype
            )
            physics_reference = (
                previous_state_raw + prior_flow_raw[..., 0] - prior_flow_raw[..., 1] + action_delta
            )
            consistency_losses.append(
                F.smooth_l1_loss(predicted_state_raw, physics_reference.clamp_min(0.0))
            )
            kl_losses.append(self.balanced_kl(posterior_mean, posterior_std, prior_mean, prior_std))

            predictions.append(flow_scaler.transform_torch(prior_flow_raw))
            predicted_states.append(predicted_state_std)
            latent = posterior_latent
            previous_state_std = predicted_state_std
            previous_state_raw = predicted_state_raw

        prior_nll = torch.stack(prior_nlls).mean()
        posterior_nll = torch.stack(posterior_nlls).mean()
        point_loss = torch.stack(point_losses).mean()
        state_loss = torch.stack(state_losses).mean()
        consistency_loss = torch.stack(consistency_losses).mean()
        kl_loss = torch.stack(kl_losses).mean()
        zero = prior_nll.new_zeros(())
        district_link_loss = (
            torch.stack(district_link_losses).mean() if district_link_losses else zero
        )
        district_balance_loss = (
            torch.stack(district_balance_losses).mean() if district_balance_losses else zero
        )
        district_entropy_loss = (
            torch.stack(district_entropy_losses).mean() if district_entropy_losses else zero
        )
        district_active = (
            torch.stack(district_active_values).mean() if district_active_values else zero
        )
        district_usage_max = (
            torch.stack(district_usage_max_values).mean() if district_usage_max_values else zero
        )
        total = (
            prior_nll
            + self.posterior_weight * posterior_nll
            + self.point_weight * point_loss
            + self.state_weight * state_loss
            + self.kl_weight * kl_loss
            + self.consistency_weight * consistency_loss
            + self.district_link_weight * district_link_loss
            + self.district_balance_weight * district_balance_loss
            + self.district_entropy_weight * district_entropy_loss
        )
        return {
            "loss": total,
            "prior_nll": prior_nll.detach(),
            "posterior_nll": posterior_nll.detach(),
            "point": point_loss.detach(),
            "state": state_loss.detach(),
            "kl": kl_loss.detach(),
            "consistency": consistency_loss.detach(),
            "district_link": district_link_loss.detach(),
            "district_balance": district_balance_loss.detach(),
            "district_entropy": district_entropy_loss.detach(),
            "district_active": district_active.detach(),
            "district_usage_max": district_usage_max.detach(),
            "district_strength": self.district.effective_flow_strength().detach(),
            "district_strength_raw": self.district.flow_split_strength.detach(),
            "pred_flow": torch.stack(predictions, dim=1).detach(),
            "pred_state": torch.stack(predicted_states, dim=1).detach(),
        }

    def rollout_with_states(
        self,
        init_state: torch.Tensor,
        action_edges: torch.Tensor,
        state_scaler,
        flow_scaler,
        *,
        time_index: torch.Tensor | None = None,
        sample: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.edge_flow.validate(action_edges)
        hidden, latent = self.initial_latent(init_state, sample=sample)
        previous_state_std = init_state
        flows = []
        states = []
        for step in range(self.horizon):
            hidden, edge_stats, time_context, _ = self.transition(
                hidden, latent, action_edges, step, time_index
            )
            prior_mean, prior_std = self.stats(self.prior(hidden))
            latent = prior_mean + prior_std * torch.randn_like(prior_std) if sample else prior_mean
            flow_raw, _, _, _ = self.decode_flow_raw(hidden, latent)
            previous_state_std, _ = self.decode_state(
                hidden,
                latent,
                previous_state_std,
                flow_raw,
                edge_stats,
                time_context,
                state_scaler,
            )
            flows.append(flow_scaler.transform_torch(flow_raw))
            states.append(previous_state_std)
        return torch.stack(flows, dim=1), torch.stack(states, dim=1)

    def rollout(
        self,
        init_state: torch.Tensor,
        action_edges: torch.Tensor,
        state_scaler,
        flow_scaler,
        *,
        time_index: torch.Tensor | None = None,
        sample: bool = False,
    ) -> torch.Tensor:
        flows, _ = self.rollout_with_states(
            init_state,
            action_edges,
            state_scaler,
            flow_scaler,
            time_index=time_index,
            sample=sample,
        )
        return flows
