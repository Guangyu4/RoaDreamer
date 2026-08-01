from __future__ import annotations

import inspect
import math
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from roadreamer.data import read_action_rows
from roadreamer.experiment import load_static_graph, validate_checkpoint
from roadreamer.model import (
    DistrictFlowBlock,
    DistrictGraphBlock,
    EdgeFlowMessagePassing,
    RoaDreamer,
    ZINBDecoder,
    laplacian_positional_encoding,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class IdentityScaler:
    def transform_torch(self, value: torch.Tensor) -> torch.Tensor:
        return value

    def inverse_torch(self, value: torch.Tensor) -> torch.Tensor:
        return value


def make_test_model(n_nodes: int = 5, horizon: int = 3) -> RoaDreamer:
    nodes = torch.arange(n_nodes + 1)
    edge_index = torch.stack([nodes, nodes], dim=0)
    return RoaDreamer(
        n_nodes,
        static_edge_index=edge_index,
        static_edge_weight=torch.ones(n_nodes + 1),
        node_dim=8,
        latent_dim=3,
        graph_layers=1,
        horizon=horizon,
        dropout=0.0,
    )


class EdgeFlowTests(unittest.TestCase):
    def test_duplicate_padding_and_order_invariance(self) -> None:
        torch.manual_seed(1)
        module = EdgeFlowMessagePassing(n_nodes=4, node_dim=6, dropout=0.0).eval()
        hidden = torch.randn(2, 5, 6)
        single = torch.tensor(
            [[[0, 1, 2, 4], [0, 0, 3, 2]], [[0, 2, 4, 3], [0, 4, 0, 1]]], dtype=torch.float32
        )
        split = torch.tensor(
            [
                [[0, 0, 3, 1], [0, 1, 2, 2], [0, 1, 2, 2], [0, 0, 3, 1], [0, 0, 0, 0]],
                [[0, 4, 0, 1], [0, 2, 4, 1], [0, 2, 4, 2], [0, 0, 0, 0], [0, 0, 0, 0]],
            ],
            dtype=torch.float32,
        )
        output_single, stats_single = module(hidden, single, 0)
        output_split, stats_split = module(hidden, split, 0)
        torch.testing.assert_close(output_single, output_split, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(stats_single, stats_split, atol=1e-6, rtol=1e-6)

    def test_invalid_edge_fails(self) -> None:
        module = EdgeFlowMessagePassing(n_nodes=4, node_dim=6, dropout=0.0)
        hidden = torch.randn(1, 5, 6)
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            module(hidden, torch.tensor([[[0, 5, 1, 1]]], dtype=torch.float32), 0)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            module(hidden, torch.tensor([[[0, 1, 2, -1]]], dtype=torch.float32), 0)


class ModelTests(unittest.TestCase):
    def test_zero_initialized_district_path_matches_node_transition(self) -> None:
        torch.manual_seed(7)
        model = make_test_model().eval()
        state = torch.rand(2, 5)
        action = torch.tensor(
            [[[0, 1, 2, 3], [1, 0, 3, 2]], [[0, 4, 5, 1], [1, 5, 0, 2]]], dtype=torch.float32
        )
        hidden, latent = model.initial_latent(state, sample=False)
        graph_hidden = model.transition_graph(hidden, model.static_adjacency)
        time_context = model.time_context(
            2, model.graph_nodes, 0, hidden.dtype, hidden.device, None
        )
        edge_hidden, edge_stats = model.edge_flow(graph_hidden, action, 0, validate_edges=False)
        gru_input = torch.cat([edge_hidden, latent, time_context], dim=-1)
        expected = model.node_gru(
            gru_input.reshape(-1, gru_input.shape[-1]), hidden.reshape(-1, model.node_dim)
        ).reshape_as(hidden)
        actual, actual_stats, _, _ = model.transition(hidden, latent, action, 0, None)
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
        torch.testing.assert_close(actual_stats, edge_stats, atol=0.0, rtol=0.0)

    def test_loss_backward_and_rollout_shapes(self) -> None:
        torch.manual_seed(2)
        model = make_test_model()
        scaler = IdentityScaler()
        state = torch.rand(2, 5) * 5
        action = torch.tensor(
            [
                [[0, 0, 1, 2], [1, 1, 2, 1], [2, 2, 0, 1]],
                [[0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 0, 1]],
            ],
            dtype=torch.float32,
        )
        target = torch.poisson(torch.full((2, 3, 5, 2), 0.5))
        output = model.loss(state, action, target, scaler, scaler)
        self.assertTrue(torch.isfinite(output["loss"]))
        output["loss"].backward()
        std_gradient = model.initial_stats.weight.grad[model.latent_dim :]
        self.assertGreater(float(std_gradient.abs().sum()), 0.0)
        flow, next_state = model.rollout_with_states(state, action, scaler, scaler)
        self.assertEqual(tuple(flow.shape), (2, 3, 5, 2))
        self.assertEqual(tuple(next_state.shape), (2, 3, 5))
        self.assertTrue((flow >= 0).all())
        self.assertTrue((next_state >= 0).all())

    def test_deterministic_and_sampled_rollouts(self) -> None:
        torch.manual_seed(3)
        model = make_test_model().eval()
        scaler = IdentityScaler()
        state = torch.rand(1, 5)
        action = torch.tensor([[[0, 1, 2, 2], [1, 2, 3, 1], [2, 3, 4, 1]]], dtype=torch.float32)
        deterministic_a = model.rollout(state, action, scaler, scaler, sample=False)
        deterministic_b = model.rollout(state, action, scaler, scaler, sample=False)
        torch.testing.assert_close(deterministic_a, deterministic_b)
        sampled_a = model.rollout(state, action, scaler, scaler, sample=True)
        sampled_b = model.rollout(state, action, scaler, scaler, sample=True)
        self.assertFalse(torch.equal(sampled_a, sampled_b))

    def test_public_api_has_no_action_raw(self) -> None:
        self.assertNotIn("action_raw", inspect.signature(RoaDreamer.loss).parameters)
        self.assertNotIn("action_raw", inspect.signature(RoaDreamer.rollout).parameters)

    def test_edge_flow_changes_prediction(self) -> None:
        torch.manual_seed(4)
        model = make_test_model().eval()
        scaler = IdentityScaler()
        state = torch.rand(1, 5)
        with_edges = torch.tensor([[[0, 1, 2, 5], [1, 2, 3, 4], [2, 3, 4, 3]]], dtype=torch.float32)
        no_edges = torch.zeros_like(with_edges)
        prediction_with_edges = model.rollout(state, with_edges, scaler, scaler)
        prediction_without_edges = model.rollout(state, no_edges, scaler, scaler)
        self.assertGreater(
            float((prediction_with_edges - prediction_without_edges).abs().max()), 1e-7
        )


class DistributionAndGraphTests(unittest.TestCase):
    def test_district_blocks_are_permutation_equivariant(self) -> None:
        torch.manual_seed(8)
        hidden = torch.randn(2, 4, 6)
        adjacency = torch.rand(2, 4, 4)
        adjacency = adjacency / adjacency.sum(dim=-1, keepdim=True)
        flow = torch.rand(2, 4, 4)
        permutation = torch.tensor([2, 0, 3, 1])
        graph = DistrictGraphBlock(6, 0.0).eval()
        dynamic = DistrictFlowBlock(6, 0.0).eval()
        graph_expected = graph(hidden, adjacency)[:, permutation]
        graph_actual = graph(hidden[:, permutation], adjacency[:, permutation][:, :, permutation])
        torch.testing.assert_close(graph_actual, graph_expected, atol=1e-6, rtol=1e-6)
        flow_expected = dynamic(hidden, flow)[:, permutation]
        flow_actual = dynamic(hidden[:, permutation], flow[:, permutation][:, :, permutation])
        torch.testing.assert_close(flow_actual, flow_expected, atol=1e-6, rtol=1e-6)
        for module in (graph, dynamic):
            for parameter in module.parameters():
                self.assertNotEqual(tuple(parameter.shape[:1]), (4,))

    def test_virtual_edges_stay_at_node_level(self) -> None:
        model = make_test_model(n_nodes=4)
        model.district.flow_split_strength.data.fill_(1.0)
        assignment = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]])
        model.district.n_districts = 2
        action = torch.tensor([[[0, 0, 1, 4], [0, 1, 2, 3], [0, 2, 3, 5]]], dtype=torch.float32)
        scale, district_flow = model.district.edge_partition(assignment, action, 0)
        self.assertEqual(float(scale[0, 0]), 1.0)
        self.assertEqual(float(scale[0, 1]), 1.0)
        self.assertEqual(float(scale[0, 2]), 0.0)
        self.assertEqual(float(district_flow.sum()), 5.0)

    def test_flow_strength_can_recover_from_negative_raw_value(self) -> None:
        model = make_test_model(n_nodes=4)
        model.district.flow_split_strength.data.fill_(-0.5)
        strength = model.district.effective_flow_strength()
        self.assertEqual(float(strength), 0.0)
        strength.backward()
        self.assertEqual(float(model.district.flow_split_strength.grad), 1.0)

    def test_zinb_is_finite_for_zero_and_large_counts(self) -> None:
        target = torch.tensor([[[0.0, 1000.0]]])
        logits = torch.tensor([[[20.0, -20.0]]], requires_grad=True)
        mu = torch.tensor([[[1e-4, 1000.0]]], requires_grad=True)
        theta = torch.tensor([[[1e-4, 100.0]]], requires_grad=True)
        loss = ZINBDecoder.nll(target, logits, mu, theta)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_bayarea_static_graph_is_row_normalized_and_topk_limited(self) -> None:
        graph_path = PROJECT_ROOT / "data" / "graphs" / "bayarea.npz"
        edge_index, edge_weight, link_positive, link_negative = load_static_graph(
            graph_path, n_nodes=654, top_k=16
        )
        row_sum = torch.zeros(655)
        row_sum.scatter_add_(0, edge_index[0], edge_weight)
        torch.testing.assert_close(row_sum, torch.ones_like(row_sum), atol=1e-5, rtol=1e-5)
        degree = torch.bincount(edge_index[0], minlength=655)
        self.assertLessEqual(int(degree[1:].max()), 17)
        self.assertEqual(int(degree[0]), 1)
        self.assertTrue((link_positive >= 0).all() and (link_positive < 654).all())
        self.assertTrue((link_negative >= 0).all() and (link_negative < 654).all())
        positive = {tuple(sorted(pair)) for pair in link_positive.t().tolist()}
        negative = {tuple(sorted(pair)) for pair in link_negative.t().tolist()}
        self.assertFalse(positive & negative)

    def test_compact_action_layout_preserves_requested_order(self) -> None:
        data_path = PROJECT_ROOT / "data" / "bayarea.h5"
        indices = np.array([10, 2, 3], dtype=np.int64)
        with h5py.File(data_path, "r") as handle:
            rows = read_action_rows(handle, indices)
            offsets = np.asarray(handle["action_offsets"][:], dtype=np.int64)
            for rows_for_sample, sample_index in zip(rows, indices, strict=True):
                expected = handle["action_values"][
                    int(offsets[sample_index]) : int(offsets[sample_index + 1])
                ]
                np.testing.assert_array_equal(rows_for_sample, expected)

    def test_legacy_checkpoint_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "incompatible"):
            validate_checkpoint({"model_name": "legacy_model"})


class GeographicPriorTests(unittest.TestCase):
    @staticmethod
    def path_graph(n_nodes: int) -> torch.Tensor:
        left = torch.arange(n_nodes - 1)
        right = left + 1
        index = torch.stack(
            [torch.cat([left, right]), torch.cat([right, left])], dim=0
        )
        value = torch.ones(index.shape[1])
        return torch.sparse_coo_tensor(index, value, (n_nodes, n_nodes)).coalesce()

    def test_spectral_position_excludes_the_trivial_mode(self) -> None:
        n_nodes, k = 12, 4
        encoding = laplacian_positional_encoding(self.path_graph(n_nodes), k)
        self.assertEqual(tuple(encoding.shape), (n_nodes, k))
        constant = torch.full((n_nodes,), 1.0 / math.sqrt(n_nodes))
        # every kept eigenvector is orthogonal to the trivial mode of a regular path graph
        for column in range(k):
            self.assertLess(abs(float(constant @ encoding[:, column])), 0.2)
        gram = encoding.t() @ encoding
        torch.testing.assert_close(gram, torch.eye(k), atol=1e-5, rtol=1e-5)

    def test_spectral_position_is_deterministic_and_padded(self) -> None:
        graph = self.path_graph(6)
        first = laplacian_positional_encoding(graph, 3)
        second = laplacian_positional_encoding(graph, 3)
        torch.testing.assert_close(first, second, atol=0.0, rtol=0.0)
        padded = laplacian_positional_encoding(self.path_graph(3), 5)
        self.assertEqual(tuple(padded.shape), (3, 5))
        torch.testing.assert_close(padded[:, 2:], torch.zeros(3, 3), atol=0.0, rtol=0.0)

    def test_prior_shifts_the_assignment_and_zero_strength_disables_it(self) -> None:
        torch.manual_seed(11)
        model = make_test_model().eval()
        hidden = torch.randn(2, model.n_nodes, model.node_dim)
        time_context = torch.randn(2, model.n_nodes, model.node_dim)
        prior = model.district.geographic_prior
        self.assertEqual(tuple(prior.spectral_position.shape), (model.n_nodes, 8))
        with torch.no_grad():
            anchored = model.district.assignments(hidden, time_context)
            prior.strength = 0.0
            plain = model.district.assignments(hidden, time_context)
        self.assertFalse(torch.allclose(anchored, plain, atol=1e-6))
        torch.testing.assert_close(
            plain.sum(dim=-1), torch.ones(2, model.n_nodes), atol=1e-5, rtol=1e-5
        )

    def test_prior_is_trained_only_through_the_station_embedding(self) -> None:
        model = make_test_model()
        prior = model.district.geographic_prior
        self.assertNotIn(
            "spectral_position", {name for name, _ in prior.named_parameters()}
        )
        self.assertIn("embedding", {name for name, _ in prior.named_parameters()})
        self.assertIn(
            "district.geographic_prior.spectral_position", model.state_dict().keys()
        )


if __name__ == "__main__":
    unittest.main()
