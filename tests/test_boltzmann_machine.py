# Copyright 2025 D-Wave
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import importlib.util
import inspect
import io
import itertools
import json
import math
import pickle
import unittest
import warnings
from unittest import mock

import numpy as np
import torch
from dimod import BinaryQuadraticModel

from dwave.plugins.torch import functional
from dwave.plugins.torch.bethe import fit_bethe
from dwave.plugins.torch.models.boltzmann_machine import GraphRestrictedBoltzmannMachine as GRBM
from dwave.plugins.torch.pseudolikelihood import fit_inverse_temperature, fit_pseudolikelihood
from dwave.plugins.torch.samplers import BlockSampler, TorchSampler, to_bqm
from dwave.system.temperatures import maximum_pseudolikelihood_temperature as mple
from tests.helper_functions import RecordedBernoulli, model_to_bqm, randspins, set_weights


def random_model(n: int, p: float, n_hidden: int = 0, seed: int = 0, connect_hidden=False) -> GRBM:
    """A model on a random graph with random weights; the last ``n_hidden`` nodes are hidden."""
    generator = torch.Generator().manual_seed(seed)
    hidden = set(range(n - n_hidden, n))
    edges = [
        (i, j) for i in range(n) for j in range(i + 1, n)
        if torch.rand((), generator=generator) < p
        and (connect_hidden or not (i in hidden and j in hidden))
    ]
    model = GRBM(range(n), edges, sorted(hidden) or None)
    set_weights(
        model,
        torch.randn(n, generator=generator),
        torch.randn(len(edges), generator=generator),
    )
    return model


class FixedHiddenSampler(TorchSampler):
    """A sampler that fills the hidden units with a fixed set of samples."""

    def __init__(self, model, hidden_samples):
        super().__init__(model)
        self.hidden_samples = torch.as_tensor(hidden_samples, dtype=torch.float32)

    def sample(self, spins=None):
        # One copy of every row for each of the fixed samples of the hidden units
        out = spins.unsqueeze(-2).repeat_interleave(len(self.hidden_samples), -2)
        out[..., self.model.hidden_idx] = self.hidden_samples
        return out

    def sample_biases(self, linear, quadratic):
        raise NotImplementedError


class TestGraphRestrictedBoltzmannMachine(unittest.TestCase):
    def setUp(self) -> None:
        # Create a triangle graph with an additional dangling vertex
        #       a
        #     / | \
        #    b--c  d
        # Note the node order is deliberately "dbac" in order to test variable orderings
        self.nodes = list("dbac")
        self.edges = [["a", "b"], ["a", "c"], ["a", "d"], ["b", "c"]]

        # Linear biases (d b a c) and quadratic biases (ab ac ad bc)
        self.bm = GRBM(
            self.nodes, self.edges,
            linear=dict(zip(self.nodes, [0.0, 1.0, 2.0, 3.0])),
            quadratic={("a", "b"): 1.0, ("a", "c"): 2.0, ("a", "d"): 3.0, ("b", "c"): 6.0},
        )

        self.ones = torch.ones(4).unsqueeze(0)
        self.mones = -torch.ones(4).unsqueeze(0)
        self.pmones = torch.tensor([[1, -1, 1, -1]], dtype=torch.float32)
        self.mpones = torch.tensor([[-1, 1, -1, 1]], dtype=torch.float32)

    # ------------------------------------------------------------------ construction ----------

    def test_constructor(self):
        bm = self.bm
        self.assertTupleEqual(bm.nodes, tuple(self.nodes))
        self.assertTupleEqual(bm.edges, tuple(tuple(e) for e in self.edges))
        self.assertDictEqual(dict(bm.node_to_idx), {"d": 0, "b": 1, "a": 2, "c": 3})
        self.assertListEqual([bm.nodes[bm.node_to_idx[v]] for v in self.nodes], self.nodes)
        self.assertEqual((4,), tuple(bm.quadratic.shape))
        self.assertEqual((4,), tuple(bm.linear.shape))
        self.assertEqual(4, bm.n_nodes)
        self.assertEqual(4, bm.n_edges)
        self.assertEqual(4, bm.n_visible)
        self.assertEqual(0, bm.n_hidden)
        self.assertTupleEqual(bm.visible_nodes, tuple(self.nodes))
        self.assertFalse(bm.connected_hidden)
        self.assertTrue(bm.connected_visible)
        self.assertIn("n_nodes=4, n_edges=4, n_hidden=0", repr(bm))

        with self.subTest("Quadratic biases are stored per edge, in the order of the edges"):
            torch.testing.assert_close(bm.quadratic, torch.tensor([1.0, 2.0, 3.0, 6.0]))
            # ("a", "d") has indices (2, 0); its endpoints are indexed in canonical order
            self.assertListEqual(bm.edge_idx_i.tolist(), [1, 2, 0, 1])
            self.assertListEqual(bm.edge_idx_j.tolist(), [2, 3, 2, 3])
            self.assertEqual(2, bm.edge_to_idx[("a", "d")])
            self.assertEqual(2, bm.edge_to_idx[("d", "a")])
            matrix = bm.quadratic_matrix(bm.quadratic)
            self.assertEqual((4, 4), tuple(matrix.shape))
            self.assertEqual(3.0, matrix[0, 2].item())
            self.assertEqual(3.0, matrix[2, 0].item())

        with self.subTest("Constructor weights as mappings, in any order of nodes and edges"):
            w1, w2 = 13337.14, 4812.23
            linear = {"a": w1, "c": 3.0, "b": 2.0, "d": 1.0}
            quadratic = {("c", "b"): w2, ("d", "a"): 7.0, ("a", "b"): 5.0, ("c", "a"): 6.0}
            bm = GRBM(self.nodes, self.edges, None, linear, quadratic)
            torch.testing.assert_close(bm.linear, torch.tensor([1.0, 2.0, w1, 3.0]))  # d b a c
            torch.testing.assert_close(bm.quadratic, torch.tensor([5.0, 6.0, 7.0, w2]))  # ab ac ad bc

        with self.subTest("Constructor weights as tensors, in the order of nodes and edges"):
            linear = torch.tensor([0.5, -1.5, 2.5, -3.5], dtype=torch.float64)
            quadratic = torch.tensor([1, 2, 3, 4])
            bm = GRBM(self.nodes, self.edges, linear=linear, quadratic=quadratic)
            torch.testing.assert_close(bm.linear, linear.float())
            torch.testing.assert_close(bm.quadratic, quadratic.float())
            self.assertTrue(bm.linear.requires_grad and bm.quadratic.requires_grad)

        with self.subTest("An initial inverse temperature of zero starts every bias at zero"):
            bm = GRBM(self.nodes, self.edges, init_beta=0)
            self.assertFalse(bm.quadratic.any() or bm.linear.any())

        with self.subTest("Edges among the visible and among the hidden units"):
            # hidden a: every edge but (b, c) has a hidden endpoint; hidden b and c are adjacent
            hidden_a = GRBM(self.nodes, self.edges, hidden_nodes=["a"])
            self.assertEqual((hidden_a.connected_hidden, hidden_a.connected_visible), (False, True))
            star = GRBM(self.nodes, self.edges[:3], hidden_nodes=["a"])
            self.assertEqual((star.connected_hidden, star.connected_visible), (False, False))
            hidden_bc = GRBM(self.nodes, self.edges, hidden_nodes=["b", "c"])
            self.assertEqual((hidden_bc.connected_hidden, hidden_bc.connected_visible), (True, True))

    def test_constructor_mapping_must_name_every_entry(self):
        # dimod reads a mapping that leaves an edge out as a bias of zero for that edge. The
        # constructor would keep a random initial bias there, so it refuses such a mapping
        nodes, edges = ["a", "b", "c"], [("a", "b"), ("b", "c")]
        with self.assertRaisesRegex(
            ValueError, r"`quadratic` mapping names 1 of the 2 edges; missing: \('b', 'c'\)\."
        ):
            GRBM(nodes, edges, quadratic={("a", "b"): -1.0})
        with self.assertRaisesRegex(
            ValueError, r"`linear` mapping names 1 of the 3 nodes; missing: 'a', 'c'\."
        ):
            GRBM(nodes, edges, linear={"b": 0.5})
        with self.assertRaisesRegex(ValueError, "names 0 of the 2 edges"):
            GRBM(nodes, edges, quadratic={})
        with self.assertRaisesRegex(ValueError, "names 0 of the 3 nodes"):
            GRBM(nodes, edges, linear={})
        with self.assertRaisesRegex(ValueError, r"names 1 of the 5 nodes; missing: 0, 1, 2, \.\.\.\."):
            GRBM(range(5), [], linear={4: 1.0})  # at most three are listed

        with self.subTest("A key that is not a node or an edge is reported as such"):
            with self.assertRaisesRegex(ValueError, "Node 'z' is not in the model"):
                GRBM(nodes, edges, linear={"z": 1.0})
            with self.assertRaisesRegex(ValueError, r"Edge \('a', 'c'\) is not in the model"):
                GRBM(nodes, edges, quadratic={("a", "c"): 1.0})

        with self.subTest("Complete mappings give the energies of dimod for the same mappings"):
            linear = {"a": 0.0, "b": 0.5, "c": 0.0}
            quadratic = {("b", "a"): -1.0, ("b", "c"): 0.0}  # (a, b) in the other orientation
            model = GRBM(nodes, edges, linear=linear, quadratic=quadratic)
            bqm = BinaryQuadraticModel(linear, quadratic, 0.0, "SPIN")
            spins = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)))
            expected = torch.tensor(bqm.energies((spins.numpy(), nodes)), dtype=torch.float32)
            torch.testing.assert_close(model(spins), expected)

        with self.subTest("A model without edges has no edge to name"):
            self.assertEqual(0, GRBM(nodes, [], quadratic={}).n_edges)

        with self.subTest("The setters update the entries that a mapping names"):
            model = GRBM(nodes, edges, init_beta=0)
            model.set_quadratic({("a", "b"): -1.0})
            model.set_linear({"b": 0.5})
            torch.testing.assert_close(model.quadratic, torch.tensor([-1.0, 0.0]))
            torch.testing.assert_close(model.linear, torch.tensor([0.0, 0.5, 0.0]))

    def test_public_parameters_and_buffers(self):
        bm = GRBM([0, 1, 2], [(0, 1), (1, 2)], hidden_nodes=[2])
        self.assertListEqual(["linear", "quadratic"], [name for name, _ in bm.named_parameters()])
        self.assertListEqual(
            ["edge_idx_i", "edge_idx_j", "visible_idx", "hidden_idx", "graph_json"],
            [name for name, _ in bm.named_buffers()],
        )
        # The index buffers are derived from the constructor arguments and are not saved; the
        # record of the graph is saved with the biases, whose positions it explains
        self.assertListEqual(["linear", "quadratic", "graph_json"], list(bm.state_dict()))
        with self.assertRaises(TypeError):
            bm.linear = torch.zeros(3)  # torch refuses to replace a parameter by a tensor

    def test_graph_attributes(self):
        bm = GRBM([0, 1, 2], [(0, 1), (1, 2)], hidden_nodes=[2])
        for name in ("nodes", "edges", "hidden_nodes", "visible_nodes"):
            with self.subTest(name):
                self.assertIsInstance(getattr(bm, name), tuple)
        self.assertDictEqual({0: 0, 1: 1, 2: 2}, bm.node_to_idx)
        self.assertDictEqual({(0, 1): 0, (1, 0): 0, (1, 2): 1, (2, 1): 1}, bm.edge_to_idx)
        self.assertFalse(hasattr(bm, "idx_to_node"))
        self.assertFalse(hasattr(bm, "adjacency"))

    def test_hidden_nodes_label_the_hidden_columns(self):
        # hidden_nodes is in the order of hidden_idx, whatever order the hidden nodes were
        # given in, as visible_nodes is in the order of visible_idx
        bm = GRBM(
            [0, 1, 2, 3, 4], [(0, 3), (0, 1), (2, 3), (2, 1), (4, 3), (4, 1)], hidden_nodes=[3, 1],
            linear={0: 0.0, 1: 0.3, 2: 0.0, 3: -0.2, 4: 0.0},
            quadratic={(0, 3): 0.1, (0, 1): 0.2, (2, 3): 0.3, (2, 1): 0.4, (4, 3): 0.5, (4, 1): 0.6},
        )
        self.assertListEqual([1, 3], bm.hidden_idx.tolist())
        self.assertTupleEqual((1, 3), bm.hidden_nodes)
        self.assertTupleEqual((0, 2, 4), bm.visible_nodes)
        # Expected hidden spins given s_0 = 1, s_2 = -1, s_4 = 1, by node: the fields are
        # 0.3 + 0.2 - 0.4 + 0.6 = 0.7 at node 1 and -0.2 + 0.1 - 0.3 + 0.5 = 0.1 at node 3
        expected = bm.conditional_expectation(bm.pad_visible(torch.tensor([[1.0, -1.0, 1.0]])))
        by_node = dict(zip(bm.hidden_nodes, expected[0, bm.hidden_idx].tolist()))
        self.assertAlmostEqual(-math.tanh(0.7), by_node[1], places=6)
        self.assertAlmostEqual(-math.tanh(0.1), by_node[3], places=6)

    def test_deepcopy_and_pickle(self):
        # Common PyTorch workflows (e.g. averaged models) deep-copy or pickle whole modules
        bm = GRBM([0, 1, 2], [(0, 1), (1, 2)], hidden_nodes=[2], linear={0: 0.0, 1: 0.5, 2: 0.0})
        for label, clone in (("deepcopy", copy.deepcopy(bm)),
                             ("pickle", pickle.loads(pickle.dumps(bm)))):
            with self.subTest(label):
                self.assertTupleEqual(bm.nodes, clone.nodes)
                self.assertTupleEqual(bm.hidden_nodes, clone.hidden_nodes)
                self.assertDictEqual(bm.node_to_idx, clone.node_to_idx)
                torch.testing.assert_close(bm.linear, clone.linear)
                torch.testing.assert_close(bm.quadratic, clone.quadratic)
                self.assertTrue(torch.equal(bm.edge_idx_i, clone.edge_idx_i))
                self.assertTrue(torch.equal(bm.graph_json, clone.graph_json))
                clone.load_state_dict(bm.state_dict())

    def test_default_quadratic_initialization_uses_connectivity(self):
        nodes = list("abcd")
        edges = [("a", "b"), ("a", "c"), ("a", "d"), ("b", "c")]
        degrees = torch.tensor([3.0, 2.0, 2.0, 1.0])
        edge_idx_i = torch.tensor([0, 0, 0, 1])
        edge_idx_j = torch.tensor([1, 2, 3, 2])
        # Standard deviation beta_0 / (deg u deg v)^(1/4) with the default beta_0 = 0.25
        expected_std = 0.25 / (degrees[edge_idx_i] * degrees[edge_idx_j])**0.25

        torch.manual_seed(1234)
        expected_quadratic = torch.randn(len(edges)) * expected_std

        torch.manual_seed(1234)
        bm = GRBM(nodes, edges)

        torch.testing.assert_close(bm.linear, torch.zeros(len(nodes)))
        torch.testing.assert_close(bm.quadratic, expected_quadratic)

        with self.subTest("The initial inverse temperature scales the couplings"):
            torch.manual_seed(1234)
            bm = GRBM(nodes, edges, init_beta=0.5)
            torch.testing.assert_close(bm.quadratic, 2 * expected_quadratic)

        with self.subTest("The default reproduces Hinton's 0.01 on a 784-by-500 machine"):
            # Every visible unit has degree 500 and every hidden unit degree 784
            self.assertAlmostEqual(0.25 / (784 * 500) ** 0.25, 0.01, places=4)

        with self.subTest("The default is the initial temperature of 4 that the argument replaced"):
            # Bit for bit: a model built under a seed starts where it started before
            old_std = 1 / (4.0 * (degrees[edge_idx_i] * degrees[edge_idx_j])**0.25)
            self.assertTrue(torch.equal(expected_std, old_std))
            torch.manual_seed(1234)
            self.assertTrue(torch.equal(GRBM(nodes, edges).quadratic, expected_quadratic))
            with self.assertRaisesRegex(TypeError, "init_temperature"):
                GRBM(nodes, edges, init_temperature=4.0)

        with self.subTest("Zero gives zero couplings"):
            for zero in (0, 0.0):
                bm = GRBM(nodes, edges, init_beta=zero)
                self.assertEqual((torch.float32, 0), (bm.quadratic.dtype, int(bm.quadratic.count_nonzero())))

        # Negative, NaN and infinite values would give biases of the wrong sign, NaN or infinite
        for bad in (-1.0, -1e-9, math.nan, math.inf, -math.inf):
            with self.assertRaisesRegex(ValueError, "`init_beta` must be finite and not negative"):
                GRBM(nodes, edges, init_beta=bad)
        self.assertTrue(GRBM(nodes, edges, init_beta=1e3).quadratic.isfinite().all())

    def test_default_quadratic_initialization_edgeless(self):
        bm = GRBM([0, 1, 2], [])
        torch.testing.assert_close(bm.linear, torch.zeros(3))
        torch.testing.assert_close(bm.quadratic, torch.zeros(0))
        self.assertEqual(0, bm.n_edges)
        torch.testing.assert_close(bm(torch.ones(2, 3)), torch.zeros(2))

    def test_generator_of_the_initial_biases(self):
        # The one draw of the model, its random initial quadratic biases, takes a generator;
        # left out, it is drawn from the global generator as it was before the argument existed
        nodes = list("abcd")
        edges = [("a", "b"), ("a", "c"), ("a", "d"), ("b", "c")]
        degrees = torch.tensor([3.0, 2.0, 2.0, 1.0])
        std = 0.25 / (degrees[[0, 0, 0, 1]] * degrees[[1, 2, 3, 2]]) ** 0.25
        self.assertEqual("generator", list(inspect.signature(GRBM).parameters)[-1])

        # What one model draws from a generator seeded with 1234, what a second model draws
        # after it, and the state of the generator between the two
        reference = torch.Generator().manual_seed(1234)
        expected = torch.randn(4, generator=reference) * std
        state_after_one = reference.get_state()
        expected_second = torch.randn(4, generator=reference) * std

        with self.subTest("Left out: the global generator, which advances by one draw per edge"):
            torch.manual_seed(1234)
            self.assertTrue(torch.equal(torch.randn(4) * std, expected))  # the draw of before
            next_draws = torch.rand(3)
            torch.manual_seed(1234)
            self.assertTrue(torch.equal(GRBM(nodes, edges).quadratic, expected))
            self.assertTrue(torch.equal(torch.rand(3), next_draws))
            torch.manual_seed(1234)
            self.assertTrue(torch.equal(GRBM(nodes, edges, generator=None).quadratic, expected))

        with self.subTest("Given: the same draws from it, and the global generator is untouched"):
            torch.manual_seed(99)
            global_state = torch.get_rng_state()
            generator = torch.Generator().manual_seed(1234)
            bm = GRBM(nodes, edges, generator=generator)
            self.assertTrue(torch.equal(bm.quadratic, expected))
            torch.testing.assert_close(bm.linear, torch.zeros(4))
            # The generator has advanced: a second model continues its stream
            self.assertTrue(torch.equal(generator.get_state(), state_after_one))
            second = GRBM(nodes, edges, generator=generator)
            self.assertTrue(torch.equal(second.quadratic, expected_second))
            self.assertTrue(torch.equal(torch.get_rng_state(), global_state))

        with self.subTest("init_beta=0 with a generator: zero biases, and the draw is made"):
            torch.manual_seed(99)
            global_state = torch.get_rng_state()
            generator = torch.Generator().manual_seed(1234)
            bm = GRBM(nodes, edges, init_beta=0, generator=generator)
            self.assertEqual(0, int(bm.quadratic.count_nonzero()))
            self.assertTrue(torch.equal(torch.get_rng_state(), global_state))
            # so that the stream a generator continues does not depend on init_beta
            self.assertTrue(torch.equal(generator.get_state(), state_after_one))

        with self.subTest("Biases given: they replace the draw, which is made all the same"):
            generator = torch.Generator().manual_seed(1234)
            given = torch.tensor([1.0, 2.0, 3.0, 4.0])
            bm = GRBM(nodes, edges, quadratic=given, generator=generator)
            torch.testing.assert_close(bm.quadratic, given)
            self.assertTrue(torch.equal(generator.get_state(), state_after_one))

        with self.subTest("A seed is not a generator"):
            for bad in (0, 1234.0, "seed", torch.manual_seed):
                with self.assertRaisesRegex(TypeError, "^`generator` must be a torch.Generator.*got"):
                    GRBM(nodes, edges, generator=bad)

    def test_invalid_graphs(self):
        with self.assertRaisesRegex(ValueError, "Self-loops are not allowed"):
            GRBM(list("dbac"), [["a", "a"], ["a", "c"], ["a", "d"], ["b", "c"]])
        with self.assertRaisesRegex(ValueError, "Duplicate edges"):
            GRBM(list("abc"), [("a", "b"), ("b", "a")])
        with self.assertRaisesRegex(ValueError, "Duplicate edges"):
            GRBM(list("abc"), [("a", "b"), ("a", "b")])
        with self.assertRaisesRegex(ValueError, "duplicate entries"):
            GRBM(list("aab"), [("a", "b")])
        with self.assertRaisesRegex(ValueError, "not a node"):
            GRBM(list("ab"), [("a", "z")])
        with self.assertRaisesRegex(ValueError, "Hidden nodes .* are not nodes"):
            GRBM(list("ab"), [("a", "b")], hidden_nodes=["z"])
        with self.assertRaisesRegex(ValueError, "`hidden_nodes` contains duplicate"):
            GRBM(list("ab"), [("a", "b")], hidden_nodes=["a", "a"])

    def test_set_quadratic(self):
        # Reversed orientation of edge ("a", "b"); stored at [idx(b), idx(a)] = [1, 2]
        self.bm.set_quadratic({("b", "a"): 999})
        self.assertEqual(999, self.bm.quadratic[0].item())
        self.bm.set_quadratic({})
        with self.subTest("Several edges in mixed orientations"):
            self.bm.set_quadratic({("c", "a"): 7, ("a", "d"): 8, ("b", "c"): 9})
            torch.testing.assert_close(self.bm.quadratic, torch.tensor([999.0, 7.0, 8.0, 9.0]))

    def test_set_quadratic_unknown_edge(self):
        quadratic = self.bm.quadratic.detach().clone()
        with self.assertRaisesRegex(ValueError, r"Edge \('d', 'b'\) is not in the model"):
            self.bm.set_quadratic({("d", "b"): 999})
        with self.subTest("Self-loops and unknown nodes are not edges"):
            with self.assertRaisesRegex(ValueError, r"Edge \('a', 'a'\) is not in the model"):
                self.bm.set_quadratic({("a", "a"): 999})
            with self.assertRaisesRegex(ValueError, r"Edge \('a', 'z'\) is not in the model"):
                self.bm.set_quadratic({("a", "z"): 999})
        with self.subTest("A rejected call leaves every bias unchanged"):
            with self.assertRaisesRegex(ValueError, r"Edge \('d', 'c'\) is not in the model"):
                self.bm.set_quadratic({("a", "b"): 999, ("d", "c"): 999})
        torch.testing.assert_close(self.bm.quadratic, quadratic)

    def test_set_linear(self):
        self.bm.set_linear({"d": 999})
        self.assertEqual(999, self.bm.linear[0].item())
        with self.assertRaisesRegex(ValueError, "Node 'z' is not in the model"):
            self.bm.set_linear({"z": 1.0})
        self.bm.set_linear({})

    def test_set_biases_from_tensors(self):
        # A tensor holds the bias of every node or edge, in their order, and is cast to the
        # dtype of the parameter it is copied into, which stays the same leaf
        linear, quadratic = self.bm.linear, self.bm.quadratic
        self.bm.set_linear(torch.tensor([4.0, 3.0, 2.0, 1.0], dtype=torch.float64))
        self.bm.set_quadratic(torch.tensor([9, 8, 7, 6]))
        self.assertIs(self.bm.linear, linear)
        self.assertIs(self.bm.quadratic, quadratic)
        torch.testing.assert_close(self.bm.linear, torch.tensor([4.0, 3.0, 2.0, 1.0]))
        torch.testing.assert_close(self.bm.quadratic, torch.tensor([9.0, 8.0, 7.0, 6.0]))
        with self.assertRaisesRegex(ValueError, r"Expected 4 linear biases \(one per node\)"):
            self.bm.set_linear(torch.zeros(3))
        with self.assertRaisesRegex(ValueError, r"Expected 4 quadratic biases \(one per edge\)"):
            self.bm.set_quadratic(torch.zeros(4, 4))
        torch.testing.assert_close(self.bm.quadratic, torch.tensor([9.0, 8.0, 7.0, 6.0]))

        with self.subTest("A matrix of couplings is read at the edges"):
            # nodes d b a c: the couplings of a tensor indexed like the nodes
            matrix = torch.arange(16.0).reshape(4, 4)
            matrix = matrix + matrix.T
            self.bm.set_quadratic(self.bm.quadratic_from_matrix(matrix))
            # edges ab ac ad bc at (1, 2), (2, 3), (0, 2), (1, 3)
            expected = torch.stack([matrix[1, 2], matrix[2, 3], matrix[0, 2], matrix[1, 3]])
            torch.testing.assert_close(self.bm.quadratic, expected)
            on_edges = torch.zeros(4, 4)
            for (i, j), value in zip(((1, 2), (2, 3), (0, 2), (1, 3)), expected.tolist()):
                on_edges[i, j] = on_edges[j, i] = value
            torch.testing.assert_close(self.bm.quadratic_matrix(), on_edges)

    # ------------------------------------------------------------------ energies --------------

    def test_forward(self):
        # Linear biases for reference:
        # 0 1 2 3
        # d b a c
        # Edge list and weights for reference:
        # [["a", "b"], ["a", "c"], ["a", "d"], ["b", "c"]]
        #       1           2           3           6
        with self.subTest("Manually-computed energies"):
            self.assertEqual(18, self.bm(self.ones).item())
            self.assertEqual(6, self.bm(self.mones).item())
            self.assertEqual(4, self.bm(self.pmones).item())
            self.assertEqual(8, self.bm(self.mpones).item())
            batch = torch.vstack([self.ones, self.ones, self.ones, self.pmones])
            self.assertListEqual([18, 18, 18, 4], self.bm(batch).tolist())

        with self.subTest("Arbitrary leading dimensions"):
            energies = self.bm(batch.reshape(2, 2, 4))
            self.assertEqual((2, 2), tuple(energies.shape))
            self.assertListEqual([18, 18, 18, 4], energies.flatten().tolist())

        with self.subTest("Arbitrary-valued weights should match dimod.BQM energy on all 16 configurations"):
            set_weights(self.bm, torch.linspace(-412, 23, 4), torch.linspace(-0.4, 4, 16)[:4])
            bqm = model_to_bqm(self.bm)
            spins = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=4)))
            en_bqm = torch.tensor(bqm.energies((spins.numpy(), "dbac")), dtype=torch.float32)
            torch.testing.assert_close(self.bm(spins), en_bqm)

    def test_forward_matches_dimod_random_graph(self):
        model = random_model(30, 0.3, seed=7)
        bqm = model_to_bqm(model)
        spins = randspins(17, 30, seed=1)
        expected = torch.tensor(bqm.energies((spins.numpy(), model.nodes)), dtype=torch.float32)
        torch.testing.assert_close(model(spins), expected)

    def test_coupling(self):
        bm = self.bm
        matrix = bm.quadratic_matrix(bm.quadratic)
        torch.testing.assert_close(matrix, matrix.T)
        torch.testing.assert_close(matrix.diagonal(), torch.zeros(4))
        torch.testing.assert_close(matrix[bm.edge_idx_i, bm.edge_idx_j], bm.quadratic)
        torch.testing.assert_close(matrix[bm.edge_idx_j, bm.edge_idx_i], bm.quadratic)
        self.assertEqual(8, int((matrix != 0).sum()))

        with self.subTest("Couplings of other quadratic biases"):
            torch.testing.assert_close(bm.quadratic_matrix(2 * bm.quadratic), 2 * matrix)

        with self.subTest("Only the per-edge biases are stored"):
            self.assertEqual(bm.n_nodes + bm.n_edges, sum(p.numel() for p in bm.parameters()))
            self.assertFalse(hasattr(bm, "coupling"))

    def test_effective_field(self):
        # nodes d b a c; fields h_k + sum_l J_kl s_l
        spins = torch.tensor([[1.0, 1.0, -1.0, -1.0],
                              [-1.0, -1.0, 1.0, -1.0]])
        expected = torch.tensor([
            # d: 0 + J_ad s_a       b: 1 + J_ab s_a + J_bc s_c      a: 2 + J_ab s_b + J_ac s_c + J_ad s_d   c: 3 + J_ac s_a + J_bc s_b
            [0 + 3 * -1, 1 + 1 * -1 + 6 * -1, 2 + 1 * 1 + 2 * -1 + 3 * 1, 3 + 2 * -1 + 6 * 1],
            [0 + 3 * 1, 1 + 1 * 1 + 6 * -1, 2 + 1 * -1 + 2 * -1 + 3 * -1, 3 + 2 * 1 + 6 * -1],
        ], dtype=torch.float32)
        torch.testing.assert_close(self.bm.effective_field(spins), expected)

        with self.subTest("Subset of nodes"):
            idx = torch.tensor([2, 0])
            torch.testing.assert_close(self.bm.effective_field(spins, idx=idx), expected[:, [2, 0]])

        with self.subTest("Precomputed coupling matrix"):
            coupling = self.bm.quadratic_matrix(self.bm.quadratic)
            torch.testing.assert_close(self.bm.effective_field(spins, quadratic_matrix=coupling), expected)
            torch.testing.assert_close(
                self.bm.effective_field(spins, idx=idx, quadratic_matrix=coupling), expected[:, [2, 0]]
            )
            with self.assertRaisesRegex(ValueError, "not both"):
                self.bm.effective_field(spins, quadratic=self.bm.quadratic, quadratic_matrix=coupling)
            torch.testing.assert_close(self.bm.effective_field(spins, quadratic=self.bm.quadratic), expected)

        with self.subTest("Explicit biases override the parameters"):
            torch.testing.assert_close(
                self.bm.effective_field(spins, linear=torch.zeros(4)), expected - self.bm.linear
            )
            torch.testing.assert_close(
                self.bm.effective_field(spins, quadratic=torch.zeros(4)),
                self.bm.linear.expand_as(expected),
            )

        with self.subTest("Explicit biases must be batched like the model's own"):
            with self.assertRaisesRegex(ValueError, "same batch of models"):
                self.bm.effective_field(spins, linear=torch.zeros(2, 4))
            with self.assertRaisesRegex(ValueError, "same batch of models"):
                self.bm.effective_field(spins, quadratic=torch.zeros(2, 4))

        with self.subTest("NaN spins contribute nothing"):
            padded = spins.clone()
            padded[:, 2] = torch.nan  # unknown a
            expected_nan = expected.clone()
            expected_nan[:, 0] -= 3 * spins[:, 2]  # d loses J_ad s_a
            expected_nan[:, 1] -= 1 * spins[:, 2]
            expected_nan[:, 3] -= 2 * spins[:, 2]
            expected_nan[:, 2] = 2 + 1 * spins[:, 1] + 2 * spins[:, 3] + 3 * spins[:, 0]
            torch.testing.assert_close(self.bm.effective_field(padded), expected_nan)

        with self.subTest("Arbitrary leading dimensions"):
            fields = self.bm.effective_field(spins.reshape(2, 1, 4))
            self.assertEqual((2, 1, 4), tuple(fields.shape))

    def test_effective_field_is_energy_gradient(self):
        model = random_model(12, 0.5, seed=3)
        spins = randspins(6, 12, seed=4).requires_grad_()
        grad, = torch.autograd.grad(model(spins).sum(), spins)
        torch.testing.assert_close(grad, model.effective_field(spins.detach()))

    def test_moments(self):
        spins = torch.vstack([self.ones, self.pmones, self.mpones])
        moments = self.bm.moments(spins)
        self.assertEqual((8,), tuple(moments.shape))
        # The mean spins, then the mean products along the edges ab, ac, ad, bc (node order
        # d b a c)
        torch.testing.assert_close(moments[:4], spins.mean(0))
        torch.testing.assert_close(
            moments[4:], (spins[:, [2, 2, 2, 1]] * spins[:, [1, 3, 0, 3]]).mean(0)
        )
        mean_energy = moments @ torch.cat([self.bm.linear, self.bm.quadratic])
        torch.testing.assert_close(mean_energy, self.bm(spins).mean())

        with self.subTest("The mean of the sufficient statistics of every configuration"):
            statistics = self.bm.sufficient_statistics(spins)
            self.assertEqual((3, 8), tuple(statistics.shape))
            torch.testing.assert_close(moments, statistics.mean(0))
            torch.testing.assert_close(
                statistics @ torch.cat([self.bm.linear, self.bm.quadratic]), self.bm(spins)
            )

        with self.subTest("Arbitrary leading dimensions"):
            torch.testing.assert_close(self.bm.moments(spins.reshape(3, 1, 4)), moments)

        with self.assertRaisesRegex(ValueError, "^spins must have one column for each of the 4 variables"):
            self.bm.moments(torch.ones(3, 5))

        with self.subTest("Expectations of spins are accepted and bits are not"):
            halved = self.bm.moments(0.5 * spins)
            torch.testing.assert_close(halved[:4], 0.5 * moments[:4])
            torch.testing.assert_close(halved[4:], 0.25 * moments[4:])
            with self.assertRaisesRegex(ValueError, "^spins must hold spins or soft spins.*these are bits"):
                self.bm.moments((spins + 1) / 2)
            with self.assertRaisesRegex(ValueError, r"^spins must hold values in \[-1, 1\]"):
                self.bm.moments(2 * spins)
            with self.assertRaisesRegex(ValueError, "^spins must hold finite values"):
                self.bm.moments(spins * torch.tensor([1.0, torch.nan, 1.0, 1.0]))
            with self.assertRaisesRegex(ValueError, "^spins must have a floating dtype"):
                self.bm.moments(spins.long())
            with self.assertRaisesRegex(TypeError, "^spins must be a torch.Tensor"):
                self.bm.moments(spins.tolist())

        with self.subTest("A mean needs a configuration"):
            # The means of no configuration used to be NaN, without an error
            with self.assertRaisesRegex(ValueError, "^spins must hold at least one configuration"):
                self.bm.moments(spins[:0])

        with self.subTest("No bias is read: the moments keep the dtype of the spins"):
            double = self.bm.moments(spins.double())
            self.assertEqual(torch.float64, double.dtype)
            torch.testing.assert_close(double, moments.double())

    # ------------------------------------------------------------------ functions and fits ----

    def test_methods_are_the_functions_behind_a_check(self):
        # The model computes with dwave.plugins.torch.functional: it checks its arguments, picks
        # the blocks of its biases that belong to the visible and the hidden units, and adds
        # nothing to what the functions return
        model = random_model(7, 0.6, n_hidden=3, seed=8)
        complete, observations = randspins(6, 7, seed=1), randspins(5, 4, seed=2)
        visible, hidden = model.visible_idx, model.hidden_idx
        with torch.no_grad():
            matrix = model.quadratic_matrix()
            energies = functional.energy(complete, model.linear, matrix)
            self.assertTrue(torch.equal(model(complete), energies))
            self.assertTrue(torch.equal(model.energy(complete), energies))

            kept = functional.energy(
                observations, model.linear[visible], matrix[visible.unsqueeze(-1), visible]
            )
            fields = functional.effective_field(
                observations, model.linear[hidden], matrix[visible.unsqueeze(-1), hidden]
            )
            self.assertTrue(torch.equal(
                model.free_energy(observations, 0.7), functional.free_energy(kept, fields, 0.7)
            ))
            self.assertTrue(torch.equal(
                model.quasi_objective(data=observations, samples=complete),
                functional.free_energy(kept, fields).mean() - energies.mean(),
            ))

            edges = model.edge_idx_i, model.edge_idx_j
            self.assertTrue(torch.equal(
                model.sufficient_statistics(complete), functional.sufficient_statistics(complete, *edges)
            ))
            self.assertTrue(torch.equal(model.moments(complete), functional.moments(complete, *edges)))

    def test_fits_are_functions_whose_estimates_the_setters_take(self):
        # The model has no fit methods. A fit is a function of the model and the data that
        # returns its estimate in float64 and changes nothing; the setters write it in
        model = GRBM(self.nodes, self.edges)
        for name in ("fit_pseudolikelihood", "fit_bethe", "estimate_beta"):
            self.assertFalse(hasattr(model, name), name)

        # Exact samples of a mild model on the graph, by enumeration of its configurations
        truth = GRBM(
            self.nodes, self.edges,
            linear=dict(zip(self.nodes, [0.3, -0.2, 0.1, 0.4])),
            quadratic={("a", "b"): 0.5, ("a", "c"): -0.4, ("a", "d"): 0.2, ("b", "c"): -0.3},
        )
        every = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=4)))
        with torch.no_grad():
            probabilities = torch.softmax(-truth(every), 0)
        generator = torch.Generator().manual_seed(0)
        spins = every[torch.multinomial(probabilities, 20000, replacement=True, generator=generator)]

        fitted = {}
        for label, fit_function in (("pseudolikelihood", fit_pseudolikelihood), ("Bethe", fit_bethe)):
            with self.subTest(label):
                model = fitted[label] = GRBM(self.nodes, self.edges)
                initial = model.linear.detach().clone(), model.quadratic.detach().clone()
                fit = fit_function(model, spins)
                self.assertEqual((torch.float64, torch.float64), (fit.linear.dtype, fit.quadratic.dtype))
                torch.testing.assert_close(model.linear.detach(), initial[0])
                torch.testing.assert_close(model.quadratic.detach(), initial[1])
                model.set_linear(fit.linear)
                model.set_quadratic(fit.quadratic)
                # In the dtype of the parameters, and within the noise of 20000 rows of the truth
                self.assertEqual(torch.float32, model.linear.dtype)
                torch.testing.assert_close(model.linear.detach(), fit.linear.float())
                torch.testing.assert_close(model.quadratic.detach(), fit.quadratic.float())
                torch.testing.assert_close(model.linear.detach(), truth.linear.detach(), rtol=0, atol=0.08)
                torch.testing.assert_close(model.quadratic.detach(), truth.quadratic.detach(), rtol=0, atol=0.08)

        with self.subTest("The fit of the inverse temperature reads the biases of the model"):
            # The data are at inverse temperature 1 under their own pseudolikelihood fit
            estimate = fit_inverse_temperature(fitted["pseudolikelihood"], spins)
            self.assertAlmostEqual(1.0, float(estimate.beta), places=5)
            self.assertTrue(bool(estimate.converged))
            self.assertGreater(float(estimate.standard_error), 0.0)
            # and dwave-system's estimator agrees on the model of the other tests
            few = torch.tensor(
                [[1.0, -1.0, 1.0, 1.0], [-1.0, -1.0, 1.0, 1.0], [1.0, -1.0, -1.0, 1.0], [1.0, 1.0, 1.0, -1.0]]
            )
            reference = 1.0 / mple(model_to_bqm(self.bm), (few.long().numpy(), "dbac"))[0]
            self.assertAlmostEqual(reference, float(fit_inverse_temperature(self.bm, few).beta), places=9)

    # ------------------------------------------------------------------ learning --------------

    def test_quasi_objective(self):
        ones = torch.ones((1, 4))
        mones = -ones
        with self.subTest("Test gradients"):
            objective = self.bm.quasi_objective(data=ones, samples=mones)
            self.assertEqual((), tuple(objective.shape))
            objective.backward()
            # d/dh = <s>_data - <s>_model = 2; d/dJ = <s_i s_j>_data - <s_i s_j>_model = 0
            torch.testing.assert_close(self.bm.linear.grad, torch.full((4,), 2.0))
            torch.testing.assert_close(self.bm.quadratic.grad, torch.zeros(4))

        with self.subTest("Test objective value matches"):
            s1 = torch.vstack([ones, ones, ones, self.pmones])
            s2 = torch.vstack([ones, ones, ones, self.mpones])
            s3 = torch.vstack([s2, s2])
            self.assertEqual(-1, self.bm.quasi_objective(data=s1, samples=s2).item())
            self.assertEqual(-1, self.bm.quasi_objective(data=s1, samples=s3).item())
            self.assertEqual(-1, self.bm.quasi_objective(data=s1.reshape(2, 2, 4), samples=s3).item())

    def test_quasi_objective_gradient_is_difference_of_moments(self):
        model = random_model(25, 0.4, seed=5)
        data = randspins(13, 25, seed=1)
        samples = randspins(7, 25, seed=2)
        model.quasi_objective(data=data, samples=samples).backward()

        gradient = torch.cat([model.linear.grad, model.quadratic.grad])
        torch.testing.assert_close(gradient, model.moments(data) - model.moments(samples))

    def test_quasi_objective_names_its_arguments(self):
        # Data and samples are two tensors of one shape: by position, a call that swaps them
        # would train the model away from the data without an error
        data, samples = randspins(5, 4, seed=1), randspins(6, 4, seed=2)
        with self.assertRaisesRegex(TypeError, "positional"):
            self.bm.quasi_objective(data, samples)
        with self.assertRaisesRegex(TypeError, "s_data"):
            self.bm.quasi_objective(s_data=data, s_model=samples)
        value = self.bm.quasi_objective(samples=samples, data=data)
        torch.testing.assert_close(value, self.bm(data).mean() - self.bm(samples).mean())

    def test_quasi_objective_gradient_wrt_observations(self):
        # DVAE-style usage: three-dimensional observations that require gradients
        model = random_model(10, 0.5, seed=6)
        samples = randspins(6, 10, seed=3)
        data = randspins(3, 5, 10, seed=4).requires_grad_()
        model.quasi_objective(data=data, samples=samples).backward()
        # d/ds of the mean energy is the effective field divided by the number of observations
        torch.testing.assert_close(data.grad, model.effective_field(data.detach()) / 15)

    def test_quasi_objective_takes_complete_spins_or_observations(self):
        # An argument holds complete configurations (one column per node) or observations of the
        # visible units (one column per visible node), told apart by their trailing dimension
        bm = GRBM(self.nodes, self.edges, hidden_nodes=["d"])
        with self.assertRaisesRegex(ValueError, "^data must hold complete .* trailing dimension 4"):
            bm.quasi_objective(data=torch.ones(1, 2), samples=torch.ones(1, 4))
        with self.assertRaisesRegex(ValueError, "^samples must hold complete .* trailing dimension 4"):
            bm.quasi_objective(data=torch.ones(1, 4), samples=torch.ones(1, 5))
        observations, complete = randspins(5, 3, seed=1), randspins(6, 4, seed=2)
        for data, samples in itertools.product((observations, complete), repeat=2):
            self.assertEqual((), tuple(bm.quasi_objective(data=data, samples=samples).shape))
        with self.subTest("Observations need hidden units that are not adjacent"):
            connected = GRBM(self.nodes, self.edges, hidden_nodes=["b", "c"])
            with self.assertRaisesRegex(ValueError, "edges between hidden units"):
                connected.quasi_objective(data=torch.ones(1, 2), samples=torch.ones(1, 4))
            self.assertEqual((), tuple(connected.quasi_objective(data=complete, samples=complete).shape))

    def test_quasi_objective_checks_its_arguments(self):
        bm = GRBM(self.nodes, self.edges, hidden_nodes=["d"])  # visible units b, a, c
        complete, observations = randspins(6, 4, seed=2), randspins(5, 3, seed=1)
        expectations = bm.conditional_expectation(bm.pad_visible(observations))

        with self.subTest("Bits, as complete configurations and as observations"):
            for bits in ((complete + 1) / 2, (observations + 1) / 2):
                with self.assertRaisesRegex(ValueError, "^data must hold spins or soft spins.*these are bits"):
                    bm.quasi_objective(data=bits, samples=complete)
                with self.assertRaisesRegex(ValueError, "^samples must hold only -1 and .1, but holds 0s and 1s"):
                    bm.quasi_objective(data=complete, samples=bits)

        with self.subTest("The data may hold expectations of spins, samples of the model may not"):
            self.assertEqual((), tuple(bm.quasi_objective(data=expectations, samples=complete).shape))
            with self.assertRaisesRegex(ValueError, "^samples must hold only -1 and .1; 5 of 20"):
                bm.quasi_objective(data=complete, samples=expectations)

        with self.subTest("Values that are no expectation of a spin"):
            with self.assertRaisesRegex(ValueError, r"^data must hold values in \[-1, 1\]"):
                bm.quasi_objective(data=2 * complete, samples=complete)
            # Observations padded with nan, where their conditional expectations were meant
            with self.assertRaisesRegex(ValueError, "^data must hold finite values.*5 of 20"):
                bm.quasi_objective(data=bm.pad_visible(observations), samples=complete)

        with self.subTest("Another dtype or type"):
            with self.assertRaisesRegex(ValueError, "^data must have a floating dtype"):
                bm.quasi_objective(data=complete.long(), samples=complete)
            with self.assertRaisesRegex(ValueError, "^samples must have a floating dtype"):
                bm.quasi_objective(data=complete, samples=complete > 0)
            with self.assertRaisesRegex(TypeError, "^data must be a torch.Tensor"):
                bm.quasi_objective(data=complete.tolist(), samples=complete)

        with self.subTest("A mean needs a configuration"):
            # The objective of an empty batch used to be NaN, and so its gradient
            with self.assertRaisesRegex(ValueError, "^data must hold at least one configuration"):
                bm.quasi_objective(data=complete[:0], samples=complete)
            with self.assertRaisesRegex(ValueError, "^samples must hold at least one configuration"):
                bm.quasi_objective(data=complete, samples=observations[:0])

        with self.subTest("A fully visible model takes complete configurations only"):
            with self.assertRaisesRegex(ValueError, "^data must have one column for each of the 4 variables"):
                self.bm.quasi_objective(data=torch.ones(2, 3), samples=torch.ones(2, 4))

    def test_training_on_bits_raises_at_the_first_step(self):
        # The training loop of the guide, fed bits where the model expects spins, used to run
        # to its end and to pass the guide's check of the moments
        teacher = random_model(8, 0.4, seed=1)
        data = BlockSampler(teacher, num_chains=64, seed=0).sample(sweeps=10)
        bits = (data + 1) / 2  # the mistake
        model = GRBM(teacher.nodes, teacher.edges)
        sampler = BlockSampler(model, num_chains=16, seed=1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        generator = torch.Generator().manual_seed(0)
        steps = 0
        with self.assertRaisesRegex(ValueError, "^data must hold spins or soft spins.*these are bits"):
            for _ in range(5):
                batch = bits[torch.randint(len(bits), (16,), generator=generator)]
                optimizer.zero_grad()
                model.quasi_objective(data=batch, samples=sampler.sample()).backward()
                optimizer.step()
                steps += 1
        self.assertEqual(0, steps)
        with self.subTest("The check of the guide raises as well"):
            with self.assertRaisesRegex(ValueError, "^spins must hold spins or soft spins.*these are bits"):
                model.moments(bits)

    def test_quasi_objective_value_depends_on_the_form_of_its_arguments(self):
        # Ground truth by enumeration, for a model with 4 visible and 3 hidden units: the
        # energies of every observation completed with every configuration of the hidden units
        model = random_model(7, 0.6, n_hidden=3, seed=8)
        visible = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=4)))
        hidden = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)))
        complete = torch.zeros(16, 8, 7)
        complete[:, :, model.visible_idx] = visible[:, None, :]
        complete[:, :, model.hidden_idx] = hidden[None, :, :]
        samples = randspins(6, 7, seed=10)
        with torch.no_grad():
            energies = model(complete)  # (16, 8)
            free_energies = -torch.logsumexp(-energies, 1)
            conditional = torch.softmax(-energies, 1)  # of the hidden spins given the observation
            entropies = -(conditional * conditional.log()).sum(1)
            reference = model(samples).mean()

            with self.subTest("Observations contribute their free energies"):
                torch.testing.assert_close(
                    model.quasi_objective(data=visible, samples=samples), free_energies.mean() - reference
                )
            with self.subTest("Complete configurations contribute their energies"):
                torch.testing.assert_close(
                    model.quasi_objective(data=complete, samples=samples), energies.mean() - reference
                )
            with self.subTest("A free energy is lower than the energy of every completion"):
                self.assertTrue(bool((free_energies[:, None] < energies).all()))
            with self.subTest("On average over hidden spins of the model, lower by their entropy"):
                torch.testing.assert_close(
                    (conditional * energies).sum(1) - free_energies, entropies
                )
                self.assertTrue(bool((entropies > 0).all()))

        with self.subTest("Complete configurations on both sides: the value is biases times gradient"):
            data = randspins(9, 7, seed=1)
            value = model.quasi_objective(data=data, samples=samples)
            value.backward()
            with torch.no_grad():
                scale = model.linear @ model.linear.grad + model.quadratic @ model.quadratic.grad
            torch.testing.assert_close(value.detach(), scale)
            # which the free energy of observations, not linear in the biases, does not obey
            model.zero_grad()
            value = model.quasi_objective(data=data[:, model.visible_idx], samples=samples)
            value.backward()
            with torch.no_grad():
                scale = model.linear @ model.linear.grad + model.quadratic @ model.quadratic.grad
            self.assertGreater(abs(value.item() - scale.item()), 0.1)

    # ------------------------------------------------------------------ hidden units ----------

    def test_pad_visible(self):
        bm = GRBM([0, 1, 2], [(0, 1), (0, 2), (1, 2)], [1])
        self.assertEqual(2, bm.n_visible)
        self.assertEqual(1, bm.n_hidden)
        self.assertTupleEqual(bm.visible_nodes, (0, 2))
        observations = randspins(99, 2, seed=5)
        padded = bm.pad_visible(observations)
        self.assertEqual((99, 3), tuple(padded.shape))
        self.assertTrue(padded[:, 1].isnan().all())
        self.assertTrue(torch.equal(padded[:, [0, 2]], observations))
        self.assertEqual((4, 5, 3), tuple(bm.pad_visible(randspins(4, 5, 2)).shape))
        with self.assertRaisesRegex(ValueError, r"^spins must have .* 2 \(number of visible units\)"):
            bm.pad_visible(torch.ones((99, 3)))

        with self.subTest("The dtype of the observations is kept"):
            self.assertEqual(torch.float64, bm.pad_visible(observations.double()).dtype)

        with self.subTest("Observations are spins of a floating dtype"):
            # Integers used to fail inside the assignment, with a message about index_put
            for dtype in (torch.int64, torch.bool):
                with self.assertRaisesRegex(ValueError, "^spins must have a floating dtype"):
                    bm.pad_visible(observations.to(dtype))
            with self.assertRaisesRegex(ValueError, "these are bits"):
                bm.pad_visible((observations + 1) / 2)
            with self.assertRaisesRegex(ValueError, "^spins must hold only -1 and .1"):
                bm.pad_visible(torch.zeros(99, 2))
            with self.assertRaisesRegex(TypeError, "^spins must be a torch.Tensor"):
                bm.pad_visible(observations.tolist())

    def test_conditional_expectation(self):
        bm = GRBM([0, 1, 2], [(0, 1), (0, 2), (1, 2)], [2])
        # effective field = quadratic(0,2) * [-1] + quadratic(1,2) * [1] + linear(2)
        #                 = 0.13 * [-1] - 0.17 * [1] + 0.4 = 0.1
        set_weights(bm, [-0.1, -0.2, 0.4], [-0.7, 0.13, -0.17])
        expected = bm.conditional_expectation(bm.pad_visible(torch.tensor([[-1.0, 1.0]])))
        torch.testing.assert_close(
            expected, torch.tensor([[-1.0, 1.0, torch.tanh(torch.tensor(-0.1)).item()]])
        )

    def test_conditional_expectation_unordered(self):
        bm = GRBM([0, 3, 2, 1], [(1, 3), (0, 1), (0, 3), (0, 2), (1, 2)], [3, 2])
        # effective field [3] = 0.15 * [-1] - 0.15 * [1] - 0.2 = -0.5
        # effective field [2] = 0.13 * [-1] - 0.17 * [1] + 0.4 = 0.1
        set_weights(bm, [-0.1, -0.2, 0.4, 0.2], [-0.15, -0.7, 0.15, 0.13, -0.17])
        padded = bm.pad_visible(torch.tensor([[-1.0, 1.0]]))
        h_eff = bm.effective_field(padded, idx=bm.hidden_idx)
        torch.testing.assert_close(h_eff, torch.tensor([[-0.5, 0.1]]))
        expected = bm.conditional_expectation(padded)
        torch.testing.assert_close(expected[:, bm.visible_idx], torch.tensor([[-1.0, 1.0]]))
        torch.testing.assert_close(expected[:, bm.hidden_idx], -torch.tanh(h_eff))

    def test_conditional_expectation_mixed_edge_orientation(self):
        # The hidden node is the second endpoint of the first edge and the first endpoint of the
        # second edge; neighbours must be paired with the weights of their own edges.
        bm = GRBM(["a", "b", "h"], [("b", "h"), ("h", "a")], hidden_nodes=["h"],
                  quadratic={("b", "h"): 1.0, ("h", "a"): 0.1})
        padded = bm.pad_visible(torch.tensor([[1.0, -1.0]]))  # s_a = 1, s_b = -1
        self.assertAlmostEqual(
            bm.effective_field(padded, idx=bm.hidden_idx).item(), 0.1 - 1.0, places=6
        )

    def test_effective_field_ignores_hidden_couplings(self):
        bm = GRBM(
            ["v1", "v2", "h1", "h2"],
            [("v1", "h1"), ("v2", "h1"), ("v2", "h2"), ("h1", "h2")],
            hidden_nodes=["h1", "h2"],
            linear={"v1": 0.0, "v2": 0.0, "h1": 0.1, "h2": -0.4},
            quadratic={("v1", "h1"): 0.3, ("v2", "h1"): -0.2, ("v2", "h2"): 0.5, ("h1", "h2"): 0.7},
        )
        padded = bm.pad_visible(torch.tensor([[1.0, -1.0]]))
        h_eff = bm.effective_field(padded, idx=bm.hidden_idx)
        torch.testing.assert_close(h_eff, torch.tensor([[0.1 + 0.3 + 0.2, -0.4 - 0.5]]))
        self.assertTrue(bm.connected_hidden)
        with self.assertRaisesRegex(ValueError, "no two unknown spins are adjacent"):
            bm.conditional_expectation(padded)

    def test_conditional_expectation_with_adjacent_hidden_units(self):
        # The condition is on the unknown spins of each row, not on the model: on a model whose
        # hidden units h1 and h2 are adjacent, a row is refused only if it leaves both unknown
        bm = GRBM(
            ["v1", "v2", "h1", "h2"],
            [("v1", "h1"), ("v2", "h1"), ("v2", "h2"), ("h1", "h2")],
            hidden_nodes=["h1", "h2"],
            linear={"v1": 0.0, "v2": 0.0, "h1": 0.1, "h2": -0.4},
            quadratic={("v1", "h1"): 0.3, ("v2", "h1"): -0.2, ("v2", "h2"): 0.5, ("h1", "h2"): 0.7},
        )
        self.assertTrue(bm.connected_hidden)
        nan = float("nan")

        def enumerated(row: list[float]) -> torch.Tensor:
            """The row with the exact expectation of every unknown spin, from the energies of
            all values of the unknown spins."""
            spins = torch.tensor(row)
            unknown = spins.isnan().nonzero().flatten()
            values = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=len(unknown))))
            completions = spins.repeat(len(values), 1)
            completions[:, unknown] = values
            with torch.no_grad():
                return torch.softmax(-bm(completions), 0) @ completions

        rows = [
            [1.0, -1.0, nan, 1.0],  # h1 unknown beside the observed h2: field 0.1 + 0.3 + 0.2 + 0.7
            [1.0, -1.0, -1.0, nan],  # h2 unknown beside the observed h1
            [nan, -1.0, 1.0, nan],  # v1 and h2, which are not adjacent
            [1.0, -1.0, 1.0, 1.0],  # nothing unknown
        ]
        expected = torch.stack([enumerated(row) for row in rows])
        self.assertAlmostEqual(-math.tanh(1.3), expected[0, 2].item(), places=6)
        torch.testing.assert_close(bm.conditional_expectation(torch.tensor(rows)), expected)
        for row, exact in zip(rows, expected):
            torch.testing.assert_close(bm.conditional_expectation(torch.tensor([row])), exact[None])

        with self.assertRaisesRegex(ValueError, "no two unknown spins are adjacent"):
            bm.conditional_expectation(torch.tensor(rows + [[1.0, 1.0, nan, nan]]))  # h1 and h2
        with self.assertRaisesRegex(ValueError, "no two unknown spins are adjacent"):
            bm.conditional_expectation(torch.tensor([[nan, 1.0, nan, 1.0]]))  # v1 and h1

    def test_conditional_expectation_without_edges_between_hidden_units(self):
        # No edge joins two hidden units: rows whose unknown spins are all hidden cannot hold two
        # adjacent ones, and no edge is read to say so. A row that also leaves a visible spin
        # unknown is still tested edge by edge
        bm = GRBM(
            ["v1", "v2", "h1", "h2"],
            [("v1", "h1"), ("v2", "h1"), ("v2", "h2"), ("v1", "v2")],
            hidden_nodes=["h1", "h2"],
            linear={"v1": 0.3, "v2": -0.2, "h1": 0.1, "h2": -0.4},
            quadratic={("v1", "h1"): 0.3, ("v2", "h1"): -0.2, ("v2", "h2"): 0.5, ("v1", "v2"): 0.7},
        )
        self.assertFalse(bm.connected_hidden)
        nan = float("nan")
        # The fields of h1 and h2 given (v1, v2) = (1, -1) are 0.1 + 0.3 + 0.2 and -0.4 - 0.5
        padded = bm.pad_visible(torch.tensor([[1.0, -1.0], [-1.0, -1.0]]))
        expected = bm.conditional_expectation(padded)
        torch.testing.assert_close(
            expected[0], torch.tensor([1.0, -1.0, -math.tanh(0.6), math.tanh(0.9)])
        )

        with self.subTest("Padded observations are settled without reading an edge"):
            reads = mock.PropertyMock(side_effect=AssertionError("an edge was read"))
            with mock.patch.object(GRBM, "edge_idx_i", reads, create=True):
                self.assertFalse(bm._unknown_are_adjacent(padded.isnan()))
                self.assertFalse(bm._unknown_are_adjacent(torch.zeros(3, 4, dtype=torch.bool)))
                with self.assertRaisesRegex(AssertionError, "an edge was read"):
                    bm._unknown_are_adjacent(torch.tensor([[True, False, False, True]]))
            self.assertIsInstance(bm.edge_idx_i, torch.Tensor)

        with self.subTest("A visible spin unknown beside a hidden one"):
            # v1 and h2 are not adjacent: the expectations are those of the enumeration
            row = torch.tensor([[nan, -1.0, 1.0, nan]])
            values = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=2)))
            completions = row.repeat(4, 1)
            completions[:, [0, 3]] = values
            with torch.no_grad():
                exact = torch.softmax(-bm(completions), 0) @ completions
            torch.testing.assert_close(bm.conditional_expectation(row), exact[None])
            # v1 and h1 are adjacent, and so are v1 and v2
            for unknown in ([nan, 1.0, nan, 1.0], [nan, nan, 1.0, 1.0]):
                with self.assertRaisesRegex(ValueError, "no two unknown spins are adjacent"):
                    bm.conditional_expectation(torch.tensor([unknown]))
            # in one row of a batch whose other rows are padded observations
            with self.assertRaisesRegex(ValueError, "no two unknown spins are adjacent"):
                bm.conditional_expectation(torch.cat([padded, torch.tensor([[nan, 1.0, nan, 1.0]])]))

    def test_conditional_expectation_arbitrary_pattern(self):
        # Any pattern of unknown spins is accepted as long as no two unknown spins are adjacent;
        # patterns may differ between rows. Nodes d and b, as well as d and c, are not adjacent.
        set_weights(self.bm, [0.3, -0.2, 0.5, 0.1], [0.8, -0.6, 0.4, -0.9])
        nan = float("nan")
        spins = torch.tensor([[nan, nan, 1.0, -1.0],
                              [nan, 1.0, -1.0, nan],
                              [1.0, -1.0, 1.0, 1.0]], requires_grad=True)
        out = self.bm.conditional_expectation(spins)

        with self.subTest("Observed spins are unchanged"):
            self.assertFalse(out.isnan().any())
            observed = ~spins.isnan()
            torch.testing.assert_close(out[observed], spins.detach()[observed])

        with self.subTest("Expectations match the enumeration of the unknown spins"):
            for row in range(2):
                unknown = spins[row].isnan().nonzero().flatten()
                completions = spins[row].detach().clone().repeat(4, 1)
                completions[:, unknown] = torch.tensor(
                    [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]]
                )
                weights = torch.softmax(-self.bm(completions), 0)
                torch.testing.assert_close(out[row, unknown], weights @ completions[:, unknown])

        with self.subTest("Gradients flow to the observed spins but not to the parameters"):
            grad_spins, = torch.autograd.grad(out.sum(), spins, retain_graph=True)
            torch.testing.assert_close(grad_spins, (~spins.isnan()).float())
            grads = torch.autograd.grad(out.sum(), list(self.bm.parameters()), allow_unused=True)
            self.assertTrue(all(g is None for g in grads))

        with self.subTest("Adjacent unknown spins are rejected"):
            with self.assertRaisesRegex(ValueError, "no two unknown spins are adjacent"):
                self.bm.conditional_expectation(torch.tensor([[1.0, nan, nan, 1.0]]))  # b, a
            with self.assertRaisesRegex(ValueError, "no two unknown spins are adjacent"):
                self.bm.conditional_expectation(
                    torch.tensor([[1.0, 1.0, 1.0, 1.0], [nan, 1.0, nan, 1.0]])  # d, a in row 2
                )

    def test_quasi_objective_gradient_hidden_units(self):
        bm = GRBM([1, 2, 3],
                  [(1, 2), (1, 3), (2, 3)],
                  [1],
                  {1: 0.2, 2: 0.2, 3: 0.3},
                  {(1, 2): 0.2, (1, 3): 0.3, (2, 3): 0.6})
        # Note : In the diagram below linear biases are shown using  <>
        #        quadratic biases using ()
        #                 (0.2)
        # Model:  v1 <0.2> ----- v2  <0.2>
        #           \           /
        #     (0.3)  \         / (0.6)
        #             \       /
        #                v3 <0.3>
        observations = torch.tensor([[1.0, -1.0]])
        samples = torch.tensor([[1.0, -1.0, 1.0]])
        data = bm.conditional_expectation(bm.pad_visible(observations))
        bm.quasi_objective(data=data, samples=samples).backward()
        # Exact conditional expectation of the sufficient statistics t = (v1 v2 v3 v1v2 v1v3 v2v3)
        q_plus = torch.exp(-torch.tensor(0.2 + 0.2 - 0.3 - 0.6 + 0.2 - 0.3))
        q_minus = torch.exp(-torch.tensor(-0.2 - 0.2 + 0.3 - 0.6 + 0.2 - 0.3))
        p_plus = q_plus / (q_plus + q_minus)
        p_minus = q_minus / (q_plus + q_minus)
        t_plus = torch.tensor([1, 1, -1, 1, -1, -1]).float()
        t_minus = torch.tensor([-1, 1, -1, -1, 1, -1]).float()
        t_model = torch.tensor([1, -1, 1, -1, 1, -1]).float()
        grad = t_plus * p_plus + t_minus * p_minus - t_model
        grad_auto = torch.cat([bm.linear.grad, bm.quadratic.grad])
        torch.testing.assert_close(grad, grad_auto)

    def test_quasi_objective_exact_disc_matches_enumeration(self):
        # Random RBM-like model: exact marginalization over hidden units by enumeration
        model = random_model(7, 0.6, n_hidden=3, seed=8)
        observations = randspins(5, 4, seed=9)
        samples = randspins(6, 7, seed=10)
        data = model.conditional_expectation(model.pad_visible(observations))
        model.quasi_objective(data=data, samples=samples).backward()

        hidden_spins = 1.0 - 2.0 * torch.tensor(
            [[(k >> i) & 1 for i in range(3)] for k in range(8)], dtype=torch.float32
        )
        expected_linear = torch.zeros(7)
        expected_second = torch.zeros(7, 7)
        with torch.no_grad():
            for row in observations:
                full = model.pad_visible(row.unsqueeze(0)).repeat(8, 1)
                full[:, model.hidden_idx] = hidden_spins
                weights = torch.softmax(-model(full), 0)
                expected_linear += weights @ full / len(observations)
                expected_second += (full.T * weights) @ full / len(observations)
            of_samples = model.moments(samples)
        torch.testing.assert_close(model.linear.grad, expected_linear - of_samples[:7])
        torch.testing.assert_close(
            model.quadratic.grad,
            expected_second[model.edge_idx_i, model.edge_idx_j] - of_samples[7:],
        )

    def test_free_energy(self):
        # hidden units 4, 5, 6 of a random model whose visible units are coupled to each other;
        # the free energy of an observation is -log of the sum, over the configurations of the
        # hidden units, of exp(-beta E)
        model = random_model(7, 0.6, n_hidden=3, seed=8)
        self.assertTrue(model.connected_visible and not model.connected_hidden)
        observations = randspins(5, 4, seed=9)
        hidden_spins = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)))

        def enumerated(beta: float) -> torch.Tensor:
            full = torch.zeros(5, 8, 7)
            full[:, :, model.visible_idx] = observations[:, None, :]
            full[:, :, model.hidden_idx] = hidden_spins[None, :, :]
            return -torch.logsumexp(-beta * model(full), 1)

        with torch.no_grad():
            torch.testing.assert_close(model.free_energy(observations), enumerated(1.0))
            torch.testing.assert_close(model.free_energy(observations, 0.3), enumerated(0.3))

            with self.subTest("Leading dimensions, and one inverse temperature per row"):
                stacked = observations.reshape(5, 1, 4).expand(5, 2, 4)
                beta = torch.tensor([1.0, 0.3])
                expected = torch.stack([enumerated(1.0), enumerated(0.3)], 1)
                torch.testing.assert_close(model.free_energy(stacked, beta), expected)

            with self.subTest("The free energies of all observations sum to the partition function"):
                every = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=4)))
                complete = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=7)))
                torch.testing.assert_close(
                    torch.logsumexp(-model.free_energy(every), 0), torch.logsumexp(-model(complete), 0)
                )

            with self.subTest("The free energy of a fully visible model is its energy"):
                visible = random_model(5, 0.7, seed=3)
                spins = randspins(6, 5, seed=4)
                torch.testing.assert_close(visible.free_energy(spins), visible(spins))
                torch.testing.assert_close(visible.free_energy(spins, 0.5), 0.5 * visible(spins))

        with self.subTest("Its gradient is the expectation of the statistics over the hidden units"):
            model.free_energy(observations).sum().backward()
            completed = model.conditional_expectation(model.pad_visible(observations))
            gradient = torch.cat([model.linear.grad, model.quadratic.grad])
            torch.testing.assert_close(gradient, 5 * model.moments(completed))

        with self.subTest("At inverse temperature zero every hidden configuration counts alike"):
            # -log of the number of configurations of the three hidden units, whatever the
            # observation
            with torch.no_grad():
                torch.testing.assert_close(
                    model.free_energy(observations, 0.0), torch.full((5,), -3 * math.log(2.0))
                )

        with self.subTest("Validation"):
            with self.assertRaisesRegex(
                ValueError, r"^spins must have .* trailing dimension 4 \(number of visible"
            ):
                model.free_energy(torch.ones(2, 7))
            connected = random_model(7, 1.0, n_hidden=3, seed=8, connect_hidden=True)
            with self.assertRaisesRegex(ValueError, "edges between hidden units"):
                connected.free_energy(torch.ones(2, 4))
            with self.assertRaisesRegex(ValueError, "these are bits"):
                model.free_energy((observations + 1) / 2)
            with self.assertRaisesRegex(ValueError, "^spins must hold only -1 and .1"):
                model.free_energy(0.5 * observations)
            with self.assertRaisesRegex(ValueError, "^spins must have a floating dtype"):
                model.free_energy(observations.long())

        with self.subTest("The inverse temperature is finite and not negative"):
            # A negative one and NaN used to give numbers and NaN without an error
            for bad in (-1.0, math.nan, math.inf, torch.tensor([1.0, 0.3, -0.5, 1.0, 1.0])):
                with self.assertRaisesRegex(ValueError, "beta must hold finite inverse temperatures"):
                    model.free_energy(observations, bad)
            with self.assertRaisesRegex(
                ValueError,
                r"beta, of shape \(3,\), must broadcast against the leading dimensions \(5,\) of spins",
            ):
                model.free_energy(observations, torch.ones(3))

    def test_quasi_objective_of_observations_matches_enumeration(self):
        # Observations enter the objective with their free energies: the gradient is the exact
        # expectation of the sufficient statistics over the hidden units, that of the data
        # completed with conditional expectations
        model = random_model(7, 0.6, n_hidden=3, seed=8)
        observations = randspins(5, 4, seed=9)
        samples = randspins(6, 7, seed=10)
        objective = model.quasi_objective(data=observations, samples=samples)
        torch.testing.assert_close(
            objective, model.free_energy(observations).mean() - model(samples).mean()
        )
        objective.backward()
        gradients = model.linear.grad.clone(), model.quadratic.grad.clone()
        model.zero_grad()
        completed = model.conditional_expectation(model.pad_visible(observations))
        model.quasi_objective(data=completed, samples=samples).backward()
        torch.testing.assert_close(gradients[0], model.linear.grad)
        torch.testing.assert_close(gradients[1], model.quadratic.grad)

        with self.subTest("Observations drawn from the model: the hidden units are summed out"):
            model.zero_grad()
            visible_samples = samples[:, model.visible_idx]
            model.quasi_objective(data=observations, samples=visible_samples).backward()
            completed_samples = model.conditional_expectation(model.pad_visible(visible_samples))
            gradient = torch.cat([model.linear.grad, model.quadratic.grad])
            torch.testing.assert_close(
                gradient, model.moments(completed) - model.moments(completed_samples)
            )

        with self.subTest("Gradients flow to the observations"):
            observations = observations.clone().requires_grad_()
            model.quasi_objective(data=observations, samples=samples).backward()
            # The derivative with respect to an observed spin is its field, h + J m, under the
            # observed spins and the expected hidden spins m
            with torch.no_grad():
                completed = model.conditional_expectation(model.pad_visible(observations))
                fields = model.linear + completed @ model.quadratic_matrix()
            torch.testing.assert_close(observations.grad, fields[:, model.visible_idx] / 5)

    def test_quasi_objective_gradient_connected_hidden_units(self):
        bm = GRBM([1, 2, 3],
                  [(1, 2), (1, 3), (2, 3)],
                  [1, 2],
                  {1: 0.2, 2: 0.2, 3: 0.3},
                  {(1, 2): 0.2, (1, 3): 0.3, (2, 3): 0.6})
        observations = torch.tensor([[1.0]])
        samples = torch.tensor([[1.0, -1.0, 1.0]])
        # Hidden samples conditioned on v3=1 for (v1, v2)
        sampler = FixedHiddenSampler(bm, [[-1, -1], [-1, 1], [1, -1]])
        bm.quasi_objective(data=sampler.complete(observations), samples=samples).backward()

        t_cond_samples = torch.tensor(
            [
                [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0],
                [-1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            ]
        )
        t_model = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
        grad = t_cond_samples.mean(0) - t_model
        grad_auto = torch.cat([bm.linear.grad, bm.quadratic.grad])
        torch.testing.assert_close(grad, grad_auto)

    def test_complete_draws_exact_conditional_samples(self):
        # Sampling disconnected hidden units with one block-Gibbs sweep draws them from their exact
        # conditional distributions: every hidden spin is +1 with probability (1 + E[s | data]) / 2
        model = random_model(7, 0.6, n_hidden=3, seed=11)
        observations = randspins(4, 4, seed=12)
        sampler = BlockSampler(model)
        with RecordedBernoulli() as bernoulli:
            completed = sampler.complete(observations, num_samples=2, sweeps=1)
        self.assertEqual((4, 2, 7), tuple(completed.shape))

        expectation = model.conditional_expectation(model.pad_visible(observations))
        expected = ((1 + expectation) / 2).repeat_interleave(2, 0)  # one row per (observation, sample)
        for block, probabilities in zip(sampler.partition, bernoulli.probabilities, strict=True):
            hidden = torch.isin(block, model.hidden_idx)
            if hidden.any():
                torch.testing.assert_close(probabilities[:, hidden], expected[:, block[hidden]])

        with self.subTest("Visible spins are the observations and hidden spins are the draws"):
            torch.testing.assert_close(
                completed[..., model.visible_idx], observations.unsqueeze(1).expand(-1, 2, -1)
            )
            self.assertTrue(torch.all(completed[..., model.hidden_idx].abs() == 1))

    def test_quasi_objective_sampling_gradient_wrt_observations(self):
        bm = GRBM([1, 2, 3], [(1, 3), (2, 3)], [3], {1: 0.2, 2: 0.2, 3: 0.3},
                  {(1, 3): 0.3, (2, 3): 0.6})
        observations = torch.tensor([[1.0, -1.0], [-1.0, -1.0]], requires_grad=True)
        samples = torch.tensor([[1.0, -1.0, 1.0]])
        sampler = FixedHiddenSampler(bm, [[1.0], [-1.0], [-1.0]])
        bm.quasi_objective(data=sampler.complete(observations), samples=samples).backward()
        # The mean hidden spin is -1/3; d/ds1 = (h1 + J13 <s3>) / 2, d/ds2 = (h2 + J23 <s3>) / 2
        expected = torch.tensor([[0.2 - 0.3 / 3, 0.2 - 0.6 / 3]] * 2) / 2
        torch.testing.assert_close(observations.grad, expected)

    # ------------------------------------------------------------------ input checks ----------

    def test_every_method_checks_its_spins(self):
        # Bits, integers, a list, another number of columns and values that are no spins raise
        # in every public method that takes spins, with a message that names the argument
        bm = GRBM(self.nodes, self.edges, hidden_nodes=["d"])  # visible units b, a, c
        complete, observations = randspins(6, 4, seed=1), randspins(6, 3, seed=2)
        on_complete = {
            "energy": ("spins", bm.energy),
            "forward": ("spins", bm),
            "sufficient_statistics": ("spins", bm.sufficient_statistics),
            "moments": ("spins", bm.moments),
            "effective_field": ("spins", bm.effective_field),
            "excitation_energies": ("spins", bm.excitation_energies),
            "conditional_expectation": ("spins", bm.conditional_expectation),
            "quasi_objective, data": (
                "data", lambda spins: bm.quasi_objective(data=spins, samples=complete)
            ),
            "quasi_objective, samples": (
                "samples", lambda spins: bm.quasi_objective(data=complete, samples=spins)
            ),
        }
        on_observations = {
            "free_energy": ("spins", bm.free_energy),
            "pad_visible": ("spins", bm.pad_visible),
            "quasi_objective, data": (
                "data", lambda spins: bm.quasi_objective(data=spins, samples=complete)
            ),
            "quasi_objective, samples": (
                "samples", lambda spins: bm.quasi_objective(data=observations, samples=spins)
            ),
        }
        for calls, spins in ((on_complete, complete), (on_observations, observations)):
            for label, (name, call) in calls.items():
                with self.subTest(label, columns=spins.shape[-1]):
                    call(spins)
                    with self.assertRaisesRegex(ValueError, f"^{name} must hold .*these are bits"):
                        call((spins + 1) / 2)
                    with self.assertRaisesRegex(
                        ValueError, f"^{name} must have a floating dtype, got torch.int64"
                    ):
                        call(spins.long())
                    with self.assertRaisesRegex(TypeError, f"^{name} must be a torch.Tensor, got list"):
                        call(spins.tolist())
                    with self.assertRaisesRegex(ValueError, rf"^{name} must .* got shape \(6, 9\)"):
                        call(torch.ones(6, 9))
                    with self.assertRaisesRegex(ValueError, f"^{name} must hold "):
                        call(3 * spins)
                    with self.assertRaisesRegex(ValueError, f"^{name} must hold "):
                        call(spins * torch.inf)

    def test_biases_that_are_not_finite_raise_at_the_first_use(self):
        # A model whose training diverged says so, where it used to return NaN
        bm = GRBM(self.nodes, self.edges, hidden_nodes=["d"])
        complete, observations = randspins(6, 4, seed=1), randspins(6, 3, seed=2)
        calls = {
            "energy": lambda: bm.energy(complete),
            "forward": lambda: bm(complete),
            "effective_field": lambda: bm.effective_field(complete),
            "excitation_energies": lambda: bm.excitation_energies(complete),
            "conditional_expectation": lambda: bm.conditional_expectation(bm.pad_visible(observations)),
            "free_energy": lambda: bm.free_energy(observations),
            "quasi_objective, complete": lambda: bm.quasi_objective(data=complete, samples=complete),
            "quasi_objective, observations": lambda: bm.quasi_objective(data=observations, samples=complete),
        }
        for name, call in calls.items():
            call()
        for parameter, value in (("linear", torch.nan), ("quadratic", torch.inf)):
            saved = getattr(bm, parameter).detach().clone()
            with torch.no_grad():
                getattr(bm, parameter)[1] = value
            for name, call in calls.items():
                with self.subTest(name, parameter=parameter):
                    with self.assertRaisesRegex(ValueError, f"{parameter} must hold finite biases; 1 of 4"):
                        call()
            with torch.no_grad():
                getattr(bm, parameter).copy_(saved)

    def test_spins_of_another_floating_dtype_are_converted(self):
        # To the dtype of the biases, which is exact for -1 and +1: the results are those of
        # spins in that dtype. The opaque dtype errors of matrix products are gone
        model = random_model(7, 0.6, n_hidden=3, seed=8)  # parameters in float32
        complete, observations = randspins(6, 7, seed=1), randspins(5, 4, seed=2)
        calls = (
            ("energy", model.energy, complete),
            ("forward", model, complete),
            ("effective_field", model.effective_field, complete),
            ("excitation_energies", model.excitation_energies, complete),
            ("free_energy", model.free_energy, observations),
            ("conditional_expectation",
             lambda spins: model.conditional_expectation(model.pad_visible(spins)), observations),
            ("quasi_objective, data",
             lambda spins: model.quasi_objective(data=spins, samples=complete), observations),
            ("quasi_objective, samples",
             lambda spins: model.quasi_objective(data=observations, samples=spins), complete),
        )
        with torch.no_grad():
            for dtype in (torch.float64, torch.float16):
                for name, call, spins in calls:
                    with self.subTest(name, dtype=dtype):
                        result = call(spins.to(dtype))
                        self.assertEqual(torch.float32, result.dtype)
                        torch.testing.assert_close(result, call(spins))
            with self.subTest("A model in double precision takes spins in single precision"):
                double = copy.deepcopy(model).double()
                for name, call, spins in (
                    ("energy", double.energy, complete),
                    ("free_energy", double.free_energy, observations),
                    ("quasi_objective",
                     lambda spins: double.quasi_objective(data=spins, samples=complete), observations),
                ):
                    result = call(spins)
                    self.assertEqual(torch.float64, result.dtype, name)
                    torch.testing.assert_close(result, call(spins.double()), msg=name)

    # ------------------------------------------------------------------ checkpoints -----------

    def test_checkpoint_round_trip(self):
        model = random_model(15, 0.5, n_hidden=4, seed=14)
        other = GRBM(model.nodes, model.edges, model.hidden_nodes)
        result = other.load_state_dict(model.state_dict())
        self.assertEqual(([], []), (result.missing_keys, result.unexpected_keys))
        torch.testing.assert_close(other.quadratic, model.quadratic)
        torch.testing.assert_close(other.linear, model.linear)
        self.assertTrue(torch.equal(other.edge_idx_i, model.edge_idx_i))
        self.assertTrue(torch.equal(other.hidden_idx, model.hidden_idx))

        state = model.state_dict()
        with self.subTest("The state holds tensors only"):
            self.assertListEqual(["linear", "quadratic", "graph_json"], list(state))
            self.assertTrue(all(isinstance(value, torch.Tensor) for value in state.values()))
            self.assertEqual((torch.uint8, 1), (state["graph_json"].dtype, state["graph_json"].ndim))

        with self.subTest("The record is the JSON text of the three lists"):
            record = json.loads(bytes(model.graph_json.tolist()))
            self.assertDictEqual(
                dict(nodes=list(model.nodes), edges=[list(edge) for edge in model.edges],
                     hidden_nodes=list(model.hidden_nodes)),
                record,
            )

        with self.subTest("Through a file that may hold tensors only"):
            file = io.BytesIO()
            torch.save(state, file)
            file.seek(0)
            fresh = GRBM(model.nodes, model.edges, model.hidden_nodes)
            fresh.load_state_dict(torch.load(file, weights_only=True))
            torch.testing.assert_close(fresh.quadratic, model.quadratic)

        with self.subTest("A cast leaves the record alone, and a load casts the biases"):
            double = GRBM(model.nodes, model.edges, model.hidden_nodes).double()
            self.assertEqual(torch.uint8, double.graph_json.dtype)
            double.load_state_dict(state)
            self.assertEqual(torch.float64, double.linear.dtype)
            torch.testing.assert_close(double.linear, model.linear.double())
            other.load_state_dict(double.state_dict())
            torch.testing.assert_close(other.linear, model.linear)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "safetensors is required")
    def test_checkpoint_as_safetensors(self):
        # safetensors stores tensors and nothing else, so the record must be one
        from safetensors.torch import load, save

        model = GRBM("abc", [("a", "b"), ("b", "c")], hidden_nodes="c")
        state = load(save(model.state_dict()))
        self.assertListEqual(["graph_json", "linear", "quadratic"], sorted(state))
        fresh = GRBM("abc", [("a", "b"), ("b", "c")], hidden_nodes="c")
        fresh.load_state_dict(state)
        torch.testing.assert_close(fresh.quadratic, model.quadratic)
        with self.assertRaisesRegex(ValueError, "other hidden nodes"):
            GRBM("abc", [("a", "b"), ("b", "c")]).load_state_dict(state)

    def test_checkpoint_of_another_graph_is_refused(self):
        # Biases are stored by position. The same nodes in another order used to load without
        # an error, and node c then held the bias of node a
        edges = [("a", "b"), ("b", "c")]
        saved = GRBM("abc", edges, linear={"a": 1.0, "b": 2.0, "c": 3.0},
                     quadratic={("a", "b"): 10.0, ("b", "c"): 20.0})
        state = saved.state_dict()
        cases = {
            "The nodes in another order": (
                GRBM("cba", edges),
                r"other nodes: at position 0 it holds 'a' where this model holds 'c' "
                r"\(the checkpoint lists 3, this model 3\)",
            ),
            "A further node": (
                GRBM("abcd", edges),
                "other nodes: at position 3 it holds nothing where this model holds 'd'",
            ),
            "The edges in another order": (
                GRBM("abc", edges[::-1]),
                r"other edges: at position 0 it holds \('a', 'b'\) where this model holds \('b', 'c'\)",
            ),
            "Another edge": (
                GRBM("abc", [("a", "b"), ("a", "c")]),
                r"other edges: at position 1 it holds \('b', 'c'\) where this model holds \('a', 'c'\)",
            ),
            "An edge less": (
                GRBM("abc", edges[:1]),
                r"other edges: at position 1 it holds \('b', 'c'\) where this model holds nothing "
                r"\(the checkpoint lists 2, this model 1\)",
            ),
            "Hidden nodes where the checkpoint has none": (
                GRBM("abc", edges, hidden_nodes=["c"]),
                "other hidden nodes: at position 0 it holds nothing where this model holds 'c'",
            ),
        }
        for label, (model, message) in cases.items():
            with self.subTest(label):
                before = {key: value.clone() for key, value in model.state_dict().items()}
                with self.assertRaisesRegex(ValueError, message):
                    model.load_state_dict(state)
                with self.assertRaisesRegex(ValueError, "nothing of the model was loaded"):
                    model.load_state_dict(state, strict=False)
                for key, value in model.state_dict().items():
                    self.assertTrue(torch.equal(before[key], value), key)

        with self.subTest("Other hidden nodes"):
            hidden_a, hidden_c = (GRBM("abc", edges, hidden_nodes=[node]) for node in "ac")
            with self.assertRaisesRegex(
                ValueError, "other hidden nodes: at position 0 it holds 'a' where this model holds 'c'"
            ):
                hidden_c.load_state_dict(hidden_a.state_dict())

        with self.subTest("A record that does not decode"):
            for broken in (torch.zeros(3, dtype=torch.uint8), state["graph_json"][:-2], state["linear"]):
                with self.assertRaisesRegex(ValueError, "`graph_json` that does not decode"):
                    GRBM("abc", edges).load_state_dict({**state, "graph_json": broken})

    def test_checkpoint_accepts_the_same_graph_written_differently(self):
        # The endpoints of an edge swapped, the hidden nodes given in another order, and labels
        # that are equal to those of the checkpoint without being the same objects
        saved = GRBM([0, 1, 2, 3], [(0, 1), (1, 2), (2, 3)], hidden_nodes=[1, 3])
        same = GRBM(np.arange(4), [(1, 0), (2, 1), (3.0, 2)], hidden_nodes=[3, 1])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            same.load_state_dict(saved.state_dict())
        torch.testing.assert_close(same.quadratic, saved.quadratic)
        saved.load_state_dict(same.state_dict())

    def test_checkpoint_labels(self):
        # A tuple is written as a list and a label that JSON cannot hold by its repr
        nodes = [(0, 0), (0, 1), "a", 2, 2.5, None, True, frozenset({1}), ("b", (3, 4))]
        edges = [((0, 0), (0, 1)), ("a", frozenset({1})), (None, ("b", (3, 4)))]
        model = GRBM(nodes, edges, hidden_nodes=[frozenset({1}), (0, 1)])
        record = json.loads(bytes(model.graph_json.tolist()))
        unknown = {"repr": "frozenset({1})"}
        self.assertListEqual(
            [[0, 0], [0, 1], "a", 2, 2.5, None, True, unknown, ["b", [3, 4]]], record["nodes"]
        )
        self.assertListEqual([[[0, 0], [0, 1]], ["a", unknown], [None, ["b", [3, 4]]]], record["edges"])
        self.assertListEqual([[0, 1], unknown], record["hidden_nodes"])

        file = io.BytesIO()
        torch.save(model.state_dict(), file)
        file.seek(0)
        state = torch.load(file, weights_only=True)
        GRBM(nodes, edges, hidden_nodes=[(0, 1), frozenset({1})]).load_state_dict(state)

        with self.subTest("The message shows the labels"):
            other = [(0, 0), (1, 0), "a", 2, 2.5, None, True, frozenset({1, 2}), ("b", (3, 4))]
            with self.assertRaisesRegex(
                ValueError, r"other nodes: at position 1 it holds \(0, 1\) where this model holds \(1, 0\)"
            ):
                GRBM(other, []).load_state_dict(state)
            other[1] = (0, 1)
            with self.assertRaisesRegex(
                ValueError, r"at position 7 it holds frozenset\(\{1\}\) where this model holds frozenset\(\{1, 2\}\)"
            ):
                GRBM(other, []).load_state_dict(state)

    def test_checkpoint_without_the_record_loads_with_a_warning(self):
        # As a checkpoint that was written before the record existed: by position
        model = random_model(6, 0.5, seed=3)
        old = {key: value for key, value in model.state_dict().items() if key != "graph_json"}
        other = GRBM(model.nodes, model.edges)
        with self.assertWarnsRegex(UserWarning, "holds no record of its graph .* loaded by position"):
            result = other.load_state_dict(old)
        self.assertEqual(([], []), (result.missing_keys, result.unexpected_keys))
        torch.testing.assert_close(other.linear, model.linear)
        torch.testing.assert_close(other.quadratic, model.quadratic)

        with self.subTest("A checkpoint with the record loads without a warning"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                other.load_state_dict(model.state_dict())

        with self.subTest("A state without any bias of the model is not such a checkpoint"):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                result = other.load_state_dict({}, strict=False)
            self.assertListEqual(["linear", "quadratic"], result.missing_keys)

    def test_checkpoint_of_a_sampler_or_a_network_carries_the_graph(self):
        edges = [("a", "b"), ("b", "c")]
        sampler = BlockSampler(GRBM("abc", edges), num_chains=3, seed=0)
        state = sampler.state_dict()
        self.assertIn("model.graph_json", state)
        self.assertTrue(all(isinstance(value, torch.Tensor) for value in state.values()))

        same = BlockSampler(GRBM("abc", edges), num_chains=3, seed=1)
        same.load_state_dict(state)
        torch.testing.assert_close(same.model.quadratic, sampler.model.quadratic)
        torch.testing.assert_close(same.state, sampler.state)

        reordered = BlockSampler(GRBM("cba", edges), num_chains=3, seed=1)
        biases = reordered.model.linear.detach().clone(), reordered.model.quadratic.detach().clone()
        with self.assertRaisesRegex(
            ValueError, "other nodes: at position 0 it holds 'a' where this model holds 'c'"
        ):
            reordered.load_state_dict(state)
        torch.testing.assert_close(reordered.model.linear.detach(), biases[0])
        torch.testing.assert_close(reordered.model.quadratic.detach(), biases[1])

        with self.subTest("A sampler's checkpoint without the record warns"):
            old = {key: value for key, value in state.items() if key != "model.graph_json"}
            with self.assertWarnsRegex(UserWarning, "holds no record of its graph"):
                same.load_state_dict(old)

        with self.subTest("A model inside a network"):
            def network(nodes: str) -> torch.nn.ModuleDict:
                return torch.nn.ModuleDict(
                    {"encoder": torch.nn.Linear(2, 3), "prior": GRBM(nodes, edges)}
                )

            saved = network("abc")
            self.assertIn("prior.graph_json", saved.state_dict())
            network("abc").load_state_dict(saved.state_dict())
            with self.assertRaisesRegex(ValueError, "other nodes: at position 0"):
                network("cba").load_state_dict(saved.state_dict())

    # ------------------------------------------------------------------ misc ------------------

    def test_double(self):
        model = random_model(10, 0.5, seed=15).double()
        spins = randspins(5, 10).double()
        self.assertEqual(torch.float64, model(spins).dtype)
        self.assertEqual(torch.long, model.edge_idx_i.dtype)
        bqm = model_to_bqm(model)
        torch.testing.assert_close(
            model(spins), torch.tensor(bqm.energies((spins.numpy(), model.nodes)))
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda(self):
        model = random_model(20, 0.4, n_hidden=6, seed=16)
        observations = randspins(11, 14, seed=17)
        samples = randspins(5, 20, seed=18)
        spins = randspins(9, 20, seed=19)

        energies = model(spins)
        moments = model.moments(spins)
        data = model.conditional_expectation(model.pad_visible(observations))
        objective = model.quasi_objective(data=data, samples=samples)
        objective.backward()
        grads = [p.grad.clone() for p in model.parameters()]
        model.zero_grad()

        model = model.cuda()
        self.assertTrue(model.edge_idx_i.is_cuda and model.hidden_idx.is_cuda)
        torch.testing.assert_close(model(spins.cuda()).cpu(), energies)
        torch.testing.assert_close(model.moments(spins.cuda()).cpu(), moments)
        data_cuda = model.conditional_expectation(model.pad_visible(observations.cuda()))
        self.assertTrue(data_cuda.is_cuda)
        torch.testing.assert_close(data_cuda.cpu(), data)
        objective_cuda = model.quasi_objective(data=data_cuda, samples=samples.cuda())
        objective_cuda.backward()
        torch.testing.assert_close(objective_cuda.cpu(), objective)
        for grad, p in zip(grads, model.parameters()):
            torch.testing.assert_close(p.grad.cpu(), grad)
        bqm_cuda = to_bqm(model, model.linear, model.quadratic)

        with self.subTest("A checkpoint crosses devices, and its graph is compared on both"):
            self.assertTrue(model.graph_json.is_cuda)
            on_cpu = {key: value.cpu() for key, value in model.state_dict().items()}
            model.load_state_dict(on_cpu)
            fresh = GRBM(model.nodes, model.edges, model.hidden_nodes)
            fresh.load_state_dict(model.state_dict())
            torch.testing.assert_close(fresh.quadratic, model.quadratic.cpu())
            reordered = GRBM(model.nodes[::-1], model.edges, model.hidden_nodes)
            for state in (on_cpu, model.state_dict()):
                with self.assertRaisesRegex(ValueError, "other nodes: at position 0 it holds 0"):
                    reordered.load_state_dict(state)
                with self.assertRaisesRegex(ValueError, "other nodes: at position 0 it holds 19"):
                    model.load_state_dict(reordered.state_dict())

        model.cpu()
        self.assertEqual(bqm_cuda, to_bqm(model, model.linear, model.quadratic))


if __name__ == "__main__":
    unittest.main()
