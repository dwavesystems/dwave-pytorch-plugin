# Copyright 2026 D-Wave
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
import pickle
import unittest

import torch

from dwave.plugins.torch import functional
from dwave.plugins.torch.graph import GraphIndex

# The triangle a, b, c with the dangling node d, in the node order "dbac", so that the node
# indices (d=0, b=1, a=2, c=3) differ from the order in which the nodes are written
NODES = "dbac"
EDGES = [("a", "b"), ("a", "c"), ("a", "d"), ("b", "c")]
LINEAR = torch.tensor([1.0, -2.0, 3.0, 0.0])  # h_d, h_b, h_a, h_c
QUADRATIC = torch.tensor([1.0, 2.0, 3.0, -4.0])  # J_ab, J_ac, J_ad, J_bc
# Four configurations (s_d, s_b, s_a, s_c) and their energies sum_i h_i s_i + sum_ij J_ij s_i s_j;
# the third, for example, has energy (1 + 2 + 3 + 0) + (-1 - 2 + 3 - 4) = 6 - 4 = 2
SPINS = torch.tensor([[1.0, 1.0, 1.0, 1.0],
                      [-1.0, -1.0, -1.0, -1.0],
                      [1.0, -1.0, 1.0, -1.0],
                      [1.0, 1.0, -1.0, -1.0]])
ENERGIES = torch.tensor([4.0, 0.0, 2.0, -2.0])
# The effective fields h_k + sum_l J_kl s_l of the first and the third configuration; for the
# third, those of d, b, a and c are 1 + 3, -2 + 1 + 4, 3 - 1 - 2 + 3 and 0 + 2 + 4
FIELDS_FIRST = torch.tensor([4.0, -5.0, 9.0, -2.0])
FIELDS_THIRD = torch.tensor([4.0, 3.0, 3.0, 6.0])
# A second model with the biases negated and the couplings doubled, for batches of models: its
# energies of the four configurations are -6 + 2 * (-4) = -14 for the third, for example
LINEAR_2 = torch.stack([LINEAR, -LINEAR])
QUADRATIC_2 = torch.stack([QUADRATIC, 2 * QUADRATIC])
ENERGIES_2 = torch.tensor([2.0, 6.0, -14.0, 8.0])
FIELDS_2_THIRD = torch.tensor([5.0, 12.0, -3.0, 12.0])  # -h + 2 * (3, 5, 0, 6)


class TestGraphIndex(unittest.TestCase):
    def setUp(self):
        self.graph = GraphIndex(NODES, EDGES)

    def test_index(self):
        graph = GraphIndex("dbac", [("a", "b"), ("a", "c"), ("d", "a"), ("b", "c")])
        self.assertTupleEqual(tuple("dbac"), graph.nodes)
        self.assertTupleEqual((("a", "b"), ("a", "c"), ("d", "a"), ("b", "c")), graph.edges)
        self.assertDictEqual({"d": 0, "b": 1, "a": 2, "c": 3}, graph.node_to_idx)
        self.assertEqual(4, graph.n_nodes)
        self.assertEqual(4, graph.n_edges)
        # canonical orientation: smaller index first
        self.assertListEqual([1, 2, 0, 1], graph.edge_idx_i.tolist())
        self.assertListEqual([2, 3, 2, 3], graph.edge_idx_j.tolist())
        self.assertListEqual([1, 2, 3, 2], graph.degrees().tolist())
        # every edge is found under both orientations
        self.assertEqual(8, len(graph.edge_to_idx))
        self.assertListEqual([0, 1, 2, 3], [graph.edge_to_idx[e] for e in graph.edges])
        self.assertListEqual([0, 1, 2, 3], [graph.edge_to_idx[e[::-1]] for e in graph.edges])
        self.assertIn("n_nodes=4, n_edges=4", repr(graph))

    def test_module(self):
        graph = GraphIndex("abc", [("a", "b")])
        self.assertIsInstance(graph, torch.nn.Module)
        self.assertEqual(0, len(list(graph.parameters())))
        self.assertSetEqual({"edge_idx_i", "edge_idx_j"}, {name for name, _ in graph.named_buffers()})
        self.assertDictEqual({}, dict(graph.state_dict()), "index buffers are derived, not saved")

        with self.subTest("Buffers move with the module"):
            graph.to("meta")
            self.assertEqual("meta", graph.edge_idx_i.device.type)
            self.assertEqual("meta", graph.edge_idx_j.device.type)

        with self.subTest("The module can be copied and pickled"):
            graph = GraphIndex("abc", [("a", "b")])
            clone = copy.deepcopy(graph)
            self.assertTupleEqual(graph.nodes, clone.nodes)
            self.assertDictEqual(graph.node_to_idx, clone.node_to_idx)
            self.assertTrue(torch.equal(graph.edge_idx_i, clone.edge_idx_i))
            self.assertTupleEqual(graph.nodes, pickle.loads(pickle.dumps(graph)).nodes)
            self.assertTupleEqual(graph.edges, pickle.loads(pickle.dumps(graph)).edges)

    def test_quadratic_matrix(self):
        # Row k holds the couplings of node k, in the node order d, b, a, c
        expected = torch.tensor([[0.0, 0.0, 3.0, 0.0],
                                 [0.0, 0.0, 1.0, -4.0],
                                 [3.0, 1.0, 0.0, 2.0],
                                 [0.0, -4.0, 2.0, 0.0]])
        matrix = self.graph.quadratic_matrix(QUADRATIC)
        torch.testing.assert_close(matrix, expected)
        # every edge at both of its positions
        torch.testing.assert_close(matrix[self.graph.edge_idx_i, self.graph.edge_idx_j], QUADRATIC)
        torch.testing.assert_close(matrix[self.graph.edge_idx_j, self.graph.edge_idx_i], QUADRATIC)
        batched = self.graph.quadratic_matrix(QUADRATIC_2)
        self.assertEqual((2, 4, 4), tuple(batched.shape))
        torch.testing.assert_close(batched[1], 2 * expected)
        for bad in (torch.zeros(3), torch.tensor(1.0)):
            with self.assertRaisesRegex(ValueError, "Expected 4 edge biases"):
                self.graph.quadratic_matrix(bad)

    def test_quadratic_from_matrix(self):
        # The inverse of quadratic_matrix: the bias of an edge is read at (smaller index,
        # larger index), so a symmetric matrix and its upper triangle hold the same biases
        matrix = self.graph.quadratic_matrix(QUADRATIC)
        torch.testing.assert_close(self.graph.quadratic_from_matrix(matrix), QUADRATIC)
        torch.testing.assert_close(self.graph.quadratic_from_matrix(matrix.triu()), QUADRATIC)
        torch.testing.assert_close(
            self.graph.quadratic_from_matrix(self.graph.quadratic_matrix(QUADRATIC_2)), QUADRATIC_2
        )
        # entries of pairs that are not edges are not read: (d, b) and (d, c) here
        dense = matrix.clone()
        dense[0, 1] = dense[1, 0] = dense[0, 3] = dense[3, 0] = 7.0
        torch.testing.assert_close(self.graph.quadratic_from_matrix(dense), QUADRATIC)
        integers = self.graph.quadratic_from_matrix(torch.arange(16).reshape(4, 4))
        self.assertEqual((integers.dtype, integers.tolist()), (torch.int64, [6, 11, 2, 7]))
        for bad in (torch.zeros(4), torch.zeros(4, 3), torch.zeros(3, 3)):
            with self.assertRaisesRegex(ValueError, r"shape \(\.\.\., 4, 4\)"):
                self.graph.quadratic_from_matrix(bad)

    def test_biases_left_out_are_the_modules_own(self):
        # A module that holds `linear` and `quadratic` is a model: biases that are left out are
        # its own, in every method that takes biases. A bare graph holds none.
        class Model(GraphIndex):
            def __init__(self, nodes, edges):
                super().__init__(nodes, edges)
                self.linear = torch.nn.Parameter(LINEAR.clone())
                self.register_buffer("quadratic", QUADRATIC.clone())

        model = Model(self.graph.nodes, self.graph.edges)
        torch.testing.assert_close(
            model.energy(SPINS), self.graph.energy(SPINS, linear=LINEAR, quadratic=QUADRATIC)
        )
        torch.testing.assert_close(model.quadratic_matrix(), self.graph.quadratic_matrix(QUADRATIC))
        expected = self.graph.effective_field(SPINS, linear=LINEAR, quadratic=QUADRATIC)
        torch.testing.assert_close(model.effective_field(SPINS), expected)
        torch.testing.assert_close(
            model.excitation_energies(SPINS), 2 * SPINS * expected
        )
        with self.subTest("One of the two given, the other its own"):
            torch.testing.assert_close(
                model.energy(SPINS, quadratic=torch.zeros(4)), SPINS @ LINEAR
            )
            torch.testing.assert_close(
                model.effective_field(SPINS, linear=torch.zeros(4)), expected - LINEAR
            )
        with self.subTest("A coupling matrix given, the linear biases its own"):
            matrix = self.graph.quadratic_matrix(QUADRATIC)
            torch.testing.assert_close(model.effective_field(SPINS, quadratic_matrix=matrix), expected)
        with self.subTest("Biases of its own are checked like biases that are given"):
            with torch.no_grad():
                model.quadratic[2] = torch.nan
            for call in (
                lambda: model.energy(SPINS),
                lambda: model.quadratic_matrix(),
                lambda: model.effective_field(SPINS),
            ):
                with self.assertRaisesRegex(ValueError, "quadratic must hold finite biases; 1 of 4"):
                    call()
        with self.subTest("A graph without biases of its own"):
            for call in (
                lambda: self.graph.energy(SPINS),
                lambda: self.graph.energy(SPINS, linear=LINEAR),
                lambda: self.graph.quadratic_matrix(),
                lambda: self.graph.effective_field(SPINS),
                lambda: self.graph.excitation_energies(SPINS, linear=LINEAR),
            ):
                with self.assertRaisesRegex(TypeError, "GraphIndex holds no .* biases of its own"):
                    call()

    def test_biases_are_keywords(self):
        # A call names its biases: by position, two tensors of one bias per node on a graph
        # with as many edges as nodes could be swapped without an error
        with self.assertRaisesRegex(TypeError, "positional"):
            self.graph.energy(SPINS, LINEAR, QUADRATIC)
        with self.assertRaisesRegex(TypeError, "positional"):
            self.graph.effective_field(SPINS, LINEAR, QUADRATIC)
        with self.assertRaisesRegex(TypeError, "positional"):
            self.graph.excitation_energies(SPINS, LINEAR, QUADRATIC)
        torch.testing.assert_close(
            self.graph.energy(spins=SPINS, quadratic=QUADRATIC, linear=LINEAR), ENERGIES
        )

    def test_resolve_biases(self):
        # The biases of a call: those given, and the module's own in place of each one left out
        class Tied(GraphIndex):
            """A model with one field for all nodes and one coupling for all edges."""

            def __init__(self, nodes, edges):
                super().__init__(nodes, edges)
                self.field = torch.nn.Parameter(torch.tensor(0.1))
                self.coupling = torch.nn.Parameter(torch.tensor(-0.4))

            @property
            def linear(self):
                return self.field.expand(self.n_nodes)

            @property
            def quadratic(self):
                return self.coupling.expand(self.n_edges)

        model = Tied(NODES, EDGES)
        linear, quadratic = model.resolve_biases()
        torch.testing.assert_close(linear, torch.full((4,), 0.1))
        torch.testing.assert_close(quadratic, torch.full((4,), -0.4))
        linear, quadratic = model.resolve_biases(quadratic=QUADRATIC)
        self.assertIs(quadratic, QUADRATIC)
        torch.testing.assert_close(linear, torch.full((4,), 0.1))
        linear, quadratic = model.resolve_biases(LINEAR)
        self.assertIs(linear, LINEAR)
        torch.testing.assert_close(quadratic, torch.full((4,), -0.4))

        with self.subTest("A graph without biases of its own returns the ones given"):
            linear, quadratic = self.graph.resolve_biases(LINEAR_2, QUADRATIC_2)
            self.assertIs(linear, LINEAR_2)
            self.assertIs(quadratic, QUADRATIC_2)
            with self.assertRaisesRegex(TypeError, "GraphIndex holds no linear biases of its own"):
                self.graph.resolve_biases(quadratic=QUADRATIC)
            with self.assertRaisesRegex(TypeError, "GraphIndex holds no quadratic biases of its own"):
                self.graph.resolve_biases(LINEAR)

        with self.subTest("The biases are checked as by validate_biases"):
            with self.assertRaisesRegex(ValueError, "one per node"):
                self.graph.resolve_biases(torch.zeros(3), QUADRATIC)
            with self.assertRaisesRegex(ValueError, "same batch of models"):
                model.resolve_biases(LINEAR_2)
            with self.assertRaisesRegex(ValueError, "quadratic must hold finite biases; 1 of 4"):
                model.resolve_biases(quadratic=torch.tensor([1.0, torch.nan, 3.0, -4.0]))
            with self.assertRaisesRegex(TypeError, "linear must be a torch.Tensor"):
                model.resolve_biases(LINEAR.tolist())

        with self.subTest("The own biases of a model whose biases are computed are a model's"):
            # The spins of the four configurations sum to 4, -4, 0 and 0, and their products
            # along the four edges to 4, 4, 0 and -2: energies 0.1 times the one minus 0.4
            # times the other
            torch.testing.assert_close(model.energy(SPINS), torch.tensor([-1.2, -2.0, 0.0, 0.8]))

    def test_methods_are_the_functions_behind_a_check(self):
        # Every formula is computed by dwave.plugins.torch.functional; a method checks its
        # arguments and lays them out for the function, and adds nothing to the result
        matrix = self.graph.quadratic_matrix(QUADRATIC)
        idx = torch.tensor([2, 0])
        partial = SPINS.clone()
        partial[1, 3] = torch.nan
        zeroed = torch.nan_to_num(partial, nan=0.0)
        edges = self.graph.edge_idx_i, self.graph.edge_idx_j
        self.assertTrue(torch.equal(
            self.graph.energy(SPINS, linear=LINEAR, quadratic=QUADRATIC), functional.energy(SPINS, LINEAR, matrix)
        ))
        self.assertTrue(torch.equal(
            self.graph.effective_field(partial, linear=LINEAR, quadratic_matrix=matrix, idx=idx),
            functional.effective_field(zeroed, LINEAR, matrix, idx),
        ))
        self.assertTrue(torch.equal(
            self.graph.effective_field(partial, linear=LINEAR, quadratic=QUADRATIC, idx=idx),
            functional.scattered_effective_field(zeroed, LINEAR, QUADRATIC, *edges, idx),
        ))
        self.assertTrue(torch.equal(
            self.graph.sufficient_statistics(SPINS), functional.sufficient_statistics(SPINS, *edges)
        ))
        self.assertTrue(torch.equal(
            self.graph.moments(SPINS), functional.moments(SPINS, *edges)
        ))
        fields = functional.scattered_effective_field(SPINS, LINEAR, QUADRATIC, *edges)
        self.assertTrue(torch.equal(
            self.graph.excitation_energies(SPINS, linear=LINEAR, quadratic=QUADRATIC),
            functional.excitation_energies(SPINS, fields),
        ))
        with self.subTest("A batch of models: the biases get the dimension that the samples have"):
            spins = SPINS.expand(2, 4, 4)
            matrices = self.graph.quadratic_matrix(QUADRATIC_2)
            self.assertTrue(torch.equal(
                self.graph.energy(spins, linear=LINEAR_2, quadratic=QUADRATIC_2),
                functional.energy(spins, LINEAR_2[:, None, :], matrices),
            ))
            self.assertTrue(torch.equal(
                self.graph.effective_field(spins, linear=LINEAR_2, quadratic=QUADRATIC_2),
                functional.scattered_effective_field(
                    spins, LINEAR_2[:, None, :], QUADRATIC_2[:, None, :], *edges
                ),
            ))

    def test_energy(self):
        torch.testing.assert_close(self.graph.energy(SPINS, linear=LINEAR, quadratic=QUADRATIC), ENERGIES)

        with self.subTest("A single configuration"):
            torch.testing.assert_close(self.graph.energy(SPINS[2], linear=LINEAR, quadratic=QUADRATIC), ENERGIES[2])

        with self.subTest("Unbatched biases apply to spins of any leading shape"):
            energies = self.graph.energy(SPINS.reshape(2, 2, 4), linear=LINEAR, quadratic=QUADRATIC)
            torch.testing.assert_close(energies, ENERGIES.reshape(2, 2))

        with self.subTest("A batch of models with M configurations each"):
            spins = torch.stack([SPINS[:2], SPINS[2:]])  # the first two, and the last two
            energies = self.graph.energy(spins, linear=LINEAR_2, quadratic=QUADRATIC_2)
            torch.testing.assert_close(energies, torch.stack([ENERGIES[:2], ENERGIES_2[2:]]))

        with self.subTest("A batch of models with one configuration each"):
            energies = self.graph.energy(SPINS[[0, 2]], linear=LINEAR_2, quadratic=QUADRATIC_2)
            torch.testing.assert_close(energies, torch.stack([ENERGIES[0], ENERGIES_2[2]]))

    def test_energy_validation(self):
        spins = SPINS.reshape(2, 2, 4)
        # Broadcasting would silently return (2, 2, 2) energies
        for linear, quadratic in ((LINEAR, QUADRATIC_2), (LINEAR_2, QUADRATIC)):
            with self.assertRaisesRegex(ValueError, "same batch of models"):
                self.graph.energy(spins, linear=linear, quadratic=quadratic)
        with self.assertRaisesRegex(ValueError, "one per node"):
            self.graph.energy(spins, linear=torch.zeros(2, 3), quadratic=QUADRATIC_2)
        with self.assertRaisesRegex(ValueError, "one per edge"):
            self.graph.energy(spins, linear=LINEAR_2, quadratic=torch.zeros(2, 3))
        with self.subTest("Biases that are not finite, floating or of one dtype"):
            with self.assertRaisesRegex(ValueError, "linear must hold finite biases; 1 of 4"):
                self.graph.energy(SPINS, linear=torch.tensor([1.0, torch.nan, 3.0, 0.0]), quadratic=QUADRATIC)
            with self.assertRaisesRegex(ValueError, "quadratic must have a floating dtype"):
                self.graph.energy(SPINS, linear=LINEAR, quadratic=torch.tensor([1, 2, 3, -4]))
            with self.assertRaisesRegex(ValueError, "linear and quadratic must have the same dtype"):
                self.graph.energy(SPINS, linear=LINEAR, quadratic=QUADRATIC.double())

    def test_energy_checks_spins(self):
        # Anything but spins raises. Bits would get an energy of their own without an error: the
        # third configuration as bits, (1, 0, 1, 0), has 1 + 3 + 3 = 7 where the spins have 2
        def energy(spins):
            return self.graph.energy(spins, linear=LINEAR, quadratic=QUADRATIC)

        with self.assertRaisesRegex(ValueError, "^spins must hold only -1 and .1, but holds 0s and 1s"):
            energy((SPINS + 1) / 2)
        for dtype in (torch.int64, torch.int8, torch.bool):
            with self.assertRaisesRegex(ValueError, "^spins must have a floating dtype"):
                energy(SPINS.to(dtype))
        with self.assertRaisesRegex(TypeError, "^spins must be a torch.Tensor, got list"):
            energy(SPINS.tolist())
        for bad in (SPINS[:, :3], torch.ones(2, 5), torch.tensor(1.0)):
            with self.assertRaisesRegex(ValueError, "^spins must have"):
                energy(bad)
        for value in (0.5, 3.0, 0.0, torch.nan, torch.inf):
            broken = SPINS.clone()
            broken[1, 2] = value
            with self.assertRaisesRegex(ValueError, "^spins must hold only -1 and .1; 1 of 16"):
                energy(broken)

        with self.subTest("A batch of models needs spins batched like the biases"):
            # Five configurations under two models: neither one per model nor (2, M, 4)
            with self.assertRaisesRegex(ValueError, r"^spins must have shape \(2, 'M', 4\) or \(2, 4\)"):
                self.graph.energy(torch.ones(5, 4), linear=LINEAR_2, quadratic=QUADRATIC_2)
            with self.assertRaisesRegex(ValueError, "batched like the biases"):
                self.graph.energy(torch.ones(3, 2, 5, 4), linear=LINEAR_2, quadratic=QUADRATIC_2)

        with self.subTest("An empty batch has no energies"):
            self.assertEqual((0,), tuple(energy(SPINS[:0]).shape))

    def test_spins_of_another_floating_dtype_are_converted(self):
        # Exact for -1 and +1: the results are those of spins in the dtype of the biases
        for dtype in (torch.float64, torch.float16):
            with self.subTest(dtype=dtype):
                energies = self.graph.energy(SPINS.to(dtype), linear=LINEAR, quadratic=QUADRATIC)
                self.assertEqual(torch.float32, energies.dtype)
                torch.testing.assert_close(energies, ENERGIES)
                fields = self.graph.effective_field(SPINS.to(dtype), linear=LINEAR, quadratic=QUADRATIC)
                self.assertEqual(torch.float32, fields.dtype)
                torch.testing.assert_close(fields[2], FIELDS_THIRD)
                excitations = self.graph.excitation_energies(
                    SPINS[2].to(dtype), linear=LINEAR, quadratic=QUADRATIC
                )
                self.assertEqual(torch.float32, excitations.dtype)
                torch.testing.assert_close(excitations, torch.tensor([8.0, -6.0, 6.0, -12.0]))
        with self.subTest("Biases in double precision, spins in single"):
            energies = self.graph.energy(SPINS, linear=LINEAR.double(), quadratic=QUADRATIC.double())
            self.assertEqual(torch.float64, energies.dtype)
            torch.testing.assert_close(energies, ENERGIES.double())
        with self.subTest("The statistics and the moments have no biases: the dtype of the spins"):
            self.assertEqual(torch.float64, self.graph.sufficient_statistics(SPINS.double()).dtype)
            self.assertEqual(torch.float64, self.graph.moments(SPINS.double()).dtype)

    def test_sufficient_statistics(self):
        # The spins (s_d, s_b, s_a, s_c) followed by their products along ab, ac, ad, bc
        expected = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                                 [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
                                 [1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0],
                                 [1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0]])
        torch.testing.assert_close(self.graph.sufficient_statistics(SPINS), expected)
        # The energy is linear in the biases, with the statistics as coefficients
        torch.testing.assert_close(expected @ torch.cat([LINEAR, QUADRATIC]), ENERGIES)
        self.assertEqual((2, 2, 8), tuple(self.graph.sufficient_statistics(SPINS.reshape(2, 2, 4)).shape))
        with self.subTest("Spins are checked"):
            with self.assertRaisesRegex(ValueError, "these are bits"):
                self.graph.sufficient_statistics((SPINS + 1) / 2)
            with self.assertRaisesRegex(ValueError, "^spins must have a floating dtype"):
                self.graph.sufficient_statistics(SPINS.long())
            # Six columns on four nodes used to return ten columns of products
            for bad in (torch.ones(2, 6), torch.ones(2, 3)):
                with self.assertRaisesRegex(ValueError, "one column for each of the 4 variables"):
                    self.graph.sufficient_statistics(bad)
            with self.assertRaisesRegex(TypeError, "torch.Tensor"):
                self.graph.sufficient_statistics(SPINS.tolist())

    def test_moments(self):
        # The mean spins (s_d, s_b, s_a, s_c) of the four configurations, then their mean
        # products along ab, ac, ad, bc: the columns of test_sufficient_statistics, averaged
        expected = torch.tensor([0.5, 0.0, 0.0, -0.5, 0.0, 0.5, 0.5, 0.5])
        moments = self.graph.moments(SPINS)
        self.assertEqual((8,), tuple(moments.shape))
        torch.testing.assert_close(moments, expected)
        torch.testing.assert_close(moments, self.graph.sufficient_statistics(SPINS).mean(0))
        # The mean energy is linear in the biases, with the moments as coefficients
        torch.testing.assert_close(moments @ torch.cat([LINEAR, QUADRATIC]), ENERGIES.mean())

        with self.subTest("All leading dimensions are averaged over"):
            torch.testing.assert_close(self.graph.moments(SPINS.reshape(2, 2, 4)), expected)
            torch.testing.assert_close(
                self.graph.moments(SPINS[2]), self.graph.sufficient_statistics(SPINS[2])
            )

        with self.subTest("A sparse graph, whose moments are summed over the edges"):
            # 400 nodes on a ring: 400 ** 2 is above 100 times the 400 edges
            ring = GraphIndex(range(400), [(k, (k + 1) % 400) for k in range(400)])
            generator = torch.Generator().manual_seed(0)
            spins = 2.0 * torch.randint(0, 2, (37, 400), generator=generator) - 1
            torch.testing.assert_close(
                ring.moments(spins), ring.sufficient_statistics(spins).mean(0), rtol=0, atol=1e-6
            )

        with self.subTest("Expectations of spins are accepted, with gradients"):
            relaxed = (0.5 * SPINS).requires_grad_()
            moments = self.graph.moments(relaxed)
            torch.testing.assert_close(moments[:4], 0.5 * expected[:4])
            torch.testing.assert_close(moments[4:], 0.25 * expected[4:])
            # d/ds_a of the mean of s_a s_b is s_b over the number of configurations
            grad, = torch.autograd.grad(moments[4], relaxed)
            torch.testing.assert_close(grad[:, 2], 0.5 * SPINS[:, 1] / 4)

        with self.subTest("Anything but spins or their expectations raises"):
            with self.assertRaisesRegex(ValueError, "^spins must hold spins or soft spins.*these are bits"):
                self.graph.moments((SPINS + 1) / 2)
            with self.assertRaisesRegex(ValueError, r"^spins must hold values in \[-1, 1\]"):
                self.graph.moments(2 * SPINS)
            with self.assertRaisesRegex(ValueError, "^spins must hold finite values"):
                self.graph.moments(SPINS * torch.tensor([1.0, torch.nan, 1.0, 1.0]))
            with self.assertRaisesRegex(ValueError, "^spins must have a floating dtype"):
                self.graph.moments(SPINS.long())
            with self.assertRaisesRegex(TypeError, "^spins must be a torch.Tensor, got list"):
                self.graph.moments(SPINS.tolist())
            for bad in (torch.ones(2, 6), torch.ones(2, 3)):
                with self.assertRaisesRegex(ValueError, "one column for each of the 4 variables"):
                    self.graph.moments(bad)
            # A mean over no configuration would be NaN
            with self.assertRaisesRegex(ValueError, r"^spins must hold at least one configuration.*\(0, 4\)"):
                self.graph.moments(SPINS[:0])

    def test_effective_field(self):
        fields = self.graph.effective_field(SPINS, linear=LINEAR, quadratic=QUADRATIC)
        self.assertEqual((4, 4), tuple(fields.shape))
        torch.testing.assert_close(fields[0], FIELDS_FIRST)
        torch.testing.assert_close(fields[2], FIELDS_THIRD)

        with self.subTest("The fields are the gradients of the energy"):
            spins = SPINS.clone().requires_grad_()
            energies = self.graph.energy(spins, linear=LINEAR, quadratic=QUADRATIC)
            grad, = torch.autograd.grad(energies.sum(), spins)
            torch.testing.assert_close(grad, fields)

        with self.subTest("A single configuration"):
            single = self.graph.effective_field(SPINS[2], linear=LINEAR, quadratic=QUADRATIC)
            torch.testing.assert_close(single, FIELDS_THIRD)

        with self.subTest("A subset of nodes"):
            idx = torch.tensor([2, 0])  # the fields of a and of d
            subset = self.graph.effective_field(SPINS[2], linear=LINEAR, quadratic=QUADRATIC, idx=idx)
            torch.testing.assert_close(subset, torch.tensor([3.0, 4.0]))

        with self.subTest("Unknown spins contribute nothing to the fields"):
            unknown = SPINS[2].clone()
            # s_b is unknown: the field of a loses 1 * s_b and the field of c loses -4 * s_b
            unknown[1] = torch.nan
            fields_unknown = self.graph.effective_field(unknown, linear=LINEAR, quadratic=QUADRATIC)
            torch.testing.assert_close(fields_unknown, torch.tensor([4.0, 3.0, 4.0, 2.0]))

        with self.subTest("A precomputed coupling matrix"):
            coupling = self.graph.quadratic_matrix(QUADRATIC)
            torch.testing.assert_close(
                self.graph.effective_field(SPINS, linear=LINEAR, quadratic_matrix=coupling), fields
            )

        with self.subTest("A batch of models with M configurations each"):
            spins = SPINS[2].expand(2, 1, 4)  # the third configuration under both models
            batched = self.graph.effective_field(spins, linear=LINEAR_2, quadratic=QUADRATIC_2)
            torch.testing.assert_close(batched, torch.stack([FIELDS_THIRD, FIELDS_2_THIRD])[:, None])

        with self.subTest("A batch of models with one configuration each"):
            spins = SPINS[2].expand(2, 4)
            batched = self.graph.effective_field(spins, linear=LINEAR_2, quadratic=QUADRATIC_2)
            torch.testing.assert_close(batched, torch.stack([FIELDS_THIRD, FIELDS_2_THIRD]))

    def test_effective_field_validation(self):
        spins = SPINS.reshape(2, 2, 4)
        coupling = self.graph.quadratic_matrix(QUADRATIC_2)
        # Broadcasting would silently return (2, 2, 2, 4) fields
        for linear, quadratic in ((LINEAR, QUADRATIC_2), (LINEAR_2, QUADRATIC)):
            with self.assertRaisesRegex(ValueError, "same batch of models"):
                self.graph.effective_field(spins, linear=linear, quadratic=quadratic)
        with self.assertRaisesRegex(ValueError, "same batch of models"):
            self.graph.effective_field(spins, linear=LINEAR, quadratic_matrix=coupling)
        with self.assertRaisesRegex(ValueError, "one per node"):
            self.graph.effective_field(spins, linear=torch.zeros(3), quadratic=QUADRATIC)
        # Biases that are left out are the module's own, which a bare graph does not hold
        with self.assertRaisesRegex(TypeError, "no quadratic biases of its own"):
            self.graph.effective_field(spins, linear=LINEAR_2)
        with self.assertRaisesRegex(TypeError, "no linear biases of its own"):
            self.graph.effective_field(spins, quadratic=QUADRATIC)
        with self.assertRaisesRegex(ValueError, "not both"):
            self.graph.effective_field(spins, linear=LINEAR_2, quadratic=QUADRATIC_2, quadratic_matrix=coupling)

        with self.subTest("A coupling matrix of another shape or dtype"):
            matrix = self.graph.quadratic_matrix(QUADRATIC)
            for bad in (torch.zeros(3, 3), torch.zeros(4), matrix[:, :3]):
                with self.assertRaisesRegex(ValueError, r"quadratic_matrix must have shape \(\.\.\., 4, 4\)"):
                    self.graph.effective_field(SPINS, linear=LINEAR, quadratic_matrix=bad)
            with self.assertRaisesRegex(ValueError, "linear and quadratic_matrix must have the same dtype"):
                self.graph.effective_field(SPINS, linear=LINEAR, quadratic_matrix=matrix.double())
            with self.assertRaisesRegex(ValueError, "quadratic_matrix must have a floating dtype"):
                self.graph.effective_field(SPINS, linear=LINEAR, quadratic_matrix=matrix.long())
            with self.assertRaisesRegex(TypeError, "quadratic_matrix must be a torch.Tensor"):
                self.graph.effective_field(SPINS, linear=LINEAR, quadratic_matrix=matrix.tolist())

        with self.subTest("Biases that are not finite"):
            with self.assertRaisesRegex(ValueError, "quadratic must hold finite biases; 1 of 4"):
                self.graph.effective_field(
                    SPINS, linear=LINEAR, quadratic=torch.tensor([1.0, 2.0, torch.inf, -4.0])
                )

    def test_effective_field_checks_spins(self):
        # Both the scatters over the edges and the dense product check the spins; the methods
        # that are built on the fields check them through it
        matrix = self.graph.quadratic_matrix(QUADRATIC)
        calls = {
            "per-edge biases": lambda spins: self.graph.effective_field(
                spins, linear=LINEAR, quadratic=QUADRATIC
            ),
            "coupling matrix": lambda spins: self.graph.effective_field(
                spins, linear=LINEAR, quadratic_matrix=matrix
            ),
            "excitation energies": lambda spins: self.graph.excitation_energies(
                spins, linear=LINEAR, quadratic=QUADRATIC
            ),
        }
        unknown = "^spins must hold only -1, .1 and NaN"
        for label, call in calls.items():
            with self.subTest(label):
                with self.assertRaisesRegex(ValueError, f"{unknown} .an unknown spin., but holds 0s and 1s"):
                    call((SPINS + 1) / 2)
                with self.assertRaisesRegex(ValueError, "^spins must have a floating dtype"):
                    call(SPINS.long())
                with self.assertRaisesRegex(TypeError, "^spins must be a torch.Tensor"):
                    call(SPINS.tolist())
                with self.assertRaisesRegex(ValueError, "one column for each of the 4 variables"):
                    call(SPINS[:, :3])
                with self.assertRaisesRegex(ValueError, f"{unknown}"):
                    call(0.5 * SPINS)
                # An infinite entry used to count as the largest finite number: a huge field
                for value in (torch.inf, -torch.inf):
                    broken = SPINS.clone()
                    broken[0, 1] = value
                    with self.assertRaisesRegex(ValueError, f"{unknown}.*; 1 of 16 entries"):
                        call(broken)
        with self.subTest("A batch of models needs spins batched like the biases"):
            with self.assertRaisesRegex(ValueError, "batched like the biases"):
                self.graph.effective_field(torch.ones(5, 4), linear=LINEAR_2, quadratic=QUADRATIC_2)

    def test_effective_field_scatter(self):
        # Per-edge biases take the scatters over the edges, which give the fields of the dense
        # product with the matrix of the biases, with their gradients
        matrix = self.graph.quadratic_matrix(QUADRATIC)
        dense = self.graph.effective_field(SPINS, linear=LINEAR, quadratic_matrix=matrix)
        scattered = self.graph.effective_field(SPINS, linear=LINEAR, quadratic=QUADRATIC)
        torch.testing.assert_close(scattered, dense)
        torch.testing.assert_close(scattered[2], FIELDS_THIRD)

        with self.subTest("A batch of models, a subset of nodes and unknown spins"):
            spins = SPINS[2].expand(2, 3, 4).clone()
            spins[:, 1, 1] = torch.nan
            matrix = self.graph.quadratic_matrix(QUADRATIC_2)
            for kwargs in (dict(), dict(idx=torch.tensor([2, 0]))):
                torch.testing.assert_close(
                    self.graph.effective_field(spins, linear=LINEAR_2, quadratic=QUADRATIC_2, **kwargs),
                    self.graph.effective_field(spins, linear=LINEAR_2, quadratic_matrix=matrix, **kwargs),
                )

        with self.subTest("The gradients with respect to the biases agree"):
            grads = []
            for dense in (True, False):
                linear, quadratic = LINEAR.clone().requires_grad_(), QUADRATIC.clone().requires_grad_()
                if dense:
                    couplings = dict(quadratic_matrix=self.graph.quadratic_matrix(quadratic))
                else:
                    couplings = dict(quadratic=quadratic)
                fields = self.graph.effective_field(SPINS, linear=linear, **couplings)
                grads.append(torch.autograd.grad((fields * SPINS).sum(), (linear, quadratic)))
            torch.testing.assert_close(grads[0], grads[1])

        with self.subTest("Per-edge biases are checked"):
            with self.assertRaisesRegex(ValueError, "one per edge"):
                self.graph.effective_field(SPINS, linear=LINEAR, quadratic=torch.zeros(3))

    def test_excitation_energies(self):
        # Twice the spin times its field: 2 * (1, -1, 1, -1) * (4, 3, 3, 6) for the third configuration
        energies = self.graph.excitation_energies(SPINS[2], linear=LINEAR, quadratic=QUADRATIC)
        torch.testing.assert_close(energies, torch.tensor([8.0, -6.0, 6.0, -12.0]))

        with self.subTest("The energy released by a flip is the difference of the energies"):
            for k in range(4):
                flipped = SPINS[2].clone()
                flipped[k] = -flipped[k]
                energy = self.graph.energy(SPINS[2], linear=LINEAR, quadratic=QUADRATIC)
                after = self.graph.energy(flipped, linear=LINEAR, quadratic=QUADRATIC)
                torch.testing.assert_close(energies[k], energy - after)

        with self.subTest("The arguments of effective_field"):
            batched = self.graph.excitation_energies(
                SPINS[2].expand(2, 4), linear=LINEAR_2, quadratic=QUADRATIC_2, idx=torch.tensor([3])
            )
            torch.testing.assert_close(batched, torch.tensor([[-12.0], [-24.0]]))

    def test_validate_biases(self):
        self.assertEqual(torch.Size([]), self.graph.validate_biases(LINEAR, QUADRATIC))
        self.assertEqual(torch.Size([2]), self.graph.validate_biases(LINEAR_2, QUADRATIC_2))
        with self.assertRaisesRegex(ValueError, "one per node"):
            self.graph.validate_biases(torch.zeros(3), QUADRATIC)
        with self.assertRaisesRegex(ValueError, "one per edge"):
            self.graph.validate_biases(LINEAR, torch.zeros(3))
        with self.assertRaisesRegex(ValueError, "same batch of models"):
            self.graph.validate_biases(LINEAR_2, QUADRATIC)

        with self.subTest("Biases must be finite"):
            for value in (torch.nan, torch.inf, -torch.inf):
                linear, quadratic = LINEAR_2.clone(), QUADRATIC_2.clone()
                linear[1, 2] = quadratic[0, 3] = quadratic[1, 0] = value
                with self.assertRaisesRegex(ValueError, "linear must hold finite biases; 1 of 8"):
                    self.graph.validate_biases(linear, QUADRATIC_2)
                with self.assertRaisesRegex(ValueError, "quadratic must hold finite biases; 2 of 8"):
                    self.graph.validate_biases(LINEAR_2, quadratic)
            # Biases that require gradients are checked like any others
            self.graph.validate_biases(LINEAR.clone().requires_grad_(), QUADRATIC.clone().requires_grad_())

        with self.subTest("Biases must be floating tensors of one dtype"):
            with self.assertRaisesRegex(ValueError, "linear must have a floating dtype, got torch.int64"):
                self.graph.validate_biases(torch.tensor([1, -2, 3, 0]), QUADRATIC)
            with self.assertRaisesRegex(ValueError, "quadratic must have a floating dtype, got torch.bool"):
                self.graph.validate_biases(LINEAR, QUADRATIC > 0)
            with self.assertRaisesRegex(ValueError, "must have the same dtype, got torch.float32 and torch.float64"):
                self.graph.validate_biases(LINEAR, QUADRATIC.double())
            self.assertEqual(torch.Size([]), self.graph.validate_biases(LINEAR.double(), QUADRATIC.double()))
            with self.assertRaisesRegex(TypeError, "linear must be a torch.Tensor, got list"):
                self.graph.validate_biases(LINEAR.tolist(), QUADRATIC)
            with self.assertRaisesRegex(TypeError, "quadratic must be a torch.Tensor, got NoneType"):
                self.graph.validate_biases(LINEAR, None)

    def test_validate_spins(self):
        self.graph.validate_spins(SPINS)
        self.graph.validate_spins(SPINS.reshape(2, 2, 4), torch.Size([2]))
        self.graph.validate_spins(SPINS.reshape(2, 2, 4), torch.Size([]))  # unbatched biases
        with self.assertRaisesRegex(ValueError, r"only -1 and \+1"):
            self.graph.validate_spins(0.5 * SPINS)
        with self.assertRaisesRegex(ValueError, "these are bits"):
            self.graph.validate_spins((SPINS + 1) / 2)
        with self.assertRaisesRegex(ValueError, "floating dtype"):
            self.graph.validate_spins(SPINS.long())
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            self.graph.validate_spins(SPINS.tolist())
        with self.assertRaisesRegex(ValueError, r"spins must have shape \(\.\.\., M, 4\)"):
            self.graph.validate_spins(SPINS[0])
        with self.assertRaisesRegex(ValueError, "batched like the biases"):
            self.graph.validate_spins(SPINS.reshape(2, 2, 4), torch.Size([3]))
        with self.assertRaisesRegex(ValueError, "At least one sample"):
            self.graph.validate_spins(SPINS[:0])
        with self.assertRaisesRegex(ValueError, r"only -1 and \+1"):
            self.graph.validate_spins(0.5 * SPINS)

    def test_edgeless(self):
        graph = GraphIndex([0, 1], [])
        self.assertEqual(0, graph.n_edges)
        self.assertEqual((0,), tuple(graph.edge_idx_i.shape))
        self.assertListEqual([0, 0], graph.degrees().tolist())
        self.assertDictEqual({}, graph.edge_to_idx)
        torch.testing.assert_close(graph.quadratic_matrix(torch.zeros(0)), torch.zeros(2, 2))
        with self.subTest("The energy is the linear term alone"):
            spins, linear = torch.tensor([[1.0, -1.0], [1.0, 1.0]]), torch.tensor([0.5, 2.0])
            energies = graph.energy(spins, linear=linear, quadratic=torch.zeros(0))
            torch.testing.assert_close(energies, torch.tensor([-1.5, 2.5]))

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "duplicate entries"):
            GraphIndex("aab", [])
        with self.assertRaisesRegex(ValueError, "not a node"):
            GraphIndex("ab", [("a", "c")])
        with self.assertRaisesRegex(ValueError, r"Self-loops.*\('a', 'a'\)"):
            GraphIndex("ab", [("a", "a")])
        with self.assertRaisesRegex(ValueError, "Duplicate edges"):
            GraphIndex("ab", [("a", "b"), ("b", "a")])
        with self.assertRaisesRegex(TypeError, "Nodes must be hashable"):
            GraphIndex([[0], [1]], [])
        with self.assertRaisesRegex(TypeError, "Edge endpoints must be hashable"):
            GraphIndex([0, 1], [([0], 1)])


if __name__ == "__main__":
    unittest.main()
