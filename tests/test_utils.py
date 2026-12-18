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
"""The conversions between tensors and dimod objects, at their home in the samplers, and the
deprecated module that used to hold them."""

import importlib
import math
import sys
import unittest
import warnings

import torch
from dimod import BINARY, SPIN, BinaryQuadraticModel, ExactSolver, SampleSet
from torch import Tensor

from dwave.plugins.torch import samplers
from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import sampleset_to_tensor, to_bqm


class TestDeprecatedModule(unittest.TestCase):
    def test_utils_warns_once_and_gives_the_same_functions(self):
        # `dwave.plugins.torch.utils` held the two conversions before they moved beside the
        # sampler that uses them. It still imports, with one warning that names the new home
        sys.modules.pop("dwave.plugins.torch.utils", None)
        with self.assertWarnsRegex(
            DeprecationWarning, r"import `to_bqm` and `sampleset_to_tensor` from "
            r"dwave\.plugins\.torch\.samplers"
        ):
            utils = importlib.import_module("dwave.plugins.torch.utils")
        self.assertIs(utils.to_bqm, samplers.to_bqm)
        self.assertIs(utils.sampleset_to_tensor, samplers.sampleset_to_tensor)
        self.assertEqual(["sampleset_to_tensor", "to_bqm"], sorted(utils.__all__))
        with warnings.catch_warnings(record=True) as caught:  # a second import is silent
            warnings.simplefilter("always")
            importlib.import_module("dwave.plugins.torch.utils")
        self.assertEqual([], caught)

    def test_the_samplers_export_the_conversions(self):
        self.assertIn("to_bqm", samplers.dimod_sampler.__all__)
        self.assertIn("sampleset_to_tensor", samplers.dimod_sampler.__all__)
        self.assertIs(samplers.dimod_sampler.to_bqm, to_bqm)


class TestSamplesetToTensor(unittest.TestCase):
    def test_sample_to_tensor(self):
        bogus_energy = [999] * 3
        spins_in = [[1, -1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]
        ss = SampleSet.from_samples((spins_in, list("dbca")), SPIN, bogus_energy)
        spins = sampleset_to_tensor(list("cabd"), ss)
        self.assertTupleEqual((3, 4), tuple(spins.shape))
        self.assertIsInstance(spins, Tensor)
        self.assertEqual(torch.float32, spins.dtype)
        # Test variable ordering is respected
        self.assertListEqual(
            spins.tolist(), [[1, 1, -1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]
        )

        with self.subTest("Aggregated samples are repeated according to their occurrences"):
            ss = SampleSet.from_samples(([[1, -1], [-1, 1]], "ab"), SPIN, [0, 0],
                                        num_occurrences=[3, 1])
            spins = sampleset_to_tensor("ba", ss)
            self.assertListEqual(spins.tolist(), [[-1, 1]] * 3 + [[1, -1]])

        with self.subTest("Empty sample sets"):
            ss = SampleSet.from_samples(([], "ab"), SPIN, [])
            self.assertEqual((0, 2), tuple(sampleset_to_tensor("ab", ss).shape))

        with self.subTest("The tensor is built on the CPU: there is no `device` option"):
            self.assertEqual("cpu", spins.device.type)
            with self.assertRaises(TypeError):
                sampleset_to_tensor("ba", ss, device="cpu")

    def test_sample_to_tensor_gives_spins_whatever_the_vartype(self):
        # The bits of a sample set in BINARY become spins: the rows are the configurations
        # whose energies the sample set reports, as they are for the same answer in SPIN
        bqm = BinaryQuadraticModel(
            {"a": 0.3, "b": -0.2, "c": 0.5}, {("a", "b"): 0.8, ("b", "c"): -0.6}, 0.0, SPIN
        )
        in_spins = ExactSolver().sample(bqm)
        in_bits = in_spins.change_vartype(BINARY, inplace=False)
        self.assertSetEqual({0, 1}, set(in_bits.record.sample.flatten().tolist()))
        spins = sampleset_to_tensor("cab", in_bits)
        self.assertEqual(torch.float32, spins.dtype)
        self.assertTrue(torch.all(spins.abs() == 1))
        torch.testing.assert_close(spins, sampleset_to_tensor("cab", in_spins))
        energies = torch.tensor(bqm.energies((spins.numpy(), list("cab"))))
        torch.testing.assert_close(energies, torch.tensor(in_bits.record.energy.copy()))

        with self.subTest("Aggregated bits are repeated like aggregated spins"):
            ss = SampleSet.from_samples(([[1, 0], [0, 1]], "ab"), BINARY, [0, 0],
                                        num_occurrences=[3, 1])
            self.assertListEqual(sampleset_to_tensor("ba", ss).tolist(), [[-1, 1]] * 3 + [[1, -1]])

        with self.subTest("Other variable types hold no spins"):
            ss = SampleSet.from_samples(([[2, 0], [0, 1]], "ab"), "INTEGER", [0, 0])
            with self.assertRaisesRegex(ValueError, "SPIN or the BINARY variable type.*INTEGER"):
                sampleset_to_tensor("ab", ss)


class TestToBqm(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = GraphIndex("dbac", [["a", "b"], ("a", "c"), ("a", "d"), ("b", "c")])
        self.linear = torch.tensor([-3.0, 0.0, 1.0, 3.0], requires_grad=True)
        self.quadratic = torch.tensor([-1.0, 1.0, 2.0, 0.0], requires_grad=True)

    def test_to_bqm(self):
        graph, linear, quadratic = self.graph, self.linear, self.quadratic

        with self.subTest("Variables in node order, biases keyed by nodes and edges"):
            bqm = to_bqm(graph, linear, quadratic)
            self.assertIsInstance(bqm, BinaryQuadraticModel)
            self.assertEqual(SPIN, bqm.vartype)
            self.assertEqual(0.0, bqm.offset)
            self.assertListEqual(list("dbac"), list(bqm.variables))
            self.assertDictEqual({"d": -3.0, "b": 0.0, "a": 1.0, "c": 3.0}, dict(bqm.linear))
            self.assertDictEqual(
                {("a", "b"): -1.0, ("a", "c"): 1.0, ("a", "d"): 2.0, ("b", "c"): 0.0},
                {tuple(sorted(e)): b for e, b in bqm.quadratic.items()},
            )

        with self.subTest("Energies agree with those of the graph"):
            spins = torch.tensor([[1.0, -1.0, 1.0, 1.0], [-1.0, -1.0, 1.0, -1.0]])
            torch.testing.assert_close(
                torch.tensor(bqm.energies((spins.numpy(), list(graph.nodes))), dtype=torch.float32),
                graph.energy(spins, linear=linear.detach(), quadratic=quadratic.detach()),
            )

        with self.subTest("Prefactor"):
            bqm = to_bqm(graph, linear, quadratic, prefactor=2.0)
            self.assertListEqual(
                [bqm.get_linear(v) for v in graph.nodes], (2 * linear).detach().tolist()
            )
            self.assertListEqual(
                [bqm.get_quadratic(u, v) for u, v in graph.edges], (2 * quadratic).detach().tolist()
            )

        with self.subTest("Clipping after scaling"):
            # Scaled by 2, the linear biases -3, 0, 1, 3 become -6, 0, 2, 6 and clip to -0.1, 0,
            # 1.5, 1.5; clipped first, they would end at -0.2, 0, 2, 3. Likewise the quadratic
            # biases -1, 1, 2, 0 end at -0.05, 2, 3, 0 rather than -0.1, 2, 4, 0.
            bqm = to_bqm(graph, linear, quadratic, 2, [-0.1, 1.5], [-0.05, 3])
            for expected, node in zip([-0.1, 0, 1.5, 1.5], graph.nodes):
                self.assertAlmostEqual(expected, bqm.get_linear(node), places=6)
            for expected, (u, v) in zip([-0.05, 2, 3, 0], graph.edges):
                self.assertAlmostEqual(expected, bqm.get_quadratic(u, v), places=6)

        with self.subTest("Edgeless"):
            bqm = to_bqm(GraphIndex([0, 1], []), torch.zeros(2), torch.zeros(0))
            self.assertDictEqual({0: 0.0, 1: 0.0}, dict(bqm.linear))
            self.assertEqual(0, bqm.num_interactions)

        with self.subTest("A model is converted with its own biases"):
            model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges, linear=linear,
                                                    quadratic=quadratic)
            self.assertEqual(to_bqm(model), to_bqm(graph, linear, quadratic))
            self.assertEqual(to_bqm(model, prefactor=2.0), to_bqm(graph, linear, quadratic, 2.0))
            with self.assertRaisesRegex(TypeError, "no linear biases of its own"):
                to_bqm(graph)

        with self.subTest("One bias given, the other the module's own"):
            model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges, linear=linear,
                                                    quadratic=quadratic)
            doubled = to_bqm(model, linear=2 * linear)
            self.assertEqual(doubled, to_bqm(graph, 2 * linear, quadratic))
            self.assertEqual(to_bqm(model, quadratic=-quadratic), to_bqm(graph, linear, -quadratic))
            with self.assertRaisesRegex(TypeError, "no quadratic biases of its own"):
                to_bqm(graph, linear)

        with self.subTest("Any graph module that holds biases is converted with them"):
            class Tied(GraphIndex):  # one bias shared by the nodes, one by the edges
                linear = property(lambda self: torch.full((self.n_nodes,), 0.5))
                quadratic = property(lambda self: torch.full((self.n_edges,), -2.0))

            bqm = to_bqm(Tied(graph.nodes, graph.edges), prefactor=2.0, quadratic_range=(-3, 3))
            self.assertListEqual([1.0] * 4, [bqm.get_linear(v) for v in graph.nodes])
            self.assertListEqual([-3.0] * 4, [bqm.get_quadratic(u, v) for u, v in graph.edges])

        with self.subTest("Shape validation"):
            with self.assertRaisesRegex(ValueError, "Expected 4 linear biases"):
                to_bqm(graph, torch.zeros(3), quadratic)
            with self.assertRaisesRegex(ValueError, "Expected 4 quadratic biases"):
                to_bqm(graph, linear, torch.zeros(4, 4))
            # one model, not a batch of models
            with self.assertRaisesRegex(ValueError, r"Expected 4 linear biases.*shape \(2, 4\)"):
                to_bqm(graph, torch.zeros(2, 4), torch.zeros(2, 4))

        with self.subTest("Biases that are not tensors"):
            with self.assertRaises(TypeError):
                to_bqm(graph, [-3.0, 0.0, 1.0, 3.0], quadratic)
            with self.assertRaises(TypeError):
                to_bqm(graph, linear, quadratic.detach().numpy())

    def test_to_bqm_refuses_what_would_convert_silently(self):
        graph, linear, quadratic = self.graph, self.linear, self.quadratic

        with self.subTest("Biases that are not finite"):
            for bad in (math.nan, math.inf, -math.inf):
                with self.assertRaisesRegex(ValueError, "linear.*finite"):
                    to_bqm(graph, torch.tensor([bad, 0.0, 1.0, 3.0]), quadratic)
                with self.assertRaisesRegex(ValueError, "quadratic.*finite"):
                    to_bqm(graph, linear, torch.tensor([bad, 1.0, bad, 0.0]))
            model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
            with torch.no_grad():
                model.quadratic[1] = math.nan
            with self.assertRaisesRegex(ValueError, "quadratic.*finite"):
                to_bqm(model)

        with self.subTest("Biases of an integer dtype, or of two dtypes"):
            with self.assertRaisesRegex(ValueError, "linear.*floating dtype"):
                to_bqm(graph, torch.tensor([1, 0, -1, 2]), quadratic)
            with self.assertRaisesRegex(ValueError, "same dtype"):
                to_bqm(graph, linear, quadratic.double())

        with self.subTest("A prefactor that is not finite"):
            for bad in (math.nan, math.inf):
                with self.assertRaisesRegex(ValueError, "`prefactor` should be finite"):
                    to_bqm(graph, linear, quadratic, prefactor=bad)
            with self.assertRaises(TypeError):  # the name before the rename
                to_bqm(graph, linear, quadratic, scalar=2.0)

        with self.subTest("A range that is not an ordered pair"):
            # torch.clip with the bounds in the wrong order sets every bias to the second one
            for bad in ((1, -1), (math.nan, 1.0), (1.0, math.nan), (0.0,), 2.0):
                with self.assertRaisesRegex(ValueError, "`linear_range` should be a pair"):
                    to_bqm(graph, linear, quadratic, linear_range=bad)
                with self.assertRaisesRegex(ValueError, "`quadratic_range` should be a pair"):
                    to_bqm(graph, linear, quadratic, quadratic_range=bad)
            # equal bounds and infinite bounds are ranges
            bqm = to_bqm(graph, linear, quadratic, linear_range=(0, 0),
                         quadratic_range=(-math.inf, 1))
            self.assertListEqual([0.0] * 4, [bqm.get_linear(v) for v in graph.nodes])
            self.assertListEqual(
                [-1.0, 1.0, 1.0, 0.0], [bqm.get_quadratic(u, v) for u, v in graph.edges]
            )


if __name__ == "__main__":
    unittest.main()
