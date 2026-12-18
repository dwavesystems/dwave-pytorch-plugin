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

import itertools
import math
import unittest

import networkx as nx
import torch
from dimod import (BINARY, SPIN, ExactSolver, IdentitySampler, SampleSet, StructureComposite,
                   TrackingComposite)
from dwave.embedding import verify_embedding
from dwave.graphs import zephyr_graph

from dwave.plugins.torch.models.boltzmann_machine import GraphRestrictedBoltzmannMachine as GRBM
from dwave.plugins.torch.samplers.dimod_sampler import DimodSampler
from dwave.plugins.torch.graph import GraphIndex
from dwave.preprocessing import SpinReversalTransformComposite
from dwave.samplers import SimulatedAnnealingSampler, SteepestDescentSampler
from dwave.system import FixedEmbeddingComposite
from tests.helper_functions import set_weights


def linear_of(bqm, graph) -> torch.Tensor:
    """Linear biases of ``bqm`` as a tensor in the node order of ``graph``."""
    return torch.tensor([bqm.get_linear(node) for node in graph.nodes], dtype=torch.float32)


def quadratic_of(bqm, graph) -> torch.Tensor:
    """Quadratic biases of ``bqm`` as a tensor in the edge order of ``graph``."""
    return torch.tensor([bqm.get_quadratic(u, v) for u, v in graph.edges], dtype=torch.float32)


class TestDimodSampler(unittest.TestCase):
    def setUp(self) -> None:
        # Create a triangle graph with an additional dangling vertex
        #       a
        #     / | \
        #    b--c  d
        # Note the node order is deliberately "dbac" in order to test variable orderings
        self.nodes = list("dbac")
        self.edges = [["a", "b"], ["a", "c"], ["a", "d"], ["b", "c"]]
        self.n = 4

        self.bm = GRBM(self.nodes, self.edges)
        set_weights(self.bm, [0.0, 1, 2, 3], [1, 2, 3, 6])

    def test_properties(self):
        sampler = DimodSampler(self.bm, IdentitySampler(), prefactor=2, linear_range=[-1, 1],
                               sample_kwargs=dict(num_reads=3))
        self.assertIs(self.bm, sampler.model)
        self.assertIsInstance(sampler.sampler, IdentitySampler)
        self.assertEqual(2.0, sampler.prefactor)
        self.assertEqual((-1, 1), sampler.linear_range)
        self.assertIsNone(sampler.quadratic_range)
        self.assertDictEqual(dict(num_reads=3), sampler.sample_kwargs)

    def test_to_bqm(self):
        set_weights(self.bm, [-3, 0, 1, 3.0], [-1, 1, 2.0, 0])

        with self.subTest("Unscaled and unclipped"):
            bqm = DimodSampler(self.bm, IdentitySampler()).to_bqm()
            self.assertEqual(SPIN, bqm.vartype)
            self.assertListEqual(list("dbac"), list(bqm.variables))
            torch.testing.assert_close(linear_of(bqm, self.bm), torch.tensor([-3.0, 0.0, 1.0, 3.0]))
            torch.testing.assert_close(quadratic_of(bqm, self.bm), torch.tensor([-1.0, 1.0, 2.0, 0.0]))

        with self.subTest("Scaled by the prefactor, then clipped"):
            sampler = DimodSampler(self.bm, IdentitySampler(), prefactor=2,
                                   linear_range=(-1, 5), quadratic_range=(-0.5, 3))
            bqm = sampler.to_bqm()
            torch.testing.assert_close(linear_of(bqm, self.bm), torch.tensor([-1.0, 0.0, 2.0, 5.0]))
            torch.testing.assert_close(quadratic_of(bqm, self.bm), torch.tensor([-0.5, 2.0, 3.0, 0.0]))

    def test_sample(self):
        grbm = GRBM(list("abcd"), [("a", "b"), ("a", "c"), ("a", "d"), ("b", "c")])

        with self.subTest("Spins should be identical to input."):
            initial_states = [[1, 1, 1, 1],
                              [1, 1, 1, 1],
                              [-1, -1, 1, -1]]
            sampler = DimodSampler(grbm, IdentitySampler(),
                                   sample_kwargs=dict(initial_states=(initial_states, "abcd")))
            spins = sampler.sample()
            self.assertIsInstance(spins, torch.Tensor)
            self.assertTupleEqual((3, 4), tuple(spins.shape))
            self.assertListEqual(initial_states, spins.tolist())

        with self.subTest("Prefactor should scale weights up."):
            set_weights(grbm, [1.0] * 4, [-1.0] * 4)
            prefactor = 12345
            tracker = TrackingComposite(SteepestDescentSampler())
            sampler = DimodSampler(grbm, tracker, prefactor=prefactor)
            sampler.sample()
            bqm = tracker.input["bqm"]
            torch.testing.assert_close(linear_of(bqm, grbm), torch.full((4,), float(prefactor)))
            torch.testing.assert_close(quadratic_of(bqm, grbm), torch.full((4,), -float(prefactor)))

        with self.subTest("Linear weights should be clipped to be 0."):
            set_weights(grbm, [-2, -0.002, 0.002, 3], [-1.0] * 4)
            tracker = TrackingComposite(SteepestDescentSampler())
            sampler = DimodSampler(grbm, tracker, prefactor=100, linear_range=[0, 0])
            sampler.sample()
            torch.testing.assert_close(
                linear_of(tracker.input["bqm"], grbm), torch.tensor([0, 0, 0, 0.0])
            )

        with self.subTest("Linear weights should be clipped to be within range."):
            tracker = TrackingComposite(SteepestDescentSampler())
            sampler = DimodSampler(grbm, tracker, prefactor=100, linear_range=[-1, 1])
            sampler.sample()
            torch.testing.assert_close(
                linear_of(tracker.input["bqm"], grbm), torch.tensor([-1, -0.2, 0.2, 1])
            )

        with self.subTest("Quadratic weights should be clipped to be within range."):
            set_weights(grbm, [0.0] * 4, [-2, -0.002, 0.002, 3])
            tracker = TrackingComposite(SteepestDescentSampler())
            sampler = DimodSampler(grbm, tracker, prefactor=100, quadratic_range=[-1, 1])
            sampler.sample()
            torch.testing.assert_close(
                quadratic_of(tracker.input["bqm"], grbm), torch.tensor([-1, -0.2, 0.2, 1])
            )

        with self.subTest("Quadratic weights should be clipped to be 0."):
            tracker = TrackingComposite(SteepestDescentSampler())
            sampler = DimodSampler(grbm, tracker, prefactor=100, quadratic_range=[0, 0])
            sampler.sample()
            torch.testing.assert_close(
                quadratic_of(tracker.input["bqm"], grbm), torch.tensor([0, 0, 0, 0.0])
            )

    def test_aggregated_samples_are_expanded(self):
        class AggregatingSampler:
            def sample(self, bqm, **kwargs):
                n = bqm.num_variables
                return SampleSet.from_samples(
                    ([[1] * n, [-1] * n], list(bqm.variables)), vartype=SPIN, energy=[0, 0],
                    num_occurrences=[3, 1],
                )

        sampler = DimodSampler(self.bm, AggregatingSampler())
        spins = sampler.sample()
        self.assertEqual((4, 4), tuple(spins.shape))
        self.assertEqual(3, int((spins[:, 0] == 1).sum()))
        with self.subTest("The sample set is kept as returned by the sampler"):
            self.assertListEqual([3, 1], sampler.sample_set.record.num_occurrences.tolist())

        conditional = sampler.sample(torch.tensor([[1.0, float("nan"), -1.0, float("nan")]]))
        self.assertEqual((1, 4, 4), tuple(conditional.shape))

    def test_sample_conditional(self):
        sampler = DimodSampler(self.bm, SimulatedAnnealingSampler(), sample_kwargs=dict(num_reads=1))
        spins = torch.tensor([
            [1.0, float("nan"), -1.0, float("nan")],
            [float("nan"), -1.0, float("nan"), 1.0],
        ])
        samples = sampler.sample(spins)

        with self.subTest("Conditional sampling returns expected shape"):
            self.assertTupleEqual(samples.shape, (2, 1, 4))
        samples = samples.squeeze(1)

        with self.subTest("Conditional sampling preserves clamped variables"):
            mask = ~torch.isnan(spins)
            self.assertTrue(torch.all(samples[mask] == spins[mask]))

        with self.subTest("Conditional sampling samples free variables as ±1"):
            free_values = samples[torch.isnan(spins)]
            self.assertTrue(torch.all(free_values.abs() == 1), "Free variables should be sampled as ±1")

        with self.subTest("Conditional sampling supports multiple reads."):
            num_reads = 5
            sampler = DimodSampler(self.bm, SimulatedAnnealingSampler(),
                                   sample_kwargs=dict(num_reads=num_reads))
            samples = sampler.sample(spins)
            self.assertTupleEqual(samples.shape, (2, 5, 4))
            mask = ~torch.isnan(spins)
            for i in range(num_reads):
                self.assertTrue(torch.all(samples[:, i, :][mask] == spins[mask]))
                self.assertTrue(torch.all(samples[:, i, :][~mask].abs() == 1))

        with self.subTest("Batch dimensions are preserved."):
            samples = sampler.sample(spins.reshape(2, 1, 4))
            self.assertTupleEqual(samples.shape, (2, 1, 5, 4))

        with self.subTest("Conditional sampling with all variables clamped returns input unchanged."):
            clamped = torch.tensor([
                [+1.0, -1.0, -1.0, +1.0],
                [-1.0, +1.0, -1.0, -1.0],
            ])
            samples = sampler.sample(clamped)
            self.assertTupleEqual(samples.shape, (2, 5, 4))
            for i in range(num_reads):
                torch.testing.assert_close(samples[:, i, :], clamped)

        with self.subTest("Conditional sampling supports mixed fully clamped and partially clamped rows."):
            mixed = torch.tensor([
                [1.0, -1.0, -1.0, 1.0],          # fully clamped
                [-1.0, float("nan"), 1.0, -1.0],  # partially clamped
            ])
            samples = sampler.sample(mixed)
            for i in range(num_reads):
                torch.testing.assert_close(samples[0, i, :], mixed[0])
            self.assertTrue(torch.all(samples[1, :, 0] == -1))
            self.assertTrue(torch.all(samples[1, :, 2] == 1))
            self.assertTrue(torch.all(samples[1, :, 3] == -1))

        with self.subTest("Conditional sampling rejects invalid input shape."):
            with self.assertRaisesRegex(ValueError, "spins must have one column for each of the 4"):
                sampler.sample(torch.ones((2, self.n - 1)))

        with self.subTest("Conditional sampling rejects invalid spin values."):
            with self.assertRaisesRegex(ValueError, r"spins must hold only -1, \+1 and NaN"):
                sampler.sample(torch.tensor([[1.0, 0.0, -1.0, float("nan")]]))

    def test_inputs_are_checked(self):
        # Partially observed spins are a floating-point tensor of -1, +1 and NaN with one column
        # per node, and explicit biases finite floating-point tensors of one dtype. A wrong
        # input raises a named error before anything is submitted.
        nan = float("nan")
        tracker = TrackingComposite(ExactSolver())
        sampler = DimodSampler(self.bm, tracker)
        for spins, error, message in (
            (torch.tensor([[1, -1, 1, 1]]), ValueError, "spins must have a floating dtype"),
            (torch.tensor([[True, True, False, True]]), ValueError, "spins must have a floating dtype"),
            (torch.tensor([[0.0, 1.0, 1.0, 0.0]]), ValueError, "spins must hold .* these are bits"),
            (torch.tensor([[1.0, math.inf, nan, 1.0]]), ValueError, r"spins must hold only -1, \+1"),
            (torch.ones(2, 3), ValueError, "spins must have one column for each of the 4 variables"),
            ([[1.0, -1.0, 1.0, nan]], TypeError, "spins must be a torch.Tensor, got list"),
        ):
            with self.assertRaisesRegex(error, message):
                sampler.sample(spins)

        with self.subTest("Spins of another floating dtype are converted to the model's"):
            spins = torch.tensor([[1.0, nan, -1.0, nan]], dtype=torch.float64)
            completed = sampler.sample(spins)
            self.assertEqual(torch.float32, completed.dtype)
            self.assertEqual(1, len(tracker.inputs))

        with self.subTest("Explicit biases"):
            tracker = TrackingComposite(ExactSolver())
            sampler = DimodSampler(GraphIndex(self.nodes, self.edges), tracker)
            h, J = torch.zeros(4), torch.zeros(4)
            for linear, quadratic, error, message in (
                (h.long(), J.long(), ValueError, "linear.*floating dtype"),
                (h, J.long(), ValueError, "quadratic.*floating dtype"),
                (h, J.double(), ValueError, "same dtype"),
                (h.tolist(), J, TypeError, "linear.*torch.Tensor, got list"),
                (torch.tensor([nan, 0.0, 0.0, 0.0]), J, ValueError, "linear.*finite"),
                (h, torch.tensor([0.0, math.inf, 0.0, 0.0]), ValueError, "quadratic.*finite"),
                (torch.zeros(2, 4), J, ValueError, "same batch of models"),
            ):
                with self.assertRaisesRegex(error, message):
                    sampler.sample_biases(linear, quadratic)
            self.assertEqual([], tracker.inputs)

    def test_non_finite_biases_are_refused(self):
        # A NaN or infinite bias reads as an ordinary model to the dimod samplers, which answer
        # with spins all the same: the sampler raises before it submits anything
        tracker = TrackingComposite(SimulatedAnnealingSampler())
        sampler = DimodSampler(self.bm, tracker, sample_kwargs=dict(num_reads=2))
        spins = torch.tensor([[1.0, float("nan"), -1.0, float("nan")]])
        for linear, quadratic, message in (
            ([math.nan, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 6.0], "linear.*finite"),
            ([0.0, 1.0, 2.0, 3.0], [1.0, -math.inf, 3.0, 6.0], "quadratic.*finite"),
        ):
            set_weights(self.bm, linear, quadratic)
            for call in (sampler.sample, sampler.to_bqm, lambda: sampler.sample(spins)):
                with self.assertRaisesRegex(ValueError, message):
                    call()
        self.assertEqual([], tracker.inputs)

    def test_prefactor_and_ranges_are_checked(self):
        for prefactor in (0.0, -1.0, math.nan, math.inf):
            with self.assertRaisesRegex(ValueError, "`prefactor` should be finite and positive"):
                DimodSampler(self.bm, IdentitySampler(), prefactor=prefactor)

        sampler = DimodSampler(self.bm, IdentitySampler(), prefactor=0.5)
        with self.subTest("An assignment is checked like the argument"):
            # The estimate of the inverse temperature of reads that are too cold is infinite:
            # the documented `sampler.prefactor /= estimate` would leave a prefactor of 0 and
            # submit a model without biases
            with self.assertRaisesRegex(ValueError, "finite and positive, got 0.0"):
                sampler.prefactor /= math.inf
            with self.assertRaisesRegex(ValueError, "finite and positive, got -0.25"):
                sampler.prefactor /= -2.0
            self.assertEqual(0.5, sampler.prefactor)
            sampler.prefactor /= 2.0
            self.assertEqual(0.25, sampler.prefactor)
            self.assertAlmostEqual(0.25 * 3.0, sampler.to_bqm().get_linear("c"))

        with self.subTest("A range is a pair (low, high) with low <= high"):
            for name in ("linear_range", "quadratic_range"):
                for bad in ((1, -1), (math.nan, 1.0), (0.0,), (0, 1, 2), 3.0, "ab"):
                    with self.assertRaisesRegex(ValueError, f"`{name}` should be a pair"):
                        DimodSampler(self.bm, IdentitySampler(), **{name: bad})
                    with self.assertRaisesRegex(ValueError, f"`{name}` should be a pair"):
                        setattr(sampler, name, bad)
                self.assertIsNone(getattr(sampler, name))
            # in the wrong order, clipping would set every linear bias to -1 without a word
            sampler.prefactor = 1.0
            sampler.linear_range = [-math.inf, 1.5]  # one-sided, from a list
            self.assertEqual((-math.inf, 1.5), sampler.linear_range)
            torch.testing.assert_close(
                linear_of(sampler.to_bqm(), self.bm), torch.tensor([0.0, 1.0, 1.5, 1.5])
            )

    def test_binary_answers_become_spins(self):
        # A sampler may answer in bits whatever the type of the model it was given. The rows
        # are spins all the same: their energies under the model are the ones that the sampler
        # reports for them
        class BinaryAnswers:
            def sample(self, bqm, **kwargs):
                return ExactSolver().sample(bqm).change_vartype("BINARY", inplace=False)

        set_weights(self.bm, [0.3, -0.2, 0.5, 0.1], [0.8, -0.6, 0.4, -0.9])
        sampler = DimodSampler(self.bm, BinaryAnswers())
        reads = sampler.sample()
        self.assertEqual((16, 4), tuple(reads.shape))
        self.assertTrue(torch.all(reads.abs() == 1))
        self.assertIs(BINARY, sampler.sample_set.vartype)
        reported = torch.tensor(sampler.sample_set.record.energy.copy(), dtype=torch.float32)
        torch.testing.assert_close(self.bm.energy(reads).detach(), reported)

        with self.subTest("Conditional sampling and explicit biases"):
            spins = torch.tensor([[1.0, float("nan"), -1.0, float("nan")]])
            completed = sampler.sample(spins)[0]
            self.assertEqual((4, 4), tuple(completed.shape))
            self.assertTrue(torch.all(completed[:, [0, 2]] == torch.tensor([1.0, -1.0])))
            free = {tuple(row) for row in completed[:, [1, 3]].tolist()}
            self.assertSetEqual(set(itertools.product([-1.0, 1.0], repeat=2)), free)
            biased = sampler.sample_biases(self.bm.linear, self.bm.quadratic)
            torch.testing.assert_close(self.bm.energy(biased).detach(), reported)

    def test_conditional_sampling_conditions_the_submitted_model(self):
        # A coupling of 3 between a and b is clipped to 1 when the model is submitted. Given
        # a = +1, the free spins follow the conditional distribution of that submitted model:
        # the field on b is 0.2 + 1, where the coupling of the model would give 0.2 + 3
        model = GRBM("abc", [("a", "b"), ("b", "c")], linear=torch.tensor([0.0, 0.2, 0.0]),
                     quadratic=torch.tensor([3.0, 0.5]))
        tracker = TrackingComposite(ExactSolver())
        sampler = DimodSampler(model, tracker, quadratic_range=(-1, 1))
        sampler.sample()
        submitted = tracker.input["bqm"]
        self.assertEqual(1.0, submitted.get_quadratic("a", "b"))
        sampler.sample(torch.tensor([[1.0, float("nan"), float("nan")]]))
        conditional = tracker.input["bqm"]
        self.assertListEqual(["b", "c"], list(conditional.variables))
        self.assertAlmostEqual(1.2, conditional.get_linear("b"), places=6)
        self.assertAlmostEqual(0.0, conditional.get_linear("c"), places=6)
        self.assertAlmostEqual(0.5, conditional.get_quadratic("b", "c"), places=6)

        # The distribution of (b, c) given a = +1: by enumeration of the submitted model, and
        # as the Boltzmann distribution of the conditional submission
        free = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=2)))
        full = torch.cat([torch.ones(4, 1), free], 1)
        energies = torch.tensor(submitted.energies((full.numpy(), list("abc"))))
        expected = torch.softmax(-energies, 0)
        energies = torch.tensor(conditional.energies((free.numpy(), list("bc"))))
        got = torch.softmax(-energies, 0)
        torch.testing.assert_close(got, expected, rtol=0, atol=1e-6)
        # In closed form, P(b = +1 | a = +1) = sigmoid(-2 * 1.2) = 0.083
        self.assertAlmostEqual(
            float(torch.sigmoid(torch.tensor(-2.4))), float(got[free[:, 0] == 1].sum()), places=6
        )

        with self.subTest("An effective field is a linear bias and is clipped as one"):
            # Scaled by 0.5, the biases are h_b = 0.1 and J_ab = 1.5, clipped to 1: the field
            # 1.1 on b exceeds the linear range and is submitted as 1
            sampler = DimodSampler(model, tracker, prefactor=0.5, linear_range=(-1, 1),
                                   quadratic_range=(-1, 1))
            sampler.sample(torch.tensor([[1.0, float("nan"), float("nan")]]))
            conditional = tracker.input["bqm"]
            self.assertEqual(1.0, conditional.get_linear("b"))
            self.assertAlmostEqual(0.25, conditional.get_quadratic("b", "c"), places=6)
            sampler.linear_range = None
            sampler.sample(torch.tensor([[1.0, float("nan"), float("nan")]]))
            self.assertAlmostEqual(1.1, tracker.input["bqm"].get_linear("b"), places=6)

    def test_num_clipped(self):
        # The numbers of linear and of quadratic biases that the latest call clipped, by hand.
        # In the node order (d, b, a, c) and the edge order (ab, ac, ad, bc):
        #   linear    (-3, 0, 1, 3) * 2 = (-6, 0, 2, 6)  in (-1, 5)   -> (-1, 0, 2, 5): two clipped
        #   quadratic (-1, 1, 2, 0) * 2 = (-2, 2, 4, 0)  in (-0.5, 3) -> (-0.5, 2, 3, 0): two
        set_weights(self.bm, [-3, 0, 1, 3.0], [-1, 1, 2.0, 0])
        tracker = TrackingComposite(ExactSolver())
        sampler = DimodSampler(self.bm, tracker, prefactor=2, linear_range=(-1, 5),
                               quadratic_range=(-0.5, 3))
        self.assertEqual((0, 0), sampler.num_clipped)  # nothing was scaled yet
        sampler.to_bqm()
        self.assertEqual((2, 2), sampler.num_clipped)
        self.assertEqual([], tracker.inputs)  # counted without a submission
        sampler.sample()
        self.assertEqual((2, 2), sampler.num_clipped)  # the count of a call, not a running total

        with self.subTest("A bias at the end of its range is not clipped"):
            sampler.linear_range, sampler.quadratic_range = (-6, 6), (-2, 4)
            sampler.sample()
            self.assertEqual((0, 0), sampler.num_clipped)
            sampler.linear_range, sampler.quadratic_range = (-5.9, 6), None
            sampler.sample()
            self.assertEqual((1, 0), sampler.num_clipped)

        with self.subTest("Explicit biases: counted over all models"):
            # the second model adds one linear bias, 3 * 2 = 6 > 5, and no quadratic one
            sampler.linear_range, sampler.quadratic_range = (-1, 5), (-0.5, 3)
            linear = torch.tensor([[-3.0, 0, 1, 3], [0, 0, 0, 3]])
            quadratic = torch.tensor([[-1.0, 1, 2, 0], [0, 0, 0, 0.25]])
            sampler.sample_biases(linear, quadratic)
            self.assertEqual((3, 2), sampler.num_clipped)
            sampler.prefactor = 0.1  # nothing reaches the ends of a range
            sampler.sample_biases(linear, quadratic)
            self.assertEqual((0, 0), sampler.num_clipped)

        with self.subTest("Observed spins: the model's biases once, and the fields of the rows"):
            # Scaled by 0.5, h_b = 0.1 and J_ab = 1.5, which is clipped to 1: one quadratic
            # bias. Given a = +1 the field on b is 0.1 + 1 = 1.1, clipped to 1 as a linear
            # bias; given a = -1 it is 0.1 - 1 = -0.9, which is not
            model = GRBM("abc", [("a", "b"), ("b", "c")], linear=torch.tensor([0.0, 0.2, 0.0]),
                         quadratic=torch.tensor([3.0, 0.5]))
            sampler = DimodSampler(model, ExactSolver(), prefactor=0.5, linear_range=(-1, 1),
                                   quadratic_range=(-1, 1))
            nan = float("nan")
            sampler.sample()
            self.assertEqual((0, 1), sampler.num_clipped)
            sampler.sample(torch.tensor([[1.0, nan, nan]]))
            self.assertEqual((1, 1), sampler.num_clipped)
            sampler.sample(torch.tensor([[-1.0, nan, nan]]))
            self.assertEqual((0, 1), sampler.num_clipped)
            sampler.sample(torch.tensor([[1.0, nan, nan], [-1.0, nan, nan], [1.0, nan, nan]]))
            self.assertEqual((2, 1), sampler.num_clipped)
            # a row without an unknown spin submits nothing, and no field of it is counted
            sampler.sample(torch.tensor([[1.0, 1.0, 1.0]]))
            self.assertEqual((0, 1), sampler.num_clipped)

        with self.subTest("Without ranges nothing is clipped"):
            sampler = DimodSampler(self.bm, ExactSolver(), prefactor=100)
            sampler.sample()
            self.assertEqual((0, 0), sampler.num_clipped)

    def test_any_graph_module_that_holds_biases(self):
        # The biases are read through `resolve_biases`: a graph module that is not the model
        # class, here with one bias shared by the nodes and one by the edges, is submitted
        # like a model
        class Tied(GraphIndex):
            def __init__(self, nodes, edges):
                super().__init__(nodes, edges)
                self.field = torch.nn.Parameter(torch.tensor(0.5))
                self.coupling = torch.nn.Parameter(torch.tensor(-2.0))

            linear = property(lambda self: self.field.expand(self.n_nodes))
            quadratic = property(lambda self: self.coupling.expand(self.n_edges))

        tied = Tied(self.nodes, self.edges)
        tracker = TrackingComposite(ExactSolver())
        sampler = DimodSampler(tied, tracker, prefactor=2, quadratic_range=(-3, 3))
        bqm = sampler.to_bqm()
        torch.testing.assert_close(linear_of(bqm, tied), torch.full((4,), 1.0))
        torch.testing.assert_close(quadratic_of(bqm, tied), torch.full((4,), -3.0))
        self.assertEqual((0, 4), sampler.num_clipped)
        self.assertEqual((16, 4), tuple(sampler.sample().shape))
        self.assertEqual(bqm, tracker.input["bqm"])
        # given d = +1 and b = -1, the fields on a and c hold the clipped couplings
        reads = sampler.sample(torch.tensor([[1.0, -1.0, torch.nan, torch.nan]]))
        self.assertEqual((1, 4, 4), tuple(reads.shape))
        conditional = tracker.input["bqm"]
        self.assertAlmostEqual(1.0 - 3.0 + 3.0, conditional.get_linear("a"), places=6)
        self.assertAlmostEqual(1.0 + 3.0, conditional.get_linear("c"), places=6)

    def test_a_sampler_with_sample_ising_alone(self):
        # An object that offers `sample_ising` and no `sample` is given the scaled and clipped
        # biases as an Ising model, and its keywords are read at `sample_ising`
        class IsingOnly:
            parameters = {"num_reads": []}

            def __init__(self):
                self.calls = []

            def sample_ising(self, h, J, num_reads=1, flip=False):
                self.calls.append((dict(h), dict(J), num_reads, flip))
                sample = [-1 if flip else 1] * len(h)
                return SampleSet.from_samples(
                    ([sample] * num_reads, list(h)), vartype=SPIN, energy=[0.0] * num_reads
                )

        device = IsingOnly()
        self.assertFalse(hasattr(device, "sample"))
        set_weights(self.bm, [-3, 0, 1, 3.0], [-1, 1, 2.0, 0])
        sampler = DimodSampler(self.bm, device, prefactor=2, linear_range=(-1, 5),
                               quadratic_range=(-0.5, 3), sample_kwargs=dict(num_reads=3))
        reads = sampler.sample()
        torch.testing.assert_close(reads, torch.ones(3, 4))
        h, J, num_reads, flip = device.calls[-1]
        self.assertDictEqual(dict(d=-1.0, b=0.0, a=2.0, c=5.0), h)
        self.assertDictEqual(
            {("a", "b"): -0.5, ("a", "c"): 2.0, ("a", "d"): 3.0, ("b", "c"): 0.0},
            {tuple(sorted(edge)): bias for edge, bias in J.items()},
        )
        self.assertEqual((3, False), (num_reads, flip))
        self.assertEqual((2, 2), sampler.num_clipped)

        with self.subTest("A keyword that `sample_ising` names is known; another is refused"):
            torch.testing.assert_close(sampler.sample(flip=True, num_reads=2), -torch.ones(2, 4))
            with self.assertRaisesRegex(TypeError, "IsingOnly accepts no keyword argument 'seed'"):
                sampler.sample(seed=1)

        with self.subTest("Observed spins and explicit biases take the same route"):
            spins = torch.tensor([[1.0, torch.nan, -1.0, torch.nan]])
            torch.testing.assert_close(sampler.sample(spins), torch.tensor([[[1.0, 1, -1, 1]] * 3]))
            self.assertEqual(["b", "c"], list(device.calls[-1][0]))
            out = sampler.sample_biases(torch.zeros(2, 4), torch.zeros(2, 4), num_reads=5)
            self.assertEqual((2, 5, 4), tuple(out.shape))
            self.assertIs(sampler.sample_set.vartype, SPIN)

    def test_hardware_by_composition(self):
        # A model whose graph the hardware graph does not contain is sampled through Ocean's
        # composites: an embedding that maps every node to a chain of qubits, and spin-reversal
        # transforms. Offline, a classical sampler at inverse temperature 1 that accepts only
        # problems on a Zephyr graph stands in for the QPU. Nothing here ran on hardware
        hardware = zephyr_graph(2)
        target = StructureComposite(SimulatedAnnealingSampler(), hardware.nodes, hardware.edges)
        graph = nx.complete_graph(6)
        generator = torch.Generator().manual_seed(0)
        model = GRBM(graph.nodes, graph.edges, hidden_nodes=[4, 5],
                     linear=0.3 * torch.randn(6, generator=generator),
                     quadratic=0.5 * torch.randn(15, generator=generator))
        # Every node as a chain of one or two qubits. The embedding is the one that
        # `minorminer.find_embedding(graph.edges, hardware.edges, random_seed=0)` found, written
        # out so that the test does not rest on a heuristic search
        embedding = {0: [149, 43], 1: [154, 47], 2: [134, 35], 3: [157], 4: [39], 5: [158]}
        self.assertTrue(verify_embedding(embedding, graph, hardware))
        composed = FixedEmbeddingComposite(SpinReversalTransformComposite(target, seed=0), embedding)

        states = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=6)))
        energies = model.energy(states).detach().double()
        probabilities = torch.softmax(-energies, 0)
        exact = float(probabilities @ energies)  # -2.69

        def distance(rows: torch.Tensor) -> float:
            """Total variation distance of the rows from the model's distribution."""
            index = ((rows > 0).long() * 2 ** torch.arange(5, -1, -1)).sum(1)
            counts = torch.bincount(index, minlength=64).double()
            return 0.5 * float((counts / counts.sum() - probabilities).abs().sum())

        def mean_energy(rows: torch.Tensor) -> torch.Tensor:
            return model.energy(rows).detach().mean()

        def sample(chain_strength: float) -> tuple[torch.Tensor, torch.Tensor]:
            sampler = DimodSampler(model, composed, sample_kwargs=dict(
                num_reads=4000, chain_strength=chain_strength, beta_range=[1.0, 1.0],
                num_sweeps=100, seed=0,
            ))
            reads = sampler.sample()
            # per read, the share of its chains whose qubits disagreed
            broken = torch.from_numpy(sampler.sample_set.record.chain_break_fraction > 0)
            self.assertEqual((4000, 6), tuple(reads.shape))
            self.assertEqual((4000,), tuple(broken.shape))
            self.assertTrue(bool((reads.abs() == 1).all()))
            return reads, broken

        with self.subTest("Chains that hold: the reads with intact chains follow the model"):
            # In 20000 reads at this chain strength, 0.05 had a broken chain and the mean energy
            # of the others was -2.68 with standard error 0.01. 4000 reads: 0.02 and a distance
            # of about 0.04 for an exact sample
            reads, broken = sample(2.0)
            self.assertLess(float(broken.float().mean()), 0.1)
            intact = reads[~broken]
            self.assertAlmostEqual(float(mean_energy(intact)), exact, delta=0.1)
            self.assertLess(distance(intact), 0.08)

        with self.subTest("Weak chains break, and the reads with a broken chain are too hot"):
            # In 20000 reads, 0.73 had a broken chain, the mean energy of all reads was -1.99
            # and their distance from the model 0.39; the reads with intact chains had -2.69
            reads, broken = sample(0.25)
            self.assertGreater(float(broken.float().mean()), 0.6)
            self.assertGreater(float(mean_energy(reads)), exact + 0.4)
            self.assertGreater(distance(reads), 0.25)
            self.assertAlmostEqual(float(mean_energy(reads[~broken])), exact, delta=0.2)

        with self.subTest("One embedding serves observed spins, hidden units and explicit biases"):
            sampler = DimodSampler(model, composed, sample_kwargs=dict(
                num_reads=5, chain_strength=2.0, beta_range=[1.0, 1.0], num_sweeps=20,
            ))
            spins = torch.full((3, 6), torch.nan)
            spins[0, 0], spins[1, 1], spins[2, :3] = 1.0, -1.0, 1.0  # three patterns of unknown spins
            conditional = sampler.sample(spins)
            self.assertEqual((3, 5, 6), tuple(conditional.shape))
            self.assertTrue(bool((conditional[2, :, :3] == 1).all()))
            self.assertEqual((4, 5, 6), tuple(sampler.complete(torch.ones(4, 4)).shape))
            explicit = sampler.sample_biases(torch.zeros(2, 6), torch.zeros(2, 15))
            self.assertEqual((2, 5, 6), tuple(explicit.shape))
            # two transforms: the wrapped sampler runs twice, and the reads double
            doubled = sampler.sample(num_spin_reversal_transforms=2)
            self.assertEqual((10, 6), tuple(doubled.shape))
            # the model that is submitted is the model on its own graph: the composite embeds it
            self.assertEqual(set(graph.nodes), set(sampler.to_bqm().variables))
            with self.assertRaisesRegex(TypeError, "accepts no keyword argument 'num_samples'"):
                sampler.sample(num_samples=5)

    def test_unknown_keywords_are_refused(self):
        # A dimod sampler lists the keywords it accepts in `parameters`. One that it does not
        # know used to vanish without a trace, so that `num_samples=100` returned `num_reads`
        # rows: it raises instead, before anything is submitted
        tracker = TrackingComposite(SimulatedAnnealingSampler())
        grbm = GRBM(list("abcd"), [("a", "b"), ("b", "c")], hidden_nodes=["c"])
        sampler = DimodSampler(grbm, tracker, sample_kwargs=dict(num_reads=3))
        observed = torch.tensor([[1.0, -1.0, torch.nan, 1.0]])
        for call in (
            lambda: sampler.sample(num_samples=7),
            lambda: sampler.sample(observed, num_samples=7),
            lambda: sampler.complete(observed[:, [0, 1, 3]], num_samples=7),
            lambda: sampler.sample_biases(torch.zeros(2, 4), torch.zeros(2, 2), num_samples=7),
        ):
            with self.assertRaisesRegex(
                TypeError,
                r"accepts no keyword argument 'num_samples'\. The number of rows that a dimod "
                r"sampler returns is its number of reads, `num_reads`\. It accepts: .*num_sweeps",
            ):
                call()
        self.assertEqual([], tracker.inputs)

        with self.subTest("A misspelt keyword, at construction and in a call"):
            with self.assertRaisesRegex(
                TypeError,
                r"TrackingComposite accepts no keyword argument 'num_sweep'\. It accepts: .*"
                r"num_reads, num_sweeps,",
            ):
                DimodSampler(grbm, tracker, sample_kwargs=dict(num_sweep=5))
            with self.assertRaisesRegex(TypeError, "no keyword argument 'answer_mode', 'label'"):
                sampler.sample(answer_mode="raw", num_reads=2, label="run")

        with self.subTest("A keyword added to `sample_kwargs` after construction"):
            sampler.sample_kwargs["chain_strength"] = 2.0
            with self.assertRaisesRegex(TypeError, "'chain_strength'"):
                sampler.sample()
            del sampler.sample_kwargs["chain_strength"]
            self.assertEqual((3, 4), tuple(sampler.sample().shape))

        with self.subTest("A sampler that accepts no keyword"):
            with self.assertRaisesRegex(
                TypeError, r"ExactSolver accepts no keyword argument 'num_reads'\. It accepts: none"
            ):
                DimodSampler(grbm, ExactSolver()).sample(num_reads=3)

        with self.subTest("A keyword that the signature of `sample` names is known"):
            # The spin-reversal composite takes the number of its transforms as a keyword of
            # `sample`, which its `parameters` need not list (dwave-preprocessing 0.6 does not),
            # and runs the sampler it wraps once per transform
            composite = SpinReversalTransformComposite(SimulatedAnnealingSampler())
            sampler = DimodSampler(grbm, composite, sample_kwargs=dict(num_reads=3))
            reads = sampler.sample(num_spin_reversal_transforms=2)
            self.assertEqual((6, 4), tuple(reads.shape))
            # and when a composite around it passes the keyword on, as the embedding one does
            sampler = DimodSampler(grbm, TrackingComposite(composite),
                                   sample_kwargs=dict(num_reads=3))
            reads = sampler.sample(num_spin_reversal_transforms=2)
            self.assertEqual((6, 4), tuple(reads.shape))
            with self.assertRaisesRegex(TypeError, "accepts no keyword argument 'num_samples'"):
                sampler.sample(num_samples=2)

        with self.subTest("An object that does not list its keywords is not checked"):
            class Recorder:
                def sample(self, bqm, **kwargs):
                    self.kwargs = kwargs
                    return SampleSet.from_samples(
                        ([[1] * bqm.num_variables], list(bqm.variables)), vartype=SPIN, energy=[0]
                    )

            recorder = Recorder()
            DimodSampler(grbm, recorder, sample_kwargs=dict(anything=1)).sample(num_samples=7)
            self.assertDictEqual(dict(anything=1, num_samples=7), recorder.kwargs)

    def test_batches_without_rows(self):
        # No row, no submission: the result has no row either
        tracker = TrackingComposite(SimulatedAnnealingSampler())
        sampler = DimodSampler(self.bm, tracker, sample_kwargs=dict(num_reads=3))
        self.assertEqual((0, 3, 4), tuple(sampler.sample(torch.empty(0, 4)).shape))
        self.assertEqual((2, 0, 3, 4), tuple(sampler.sample(torch.empty(2, 0, 4)).shape))
        spins = sampler.sample_biases(torch.empty(0, 4), torch.empty(0, 4), num_reads=5)
        self.assertEqual((0, 5, 4), tuple(spins.shape))
        self.assertEqual([], tracker.inputs)

        with self.subTest("A graph without edges"):
            sampler = DimodSampler(GraphIndex("ab", []), ExactSolver())
            spins = sampler.sample_biases(torch.zeros(3, 2), torch.zeros(3, 0))
            self.assertEqual((3, 4, 2), tuple(spins.shape))

    def test_sample_conditional_bqm(self):
        with self.subTest("Conditional sampling clips linear biases of free variables."):
            set_weights(self.bm, [100.0, -100.0, 2.0, -2.0], [0.0] * 4)
            tracker = TrackingComposite(SteepestDescentSampler())
            sampler = DimodSampler(self.bm, tracker, linear_range=[-1, 1])
            # Keep d and b free; clamp a and c.
            sampler.sample(torch.tensor([[float("nan"), float("nan"), 1.0, -1.0]]))
            bqm = tracker.input["bqm"]
            self.assertSetEqual({"d", "b"}, set(bqm.variables))
            self.assertEqual(bqm.get_linear("d"), 1.0)
            self.assertEqual(bqm.get_linear("b"), -1.0)

        with self.subTest("Conditional sampling clips linear biases after conditioning."):
            # Edge order is (a,b), (a,c), (a,d), (b,c); fixing a=+1 adds J_ab = 10 to b's bias.
            set_weights(self.bm, [0.0] * 4, [10.0, 0.0, 0.0, 0.0])
            tracker = TrackingComposite(SteepestDescentSampler())
            sampler = DimodSampler(self.bm, tracker, linear_range=[-1, 1])
            # Node order is d, b, a, c. Fix a=+1. Variables b, c, d remain free.
            sampler.sample(torch.tensor([[float("nan"), float("nan"), 1.0, float("nan")]]))
            bqm = tracker.input["bqm"]
            self.assertEqual(bqm.get_linear("b"), 1.0)
            self.assertSetEqual({("b", "c")}, {tuple(sorted(e)) for e in bqm.quadratic})

        with self.subTest("Conditional biases are scaled by the prefactor and couplings kept."):
            set_weights(self.bm, [0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 6.0])
            tracker = TrackingComposite(SteepestDescentSampler())
            sampler = DimodSampler(self.bm, tracker, prefactor=0.5, quadratic_range=[-2, 2])
            # Fix a=+1, d=-1; b and c are free: h_b = 1 + J_ab = 2, h_c = 3 + J_ac = 5
            sampler.sample(torch.tensor([[-1.0, float("nan"), 1.0, float("nan")]]))
            bqm = tracker.input["bqm"]
            self.assertAlmostEqual(bqm.get_linear("b"), 0.5 * 2.0)
            self.assertAlmostEqual(bqm.get_linear("c"), 0.5 * 5.0)
            self.assertAlmostEqual(bqm.get_quadratic("b", "c"), 2.0)  # 0.5 * 6 clipped to 2

    def test_sample_conditional_distribution(self):
        # The conditional samples must follow the model's conditional distribution: with a
        # prefactor p, those of a device at the inverse temperature 1 / p that p stands for
        set_weights(self.bm, [0.3, -0.2, 0.5, 0.1], [0.8, -0.6, 0.4, -0.9])
        spins = torch.tensor([[1.0, float("nan"), -1.0, float("nan")]])
        # Exact conditional means from the full model by enumeration
        states = torch.tensor([[1.0, b, -1.0, c] for b in (-1.0, 1.0) for c in (-1.0, 1.0)])
        weights = torch.softmax(-self.bm(states), 0)
        for prefactor in (1.0, 0.25):
            sampler = DimodSampler(self.bm, ExactSolver(), prefactor=prefactor)
            sampler.sample(spins)
            sample_set = sampler.sample_set
            energies = torch.tensor(sample_set.record.energy.copy()) / prefactor
            probabilities = torch.softmax(-energies, 0).float()
            variables = list(sample_set.variables)
            means = torch.tensor(sample_set.record.sample.copy(), dtype=torch.float32).T @ probabilities
            expected = {node: (weights @ states[:, self.bm.node_to_idx[node]]).item() for node in variables}
            for node, mean in zip(variables, means.tolist()):
                self.assertAlmostEqual(expected[node], mean, places=5, msg=prefactor)

    def test_sample_conditional_inconsistent_reads(self):
        class InconsistentReadSampler:
            def __init__(self):
                self.calls = 0

            def sample(self, bqm, **kwargs):
                self.calls += 1
                num_reads = 5 if self.calls == 1 else 3
                samples = [{v: 1 for v in bqm.variables} for _ in range(num_reads)]
                return SampleSet.from_samples(samples, vartype=SPIN, energy=[0.0] * num_reads)

        sampler = DimodSampler(self.bm, InconsistentReadSampler())
        spins = torch.tensor([
            [1.0, float("nan"), -1.0, float("nan")],
            [float("nan"), -1.0, float("nan"), 1.0],
        ])
        with self.assertRaisesRegex(ValueError, "Expected all samples to have shape"):
            sampler.sample(spins)

    def test_sample_biases(self):
        graph = GraphIndex(self.nodes, self.edges)
        tracker = TrackingComposite(SteepestDescentSampler())
        sampler = DimodSampler(graph, tracker, prefactor=2.0, linear_range=(-1, 5),
                               quadratic_range=(-0.5, 3), sample_kwargs=dict(num_reads=3))
        linear = torch.tensor([[-3.0, 0.0, 1.0, 3.0], [1.0, 1.0, 1.0, 1.0]])
        quadratic = torch.tensor([[-1.0, 1.0, 2.0, 0.0], [0.5, 0.5, 0.5, 0.5]])

        spins = sampler.sample_biases(linear, quadratic)
        self.assertEqual((2, 3, 4), tuple(spins.shape))
        self.assertTrue(torch.all(spins.abs() == 1))
        self.assertIsInstance(sampler.sample_set, SampleSet)

        with self.subTest("Every model is submitted scaled by the prefactor and clipped"):
            self.assertEqual(2, len(tracker.inputs))
            first, last = tracker.inputs[0]["bqm"], tracker.input["bqm"]
            self.assertListEqual(list("dbac"), list(first.variables))
            torch.testing.assert_close(linear_of(first, graph), torch.tensor([-1.0, 0.0, 2.0, 5.0]))
            torch.testing.assert_close(quadratic_of(first, graph), torch.tensor([-0.5, 2.0, 3.0, 0.0]))
            torch.testing.assert_close(linear_of(last, graph), torch.full((4,), 2.0))
            torch.testing.assert_close(quadratic_of(last, graph), torch.ones(4))

        with self.subTest("Unbatched biases give (num_reads, n_nodes)"):
            self.assertEqual((3, 4), tuple(sampler.sample_biases(linear[0], quadratic[0]).shape))

        with self.subTest("Aggregated sample sets are expanded"):
            class AggregatingSampler:
                def sample(self, bqm, **kwargs):
                    return SampleSet.from_samples(
                        ([[1, 1, 1, 1], [-1, -1, -1, -1]], list(bqm.variables)), vartype=SPIN,
                        energy=[0, 0], num_occurrences=[3, 1],
                    )

            spins = DimodSampler(graph, AggregatingSampler()).sample_biases(linear, quadratic)
            self.assertEqual((2, 4, 4), tuple(spins.shape))
            self.assertTrue(torch.all((spins[:, :, 0] == 1).sum(1) == 3))

        with self.subTest("Inconsistent numbers of reads are rejected"):
            class InconsistentReadSampler:
                def __init__(self):
                    self.calls = 0

                def sample(self, bqm, **kwargs):
                    self.calls += 1
                    num_reads = 5 if self.calls == 1 else 3
                    return SampleSet.from_samples(
                        ([[1] * 4] * num_reads, list(bqm.variables)), vartype=SPIN,
                        energy=[0.0] * num_reads
                    )

            with self.assertRaisesRegex(ValueError, "Expected all samples to have shape"):
                DimodSampler(graph, InconsistentReadSampler()).sample_biases(linear, quadratic)

        with self.subTest("A graph-bound sampler has no parameters to sample"):
            with self.assertRaisesRegex(TypeError, "GraphRestrictedBoltzmannMachine"):
                sampler.sample()
            with self.assertRaisesRegex(TypeError, "GraphRestrictedBoltzmannMachine"):
                sampler.to_bqm()

        with self.subTest("A model-bound sampler samples other biases on its graph"):
            sampler = DimodSampler(self.bm, IdentitySampler(),
                                   sample_kwargs=dict(initial_states=([[1, 1, 1, 1]], "dbac")))
            self.assertEqual((2, 1, 4), tuple(sampler.sample_biases(linear, quadratic).shape))

    def test_sample_kwargs_of_a_call(self):
        # Keyword arguments of a sampling call go to the dimod sampler for that call and take
        # precedence over the ones given at construction, which are left as they were
        grbm = GRBM(list("abcd"), [("a", "b"), ("b", "c")], hidden_nodes=["c"])
        tracker = TrackingComposite(SimulatedAnnealingSampler())
        sampler = DimodSampler(grbm, tracker, sample_kwargs=dict(num_reads=3, num_sweeps=5))
        self.assertEqual((3, 4), tuple(sampler.sample().shape))
        self.assertEqual((7, 4), tuple(sampler.sample(num_reads=7).shape))
        self.assertEqual(7, tracker.input["num_reads"])
        self.assertEqual(5, tracker.input["num_sweeps"])
        self.assertDictEqual(dict(num_reads=3, num_sweeps=5), sampler.sample_kwargs)
        self.assertEqual((3, 4), tuple(sampler.sample().shape))
        with self.subTest("Conditional sampling, and completing observations"):
            observed = torch.tensor([[1.0, -1.0, torch.nan, 1.0], [-1.0, -1.0, torch.nan, -1.0]])
            self.assertEqual((2, 2, 4), tuple(sampler.sample(observed, num_reads=2).shape))
            self.assertEqual((2, 4, 4), tuple(sampler.complete(observed[:, [0, 1, 3]], num_reads=4).shape))
            fully = torch.ones(1, 4)  # nothing to sample: the reads are copies of the row
            self.assertEqual((1, 6, 4), tuple(sampler.sample(fully, num_reads=6).shape))
        with self.subTest("Explicit biases"):
            spins = sampler.sample_biases(torch.ones(2, 4), torch.ones(2, 2), num_reads=5)
            self.assertEqual((2, 5, 4), tuple(spins.shape))
        with self.subTest("Calling the sampler is `sample`, keywords included"):
            self.assertEqual((3, 4), tuple(sampler().shape))
            self.assertEqual((7, 4), tuple(sampler(num_reads=7).shape))
            self.assertEqual(7, tracker.input["num_reads"])
            self.assertEqual((2, 2, 4), tuple(sampler(observed, num_reads=2).shape))
            with self.assertRaisesRegex(TypeError, "accepts no keyword argument 'sweeps'"):
                sampler(observed, sweeps=5)

    def test_sample_set(self):
        grbm = GRBM(list("abcd"), [("a", "b")])
        initial_states = [[1, 1, 1, 1],
                          [1, 1, 1, 1],
                          [-1, -1, 1, -1]]
        sampler = DimodSampler(grbm, IdentitySampler(),
                               sample_kwargs=dict(initial_states=(initial_states, "abcd")))
        with self.subTest("Accessing `sample_set` field before sampling should raise an error."):
            with self.assertRaisesRegex(RuntimeError, "no samples found"):
                sampler.sample_set

        sampler.sample()
        with self.subTest("The `sample_set` attribute should be of type `dimod.SampleSet`."):
            self.assertTrue(isinstance(sampler.sample_set, SampleSet))

    def test_device(self):
        sampler = DimodSampler(self.bm, IdentitySampler()).to("meta")
        self.assertEqual("meta", sampler.model.linear.device.type)

    def test_reads_have_the_dtype_of_the_biases(self):
        # A model in double precision gets its reads in double precision, so that they enter
        # its objective as they are
        model = GRBM(self.nodes, self.edges, hidden_nodes=["d"]).double()
        sampler = DimodSampler(model, ExactSolver())
        reads = sampler.sample()
        self.assertEqual(torch.float64, reads.dtype)
        completed = sampler.complete(torch.ones(2, 3, dtype=torch.float64))
        self.assertEqual(torch.float64, completed.dtype)
        model.quasi_objective(data=completed, samples=reads).backward()
        self.assertEqual(torch.float64, model.linear.grad.dtype)

        graph = GraphIndex(self.nodes, self.edges)
        sampler = DimodSampler(graph, ExactSolver())
        for dtype in (torch.float32, torch.float64):
            biased = sampler.sample_biases(
                torch.zeros(2, 4, dtype=dtype), torch.zeros(2, 4, dtype=dtype)
            )
            self.assertEqual(dtype, biased.dtype)
            self.assertEqual((2, 16, 4), tuple(biased.shape))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda(self):
        sampler = DimodSampler(self.bm, SimulatedAnnealingSampler(),
                               sample_kwargs=dict(num_reads=3)).cuda()
        spins = sampler.sample()
        self.assertTrue(spins.is_cuda)
        self.assertEqual((3, 4), tuple(spins.shape))
        partial = torch.tensor([[1.0, float("nan"), -1.0, float("nan")]])
        conditional = sampler.sample(partial)
        self.assertTrue(conditional.is_cuda)
        self.assertEqual((1, 3, 4), tuple(conditional.shape))
        self.assertTrue(torch.all(conditional[0, :, [0, 2]].cpu() == torch.tensor([1.0, -1.0])))


if __name__ == "__main__":
    unittest.main()
