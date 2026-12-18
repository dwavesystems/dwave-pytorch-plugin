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

import math
import unittest
import unittest.mock

import networkx as nx
import numpy as np
import torch
from dimod import ExactSolver
from dwave.graphs import zephyr_four_color, zephyr_graph
from parameterized import parameterized

from dwave.plugins.torch import functional
from dwave.plugins.torch.models.boltzmann_machine import GraphRestrictedBoltzmannMachine as GRBM
from dwave.plugins.torch.samplers.block_spin_sampler import BlockSampler
from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.samplers import sampleset_to_tensor, tempering_ladder
from tests.helper_functions import (RecordedBernoulli, constant_randspin, exact_update_probabilities,
                                    model_to_bqm, replay_sweep, set_weights)


def total_variation(model: GRBM, samples: torch.Tensor, beta: float = 1.0) -> float:
    """Total variation distance between the empirical distribution of ``samples`` and the exact
    Boltzmann distribution of ``model`` at the inverse temperature ``beta``."""
    exact = ExactSolver().sample(model_to_bqm(model))
    states = sampleset_to_tensor(model.nodes, exact)
    energies = torch.tensor(np.ascontiguousarray(exact.record.energy), dtype=torch.float32)
    p_exact = torch.softmax(-beta * energies, 0)
    weights = 2 ** torch.arange(model.n_nodes, dtype=torch.float32)
    keys = ((samples + 1) / 2 @ weights).long()
    exact_keys = ((states + 1) / 2 @ weights).long()
    counts = torch.bincount(keys, minlength=2**model.n_nodes).float() / samples.shape[0]
    return 0.5 * (counts[exact_keys] - p_exact).abs().sum().item()


def five_cycle_with_chord() -> GRBM:
    nodes = list("abcde")
    edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("e", "a"), ("a", "c")]
    return GRBM(
        nodes, edges,
        linear=dict(zip(nodes, [0.3, -0.2, 0.5, 0.1, -0.4])),
        quadratic=dict(zip(edges, [0.8, -0.6, 0.4, -0.9, 0.5, -0.3])),
    )


# Four spin configurations of the five-node model above, used as sweep inputs
SPINS = torch.tensor([[1.0, -1.0, 1.0, 1.0, -1.0],
                      [-1.0, -1.0, 1.0, -1.0, 1.0],
                      [1.0, 1.0, -1.0, -1.0, -1.0],
                      [-1.0, 1.0, 1.0, 1.0, 1.0]])


class TestBlockSampler(unittest.TestCase):
    ZEPHYR = zephyr_graph(1, coordinates=True)
    GRBM_ZEPHYR = GRBM(ZEPHYR.nodes, ZEPHYR.edges)
    CRAYON_ZEPHYR = zephyr_four_color

    BIPARTITE = nx.complete_bipartite_graph(5, 3)
    GRBM_BIPARTITE = GRBM(BIPARTITE.nodes, BIPARTITE.edges)
    def CRAYON_BIPARTITE(b): return b < 5

    GRBM_SINGLE = GRBM([0], [])
    def CRAYON_SINGLE(s): return 0

    GRBM_CRAYON_TEST_CASES = [(GRBM_ZEPHYR, CRAYON_ZEPHYR),
                              (GRBM_BIPARTITE, CRAYON_BIPARTITE),
                              (GRBM_SINGLE, CRAYON_SINGLE)]

    def setUp(self) -> None:
        self.crayon_veqa = lambda v: v == "a"

    # ------------------------------------------------------------------ construction ------------

    @parameterized.expand(GRBM_CRAYON_TEST_CASES)
    def test_partition(self, grbm: GRBM, crayon):
        bss = BlockSampler(grbm, crayon, 10)
        # Check every block is indeed coloured correctly
        for block in bss.partition:
            self.assertEqual(1, len({crayon(grbm.nodes[bidx]) for bidx in block.tolist()}))
        # Check every node has been included exactly once
        indices = [idx for block in bss.partition for idx in block.tolist()]
        self.assertEqual(len(indices), len(set(indices)))
        self.assertSetEqual(set(indices), set(range(grbm.n_nodes)))
        # Blocks are ordered by colour
        colours = [crayon(grbm.nodes[block[0].item()]) for block in bss.partition]
        self.assertListEqual(colours, sorted(colours))

    @parameterized.expand(GRBM_CRAYON_TEST_CASES)
    def test_automatic_colouring(self, grbm: GRBM, crayon):
        bss = BlockSampler(grbm, None, 3)
        colour = torch.empty(grbm.n_nodes, dtype=torch.long)
        for k, block in enumerate(bss.partition):
            colour[block] = k
        self.assertTrue(torch.all(colour[grbm.edge_idx_i] != colour[grbm.edge_idx_j]))
        self.assertEqual((3, grbm.n_nodes), tuple(bss.sample().shape))

    def test_invalid_crayon(self):
        grbm = GRBM([0, 1], [(0, 1)])
        def crayon(n): return 1
        self.assertRaisesRegex(ValueError, "not a valid colouring", BlockSampler, grbm, crayon, 10)

    def test_bipartite_colouring(self):
        # A restricted Boltzmann machine is sampled by colouring its two layers: the visible units
        # form the first block and the hidden units the second
        visible, hidden = ["v1", "v2", "v3"], ["h1", "h2"]
        grbm = GRBM(visible + hidden, [(v, h) for v in visible for h in hidden], hidden_nodes=hidden)
        sampler = BlockSampler(grbm, colouring=lambda node: node in hidden, num_chains=3)
        self.assertEqual(2, len(sampler.partition))
        self.assertListEqual(sampler.partition[0].tolist(), grbm.visible_idx.tolist())
        self.assertListEqual(sampler.partition[1].tolist(), grbm.hidden_idx.tolist())

        with self.subTest("An edge within a layer is not a valid two-colouring"):
            grbm = GRBM(["v1", "v2", "h1"], [("v1", "h1"), ("v1", "v2")], hidden_nodes=["h1"])
            with self.assertRaisesRegex(ValueError, r"not a valid colouring.*\('v1', 'v2'\)"):
                BlockSampler(grbm, colouring=lambda node: node == "h1")

    def test_invalid_proposal(self):
        grbm = GRBM([0, 1], [(0, 1)])
        def crayon(n): return n
        self.assertRaisesRegex(ValueError, "Proposal acceptance criterion should be one of",
                               BlockSampler, grbm, crayon, 10, 1.0, "abc")

    @parameterized.expand(GRBM_CRAYON_TEST_CASES)
    def test_invalid_num_chains(self, grbm, crayon):
        self.assertRaisesRegex(ValueError, "should be a positive integer", BlockSampler, grbm, crayon, 0)

    def test_beta_is_one_inverse_temperature(self):
        grbm = GRBM([0, 1], [(0, 1)])
        self.assertEqual(1.0, BlockSampler(grbm).beta)
        # One real number. Zero is an inverse temperature; an integer, a NumPy scalar and a
        # tensor or an array without dimensions are numbers
        for beta, expected in ((0, 0.0), (0.5, 0.5), (2, 2.0), (np.float32(0.25), 0.25),
                               (torch.tensor(1.5), 1.5), (np.array(3.0), 3.0)):
            sampler = BlockSampler(grbm, beta=beta)
            self.assertIs(float, type(sampler.beta))
            self.assertEqual(expected, sampler.beta)
        # A negative inverse temperature samples the model with the signs of its biases
        # reversed; NaN and infinity reach the draws as invalid probabilities
        for bad in (-1.0, math.nan, math.inf, -math.inf, torch.tensor(-0.5)):
            with self.assertRaisesRegex(ValueError, "`beta` should be a finite inverse temp"):
                BlockSampler(grbm, beta=bad)

    def test_several_inverse_temperatures_are_refused(self):
        # A list of inverse temperatures was once the sweeps of one call, and a ladder passed
        # for it was annealed without a word. A block sampler has one inverse temperature: a
        # list, a tuple, a tensor or an array of several values and a ladder raise, and the
        # message names the sampler that a ladder belongs to
        grbm = GRBM([0, 1], [(0, 1)])
        message = ("`beta` should be one real number.* A BlockSampler samples at one inverse "
                   "temperature; a ladder of several belongs to ParallelTemperingSampler")
        for bad in ([0.5, 1.0], (1.0, 1.0), [1.0] * 100, torch.tensor([0.0, 0.5, 1.0]),
                    np.linspace(0.0, 1.0, 5), tempering_ladder(), tempering_ladder(12, 2),
                    range(3)):
            with self.assertRaisesRegex(TypeError, message):
                BlockSampler(grbm, beta=bad)
        with self.subTest("One value in a list, a tuple or a tensor with a dimension is no number"):
            for bad in ([1.0], (1.0,), torch.ones(1), np.ones(1)):
                with self.assertRaisesRegex(TypeError, message):
                    BlockSampler(grbm, beta=bad)
        with self.subTest("Nor is anything else that is not a real number"):
            for bad in ("1.0", None, 1 + 2j, {1.0}):
                with self.assertRaisesRegex(TypeError, "`beta` should be one real number"):
                    BlockSampler(grbm, beta=bad)
        with self.subTest("The message says what was given"):
            with self.assertRaisesRegex(TypeError, "got a Tensor of 36 values"):
                BlockSampler(grbm, beta=tempering_ladder())
            with self.assertRaisesRegex(TypeError, "got a list of 100 values"):
                BlockSampler(grbm, beta=[1.0] * 100)
            with self.assertRaisesRegex(TypeError, "got a NoneType"):
                BlockSampler(grbm, beta=None)
        with self.subTest("In the position of the number, too"):
            with self.assertRaisesRegex(TypeError, message):
                BlockSampler(grbm, None, 1, [1.0])
        with self.subTest("The earlier keywords are unknown"):
            for keyword in ("betas", "schedule"):
                with self.assertRaisesRegex(TypeError, f"unexpected keyword argument '{keyword}'"):
                    BlockSampler(grbm, **{keyword: [1.0]})

    def test_counts_are_positive_integers(self):
        grbm = GRBM([0, 1], [(0, 1)])
        for bad in (0, -3, 2.0, "2", None):
            with self.assertRaisesRegex(ValueError, "`num_chains` should be a positive integer"):
                BlockSampler(grbm, num_chains=bad)
        sampler = BlockSampler(grbm, num_chains=2)
        spins = torch.tensor([[1.0, torch.nan]])
        for bad in (0, 2.0, "2"):
            with self.assertRaisesRegex(ValueError, "`num_samples` should be a positive integer"):
                sampler.sample(spins, num_samples=bad, sweeps=1)
            with self.assertRaisesRegex(ValueError, "`num_samples` should be a positive integer"):
                sampler.sample_biases(grbm.linear, grbm.quadratic, num_samples=bad, sweeps=1)
            with self.assertRaisesRegex(ValueError, "`sweeps` should be a positive integer"):
                sampler.sample(spins, sweeps=bad)
            with self.assertRaisesRegex(ValueError, "`sweeps` should be a positive integer"):
                sampler.sample_biases(grbm.linear, grbm.quadratic, sweeps=bad)

    def test_requires_model(self):
        self.assertRaisesRegex(TypeError, "GraphRestrictedBoltzmannMachine", BlockSampler, torch.nn.Linear(2, 2))

    def test_prepare_initial_states(self):
        grbm = GRBM([0, 1, 2], [(0, 1)])
        def crayon(n): return n
        bss = BlockSampler(grbm, crayon, 1)

        with self.subTest("Nonspin initial states."):
            self.assertRaisesRegex(ValueError, r"initial_states must hold only -1 and \+1",
                                   bss._prepare_initial_states,
                                   initial_states=torch.tensor([[0.0, 1.0, -1.0]]), num_chains=1)

        with self.subTest("Testing initial states with incorrect shape."):
            self.assertRaisesRegex(ValueError, "initial_states must have one column for each of the 3",
                                   bss._prepare_initial_states,
                                   num_chains=10, initial_states=torch.tensor([[-1.0, 1, 1, 1, -1]]))
            self.assertRaisesRegex(ValueError, r"one row per chain, \(num_chains, n_nodes\) = \(10, 3\)",
                                   bss._prepare_initial_states,
                                   num_chains=10, initial_states=torch.ones(1, 3))
            self.assertRaisesRegex(ValueError, "initial_states must have 2 dimensions",
                                   bss._prepare_initial_states,
                                   num_chains=1, initial_states=torch.ones(3))

    def test_initial_states_are_checked(self):
        # Initial states are spins: a floating-point tensor of -1 and +1 with one row per chain.
        # Integers, booleans and bits raise a named error instead of being converted
        grbm = GRBM(list("abcd"), [("a", "b"), ("b", "c"), ("c", "d")])
        for initial_states, error, message in (
            (torch.tensor([[1, -1, 1, 1]]), ValueError, "must have a floating dtype, got torch.int64"),
            (torch.tensor([[True, True, False, True]]), ValueError, "must have a floating dtype"),
            (torch.tensor([[0.0, 1.0, 1.0, 0.0]]), ValueError, "must hold .* these are bits"),
            (torch.tensor([[1.0, math.nan, 1.0, 1.0]]), ValueError, r"must hold only -1 and \+1"),
            (torch.ones(1, 3), ValueError, "must have one column for each of the 4 variables"),
            (torch.ones(2, 4), ValueError, "must hold one row per chain"),
            ([[1.0, -1.0, 1.0, 1.0]], TypeError, "must be a torch.Tensor, got list"),
        ):
            with self.assertRaisesRegex(error, "initial_states " + message):
                BlockSampler(grbm, num_chains=1, initial_states=initial_states)

        with self.subTest("Another floating dtype is converted to the dtype of the biases"):
            start = torch.tensor([[1.0, -1.0, 1.0, 1.0]], dtype=torch.float64)
            sampler = BlockSampler(grbm, num_chains=1, initial_states=start)
            self.assertEqual(torch.float32, sampler.state.dtype)
            torch.testing.assert_close(sampler.state, start.float())
            double = GRBM(grbm.nodes, grbm.edges).double()
            sampler = BlockSampler(double, num_chains=1, initial_states=start.float())
            self.assertEqual(torch.float64, sampler.state.dtype)
            torch.testing.assert_close(sampler.state, start)

    def test_initial_states_respected(self):
        grbm = GRBM(list("ab"), [["a", "b"]])
        initial_states = torch.tensor([[-1.0, 1], [1, 1], [-1, -1], [1, 1], [-1, 1], [-1, 1], [1, 1]])
        bss = BlockSampler(grbm, self.crayon_veqa, len(initial_states), 1.0, "Metropolis",
                           initial_states, 2)
        self.assertListEqual(bss.state.tolist(), initial_states.tolist())
        self.assertEqual(torch.float32, bss.state.dtype)
        self.assertEqual(7, bss.num_chains)

    def test_initial_states_are_copied(self):
        # The chains are updated in place: they are a copy of the initial states, whatever the
        # floating dtype of those, so that sampling leaves the caller's tensor (a batch of data,
        # or the start of a second sampler) as it was
        grbm = GRBM(list("abcd"), [("a", "b"), ("b", "c"), ("c", "d")])
        for dtype in (torch.float32, torch.float64):
            initial_states = torch.ones(50, 4, dtype=dtype)
            sampler = BlockSampler(grbm, num_chains=50, initial_states=initial_states, seed=0)
            sampler.sample()
            self.assertTrue(torch.equal(initial_states, torch.ones(50, 4, dtype=dtype)), dtype)
            self.assertFalse(torch.equal(sampler.state, torch.ones(50, 4)), dtype)

    def test_properties(self):
        grbm = GRBM(list("ab"), [["a", "b"]])
        bss = BlockSampler(grbm, self.crayon_veqa, 3, 0.5, "metropolis", seed=7)
        self.assertEqual(0.5, bss.beta)
        self.assertFalse(hasattr(bss, "betas"))
        self.assertEqual("Metropolis", bss.proposal_acceptance_criteria)
        self.assertEqual(7, bss.seed)
        self.assertIs(grbm, bss.model)
        self.assertIs(grbm, next(bss.children()))

    # ------------------------------------------------------------------ updates -----------------
    # The updates are tested exactly: the Bernoulli draws are replaced by a threshold rule and the
    # probabilities the updates draw with are compared with the ones computed from the energies.

    def test_gibbs_sweeps_are_the_one_sweep_of_the_package(self):
        # A Gibbs sweep of the persistent chains, of rows with observed spins and of explicit
        # biases is functional.block_gibbs_sweep_, called once per sweep on the sampler's blocks
        # with the sampler's generator: the class holds no second loop over blocks
        model = five_cycle_with_chord()
        sampler = BlockSampler(model, num_chains=3, beta=0.5, seed=0)
        spins = torch.tensor([[1.0, torch.nan, torch.nan, -1.0, torch.nan]])
        linear, quadratic = torch.zeros(2, 5), torch.ones(2, 6)
        real = functional.block_gibbs_sweep_
        with unittest.mock.patch.object(functional, "block_gibbs_sweep_", wraps=real) as sweep:
            sampler.sample(sweeps=3)
            self.assertEqual(3, sweep.call_count)
            for call in sweep.call_args_list:  # at the sampler's inverse temperature
                self.assertEqual(0.5, call.args[4])
                self.assertIs(sampler.state, call.args[0])
                self.assertIsNone(call.kwargs["fixed"])
                self.assertIs(sampler.generator(), call.kwargs["generator"])
                for block, expected in zip(call.args[1], sampler.partition, strict=True):
                    self.assertTrue(torch.equal(block, expected))
            sweep.reset_mock()

            sampler.sample()  # left out, `sweeps` is one
            self.assertEqual(1, sweep.call_count)
            sweep.reset_mock()

            sampler.sample(spins, num_samples=4, sweeps=7)
            self.assertEqual(7, sweep.call_count)
            for call in sweep.call_args_list:  # at the same inverse temperature, observed spins held
                self.assertEqual(0.5, call.args[4])
                self.assertTrue(torch.equal(call.kwargs["fixed"], ~spins.isnan().expand(4, 5)))
            sweep.reset_mock()

            sampler.sample_biases(linear, quadratic, num_samples=4, sweeps=5)
            self.assertEqual(5, sweep.call_count)
            self.assertEqual({0.5}, {call.args[4] for call in sweep.call_args_list})
            self.assertEqual((2, 4, 5), tuple(sweep.call_args.args[0].shape))
            sweep.reset_mock()

            # the Metropolis rule is the block sampler's own
            BlockSampler(model, proposal_acceptance_criteria="Metropolis", seed=0).sample()
            self.assertEqual(0, sweep.call_count)

    def test_metropolis_update(self):
        grbm = GRBM(list("ab"), [["a", "b"]])
        bss = BlockSampler(grbm, self.crayon_veqa, 4, 1.0, "Metropolis")
        block = bss.partition[1]  # node a
        spins = torch.tensor([[1.0, 1.0], [-1.0, 1.0], [1.0, 1.0], [-1.0, 1.0]])
        field = torch.tensor([[1.2], [1.2], [-0.5], [-0.5]])
        with RecordedBernoulli() as bernoulli:
            bss._metropolis_update(0.5, block, field, spins)

        with self.subTest("A flip is accepted with probability min(1, exp(-beta * delta energy))"):
            delta_energy = -2 * torch.tensor([[1.0], [-1.0], [1.0], [-1.0]]) * field
            torch.testing.assert_close(
                bernoulli.probabilities[0], torch.exp(-0.5 * delta_energy).clamp(max=1.0)
            )

        with self.subTest("Accepted proposals flip the spins and only the block changes"):
            # Rows: energy lowered (flip), raised with p = exp(-1.2) (kept), raised with
            # p = exp(-0.5) (flip), lowered (flip)
            torch.testing.assert_close(spins[:, block], torch.tensor([[-1.0], [-1.0], [-1.0], [1.0]]))
            self.assertTrue(torch.all(spins[:, bss.partition[0]] == 1))

    def test_metropolis_update_oscillates(self):
        # At zero inverse temperature every proposal is accepted
        grbm = GRBM(list("ab"), [["a", "b"]])
        sample_size = 100
        bss = BlockSampler(grbm, self.crayon_veqa, sample_size, 1.0, "Metropolis")
        bss.state[:] = 1
        zero_effective_field = torch.zeros((sample_size, 1))
        bss._metropolis_update(0.0, bss.partition[0], zero_effective_field, bss.state)
        self.assertTrue((bss.state[:, 1] == -1).all())
        bss._metropolis_update(0.0, bss.partition[1], zero_effective_field, bss.state)
        self.assertTrue((bss.state == -1).all())

    @parameterized.expand(["Gibbs", "Metropolis"])
    def test_step_uses_exact_conditional_probabilities(self, criterion):
        # Every block update draws with the exact conditional (Gibbs) or acceptance (Metropolis)
        # probabilities of the state at that point of the sweep, here computed from the energies
        model = five_cycle_with_chord()
        sampler = BlockSampler(model, None, 1, 1.0, criterion)
        linear, quadratic = model.linear.detach(), model.quadratic.detach()
        coupling = model.quadratic_matrix(model.quadratic).detach()

        spins = SPINS.clone()
        with RecordedBernoulli() as bernoulli:
            sampler._step(0.7, spins, linear, coupling)
        self.assertEqual(len(sampler.partition), len(bernoulli.probabilities))
        expected = replay_sweep(model, SPINS, linear, quadratic, sampler.partition, 0.7, criterion,
                                bernoulli.probabilities)
        torch.testing.assert_close(spins, expected)

        with self.subTest("Clamped spins keep the values they start with"):
            clamp_mask = torch.tensor([True, False, True, False, False]).expand(4, 5)
            clamped_values = -SPINS
            start = torch.where(clamp_mask, clamped_values, SPINS)
            spins = start.clone()
            with RecordedBernoulli() as bernoulli:
                sampler._step(0.7, spins, linear, coupling, clamp_mask)
            expected = replay_sweep(model, start, linear, quadratic, sampler.partition, 0.7, criterion,
                                    bernoulli.probabilities, clamp_mask, clamped_values)
            torch.testing.assert_close(spins, expected)
            torch.testing.assert_close(spins[clamp_mask], clamped_values[clamp_mask])

    # ------------------------------------------------------------------ sampling ----------------

    @parameterized.expand(GRBM_CRAYON_TEST_CASES)
    def test_sample(self, grbm, crayon):
        # Sampling is `sweeps` sweeps of the persistent chains at the sampler's inverse temperature
        for pac in "Metropolis", "Gibbs":
            for beta, sweeps in ((0.0, 2), (1.0, 1), (2.0, 3)):
                bss1 = BlockSampler(grbm, crayon, 10, beta, pac, seed=1)
                samples = bss1.sample(sweeps=sweeps)
                self.assertEqual((10, grbm.n_nodes), tuple(samples.shape))
                self.assertTrue(torch.all(samples.abs() == 1))

                bss2 = BlockSampler(grbm, crayon, 10, 1.0, pac, seed=1)
                for _ in range(sweeps):
                    bss2._step(beta, bss2.state, grbm.linear, grbm.quadratic_matrix(grbm.quadratic))

                self.assertListEqual(bss1.state.tolist(), bss2.state.tolist())
                self.assertListEqual(samples.tolist(), bss1.state.tolist())

    @parameterized.expand(["Gibbs", "Metropolis"])
    def test_sweeps_draw_what_the_list_of_inverse_temperatures_drew(self, criterion):
        # The sampler once took a list with one inverse temperature per sweep of a call, and
        # `sample()` looped over it: `for beta in betas: self._step(beta, self.state, ...)`.
        # `beta=b` with `sample(sweeps=n)` draws what the list `[b] * n` drew, bit for bit and
        # at every later call: that loop is written out here, on a sampler with the same seed
        model = five_cycle_with_chord()
        linear, quadratic = model.linear.detach(), model.quadratic.detach()
        matrix = model.quadratic_matrix(quadratic)
        for b, n in ((0.37, 4), (1.0, 1), (2.5, 3), (0.0, 2)):
            kwargs = dict(num_chains=6, proposal_acceptance_criteria=criterion, seed=7)
            sampler = BlockSampler(model, beta=b, **kwargs)
            listed = BlockSampler(model, **kwargs)  # the same initial states, the same generator
            for call in range(2):
                samples = sampler.sample(sweeps=n)
                for beta in [b] * n:
                    listed._step(beta, listed.state, linear, matrix)
                self.assertTrue(torch.equal(listed.state, samples), (b, n, call))

        with self.subTest("One call of n sweeps is n calls of one sweep"):
            kwargs = dict(num_chains=6, beta=0.37, proposal_acceptance_criteria=criterion, seed=7)
            at_once, one_by_one = BlockSampler(model, **kwargs), BlockSampler(model, **kwargs)
            for _ in range(5):
                last = one_by_one.sample()
            self.assertTrue(torch.equal(at_once.sample(sweeps=5), last))

    def test_seeded_chains_are_the_generator_and_the_one_sweep(self):
        # The Gibbs chains of a seeded sampler are reproduced without the sampler: their start is
        # the first draw of a generator with the seed, and every sweep is the one sweep of the
        # package at the sampler's inverse temperature, drawing from that generator
        model = five_cycle_with_chord()
        linear, quadratic = model.linear.detach(), model.quadratic.detach()
        matrix = model.quadratic_matrix(quadratic)
        for b, n in ((0.37, 4), (1.0, 3)):
            sampler = BlockSampler(model, num_chains=6, beta=b, seed=7)
            generator = torch.Generator().manual_seed(7)
            state = (2 * torch.randint(0, 2, (6, 5), generator=generator) - 1).float()
            for _ in range(n):
                functional.block_gibbs_sweep_(
                    state, sampler.partition, linear, matrix, b, generator=generator
                )
            self.assertTrue(torch.equal(state, sampler.sample(sweeps=n)), (b, n))

    def test_sweeps_of_the_persistent_chains(self):
        # `sweeps` is the number of sweeps of a call for the persistent chains too: one when it
        # is left out, a positive integer otherwise
        model = five_cycle_with_chord()
        sampler = BlockSampler(model, num_chains=4, seed=0)
        n_blocks = len(sampler.partition)
        for kwargs, sweeps in (({}, 1), (dict(sweeps=1), 1), (dict(sweeps=4), 4)):
            with RecordedBernoulli() as bernoulli:
                samples = sampler.sample(**kwargs)
            self.assertEqual(sweeps * n_blocks, len(bernoulli.probabilities))
            self.assertTrue(torch.equal(samples, sampler.state))
        chains = sampler.state.clone()
        for bad in (0, -1, 2.0, "2"):
            with self.assertRaisesRegex(ValueError, "`sweeps` should be a positive integer"):
                sampler.sample(sweeps=bad)
        self.assertTrue(torch.equal(chains, sampler.state))
        with self.subTest("The keyword stays a keyword"):
            self.assertRaises(TypeError, lambda: sampler.sample(None, 3))

    def test_every_route_samples_at_beta(self):
        # One inverse temperature for the persistent chains, for rows with observed spins, for
        # completed observations and for explicit biases. A unit without couplings and with the
        # linear bias 0.5 is +1 with probability sigmoid(-2 * beta * 0.5), which one Gibbs sweep
        # draws exactly: 0.269 at inverse temperature 1 and 0.119 at 2
        model = GRBM("abc", [("a", "b"), ("b", "c")], hidden_nodes=["b"],
                     linear=torch.tensor([0.0, 0.5, 0.0]), quadratic=torch.zeros(2))
        spins = torch.tensor([[1.0, torch.nan, -1.0]])
        many = 100_000  # the standard error of a share of that many draws is below 0.0016
        for beta in (1.0, 2.0):
            expected = 1 / (1 + math.exp(2 * beta * 0.5))
            sampler = BlockSampler(model, num_chains=many, beta=beta, seed=3)
            draws = {
                "persistent chains": sampler.sample()[:, 1],
                "observed spins": sampler.sample(spins, num_samples=many, sweeps=1)[0, :, 1],
                "completion": sampler.complete(torch.ones(1, 2), num_samples=many, sweeps=1)[0, :, 1],
                "explicit biases": sampler.sample_biases(
                    model.linear, model.quadratic, sweeps=1, num_samples=many)[:, 1],
            }
            for route, column in draws.items():
                share = (column > 0).float().mean().item()
                self.assertAlmostEqual(expected, share, delta=0.01, msg=(route, beta))

        with self.subTest("The Metropolis rule is given the same inverse temperature"):
            sampler = BlockSampler(model, beta=2.0, proposal_acceptance_criteria="Metropolis", seed=3)
            update = sampler._metropolis_update
            with unittest.mock.patch.object(sampler, "_metropolis_update", wraps=update) as rule:
                sampler.sample(sweeps=2)
                sampler.sample(spins, sweeps=2)
                sampler.complete(torch.ones(1, 2), sweeps=2)
                sampler.sample_biases(model.linear, model.quadratic, sweeps=2)
            self.assertEqual(4 * 2 * len(sampler.partition), rule.call_count)
            self.assertEqual({2.0}, {call.args[0] for call in rule.call_args_list})

    def test_calling_the_sampler_is_sample(self):
        # `sampler(...)` takes what `sample(...)` takes, keywords included: the same draws for
        # the same seed, and the same refusals
        model = five_cycle_with_chord()
        spins = torch.tensor([[1.0, torch.nan, torch.nan, 1.0, -1.0]])
        called = BlockSampler(model, num_chains=4, seed=0)
        sampled = BlockSampler(model, num_chains=4, seed=0)
        torch.testing.assert_close(called(), sampled.sample())
        torch.testing.assert_close(called(sweeps=3), sampled.sample(sweeps=3))
        torch.testing.assert_close(
            called(spins, num_samples=3, sweeps=5), sampled.sample(spins, num_samples=3, sweeps=5)
        )
        self.assertEqual((1, 1, 5), tuple(called(spins, sweeps=2).shape))
        with self.assertRaisesRegex(TypeError, "from random spins.* pass `sweeps=`"):
            called(spins)

    def test_num_samples_belongs_to_conditional_sampling(self):
        # The persistent chains give one sample per chain; a number of samples asked of them is
        # refused instead of ignored
        grbm = GRBM("abc", [("a", "b"), ("b", "c")])
        sampler = BlockSampler(grbm, num_chains=4, seed=0)
        state = sampler.state.clone()
        for num_samples in (1, 5):
            with self.assertRaisesRegex(ValueError, r"one sample per chain \(4 here\)"):
                sampler.sample(num_samples=num_samples)
        torch.testing.assert_close(sampler.state, state)
        spins = torch.tensor([[1.0, torch.nan, -1.0], [torch.nan, 1.0, torch.nan]])
        self.assertEqual((2, 1, 3), tuple(sampler.sample(spins, sweeps=1).shape))
        self.assertEqual((2, 5, 3), tuple(sampler.sample(spins, num_samples=5, sweeps=1).shape))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            sampler.sample(spins, num_samples=0, sweeps=1)

    def test_sweeps_are_stated_where_chains_restart(self):
        # Chains that start from random spins follow the model only after enough sweeps, so the
        # calls that start such chains take their number of sweeps from the caller: there is no
        # default to fall into
        model = five_cycle_with_chord()
        hidden = GRBM(model.nodes, model.edges, hidden_nodes=["b", "c"])
        spins = torch.tensor([[1.0, torch.nan, torch.nan, 1.0, -1.0]])
        sampler = BlockSampler(model, num_chains=4, beta=0.3, seed=0)
        chains = sampler.state.clone()

        with self.subTest("Left out"):
            with self.assertRaisesRegex(TypeError, "from random spins.* pass `sweeps=`"):
                sampler.sample(spins)
            with self.assertRaisesRegex(TypeError, "from random spins.* pass `sweeps=`"):
                BlockSampler(hidden).complete(torch.ones(2, 3))
            with self.assertRaisesRegex(TypeError, "required keyword-only argument: 'sweeps'"):
                sampler.sample_biases(model.linear, model.quadratic)
            # the keywords do not swap places with a positional argument
            for call in (lambda: sampler.sample(spins, 5), lambda: sampler.sample(spins, 5, 3),
                         lambda: sampler.sample_biases(model.linear, model.quadratic, 3)):
                self.assertRaises(TypeError, call)

        # With the start and the Bernoulli draws under control, the sweeps replay exactly from
        # the energies: `sweeps` of them, at the sampler's inverse temperature
        linear, quadratic = model.linear.detach(), model.quadratic.detach()
        n_blocks = len(sampler.partition)
        mask, values = ~torch.isnan(spins), torch.nan_to_num(spins, nan=1.0)
        for sweeps in (1, 3):
            with self.subTest("sample(spins, sweeps=...)", sweeps=sweeps):
                with constant_randspin(1.0), RecordedBernoulli() as bernoulli:
                    samples = sampler.sample(spins, sweeps=sweeps)
                self.assertEqual(sweeps * n_blocks, len(bernoulli.probabilities))
                state = values.clone()
                for sweep in range(sweeps):
                    recorded = bernoulli.probabilities[sweep * n_blocks:(sweep + 1) * n_blocks]
                    state = replay_sweep(model, state, linear, quadratic, sampler.partition, 0.3,
                                         "Gibbs", recorded, mask, values)
                torch.testing.assert_close(samples[0], state)
            with self.subTest("sample_biases(..., sweeps=...)", sweeps=sweeps):
                with constant_randspin(1.0), RecordedBernoulli() as bernoulli:
                    samples = sampler.sample_biases(linear, quadratic, sweeps=sweeps, num_samples=2)
                self.assertEqual(sweeps * n_blocks, len(bernoulli.probabilities))
                state = torch.ones(2, 5)
                for sweep in range(sweeps):
                    recorded = bernoulli.probabilities[sweep * n_blocks:(sweep + 1) * n_blocks]
                    state = replay_sweep(model, state, linear, quadratic, sampler.partition, 0.3,
                                         "Gibbs", recorded)
                torch.testing.assert_close(samples, state)
        self.assertTrue(torch.equal(chains, sampler.state))

        with self.subTest("complete passes the number of sweeps on"):
            sampler = BlockSampler(hidden, beta=0.3)
            with RecordedBernoulli() as bernoulli:
                completed = sampler.complete(torch.ones(2, 3), sweeps=5, num_samples=4)
            self.assertEqual((2, 4, 5), tuple(completed.shape))
            self.assertEqual(5 * len(sampler.partition), len(bernoulli.probabilities))

    def test_sample_conditional_three_blocks(self):
        # Triangle graph
        grbm = GRBM(["a", "b", "c"], [["a", "b"], ["b", "c"], ["a", "c"]])
        set_weights(grbm, [1e10] * 3, [0.0] * 3)

        def crayon(n):
            return {"a": 0, "b": 1, "c": 2}[n]

        sampler = BlockSampler(grbm, crayon, 2, 1.0, "Gibbs")
        chains = sampler.state.clone()

        # Row 0 unclamps block 0, row 1 unclamps block 2
        spins = torch.tensor([
            [float("nan"), 1.0, 1.0],
            [1.0, 1.0, float("nan")]
        ])
        result = sampler.sample(spins, sweeps=1)
        self.assertEqual((2, 1, 3), tuple(result.shape))
        # Ensure clamped spins remain unchanged and unclamped spins will be -1
        expected = torch.tensor([[[-1.0, 1.0, 1.0]], [[1.0, 1.0, -1.0]]])
        torch.testing.assert_close(result, expected)

        with self.subTest("Persistent chains are untouched"):
            self.assertTrue(torch.equal(chains, sampler.state))

        with self.subTest("Several samples per row and several free blocks per row"):
            spins = torch.tensor([[float("nan"), float("nan"), 1.0]])
            result = sampler.sample(spins, num_samples=5, sweeps=1)
            self.assertEqual((1, 5, 3), tuple(result.shape))
            torch.testing.assert_close(result, torch.tensor([[[-1.0, -1.0, 1.0]] * 5]))

        with self.subTest("Batch dimensions are preserved; batch size need not match chains"):
            spins = torch.full((4, 3, 3), float("nan"))
            spins[..., 1] = 1.0
            result = sampler.sample(spins, num_samples=2, sweeps=1)
            self.assertEqual((4, 3, 2, 3), tuple(result.shape))
            self.assertTrue(torch.all(result[..., 1] == 1.0))
            self.assertTrue(torch.all(result[..., [0, 2]] == -1.0))

        with self.subTest("Fully clamped rows are returned unchanged"):
            spins = torch.tensor([[1.0, -1.0, 1.0]])
            torch.testing.assert_close(sampler.sample(spins, sweeps=1), spins.unsqueeze(1))

        with self.subTest("Invalid inputs"):
            with self.assertRaisesRegex(ValueError, "spins must have one column for each of the 3"):
                sampler.sample(torch.tensor([[float("nan"), 1.0]]), sweeps=1)
            with self.assertRaisesRegex(ValueError, r"spins must hold only -1, \+1 and NaN"):
                sampler.sample(torch.tensor([[0.0, 1.0, float("nan")]]), sweeps=1)
            with self.assertRaisesRegex(ValueError, "spins must hold .* these are bits"):
                sampler.sample(torch.tensor([[0.0, 1.0, 1.0]]), sweeps=1)
            for integers in (torch.tensor([[1, -1, 1]]), torch.tensor([[True, False, True]])):
                with self.assertRaisesRegex(ValueError, "spins must have a floating dtype"):
                    sampler.sample(integers, sweeps=1)
            with self.assertRaisesRegex(TypeError, "spins must be a torch.Tensor, got list"):
                sampler.sample([[1.0, -1.0, float("nan")]], sweeps=1)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                sampler.sample(spins, num_samples=0, sweeps=1)

        with self.subTest("Spins of another floating dtype are converted to the model's"):
            spins = torch.tensor([[float("nan"), 1.0, 1.0]], dtype=torch.float64)
            result = sampler.sample(spins, sweeps=1)
            self.assertEqual(torch.float32, result.dtype)
            torch.testing.assert_close(result, torch.tensor([[[-1.0, 1.0, 1.0]]]))

    def test_batches_without_rows(self):
        # No row to sample, no row in the result: the other dimensions follow all the same
        model = GRBM("abc", [("a", "b"), ("b", "c")], hidden_nodes=["b"])
        sampler = BlockSampler(model)
        self.assertEqual((0, 1, 3), tuple(sampler.sample(torch.empty(0, 3), sweeps=2).shape))
        self.assertEqual((0, 1, 3), tuple(sampler.complete(torch.empty(0, 2), sweeps=2).shape))
        completed = sampler.complete(torch.empty(2, 0, 2), num_samples=4, sweeps=2)
        self.assertEqual((2, 0, 4, 3), tuple(completed.shape))
        spins = sampler.sample_biases(torch.empty(0, 3), torch.empty(0, 2), sweeps=2, num_samples=2)
        self.assertEqual((0, 2, 3), tuple(spins.shape))

    def test_one_sweep_completes_exactly_under_gibbs_only(self):
        # A hidden unit with effective field 0.5 under the observation is +1 with probability
        # sigmoid(-1) = 0.269. One Gibbs sweep draws it from that distribution whatever the
        # random start. One Metropolis sweep flips the start: a start at -1, half of them,
        # becomes +1 with probability exp(-1), which gives 0.184 and not the conditional
        model = GRBM("abc", [("a", "b"), ("b", "c")], hidden_nodes=["b"],
                     linear=torch.tensor([0.0, 0.5, 0.0]), quadratic=torch.zeros(2))
        expected = {"Gibbs": 1 / (1 + math.exp(1.0)), "Metropolis": math.exp(-1.0) / 2}
        for criterion, probability in expected.items():
            sampler = BlockSampler(model, proposal_acceptance_criteria=criterion, seed=5)
            completed = sampler.complete(torch.ones(1, 2), num_samples=100_000, sweeps=1)
            share = (completed[0, :, 1] > 0).float().mean().item()
            # the standard error of a share of 100000 draws is below 0.0015
            self.assertAlmostEqual(probability, share, delta=0.01, msg=criterion)

    def test_metropolis_chains_alternate_without_biases(self):
        # With zero biases every proposed flip is accepted, so the spins alternate from sweep to
        # sweep forever: the chains never reach the uniform distribution, which one Gibbs sweep
        # draws exactly
        graph = nx.grid_2d_graph(3, 3)
        model = GRBM(graph.nodes, graph.edges, init_beta=0)
        start = torch.ones(4, 9)
        sampler = BlockSampler(model, num_chains=4, proposal_acceptance_criteria="Metropolis",
                               initial_states=start)
        for sweep in range(1, 7):
            torch.testing.assert_close(sampler.sample(), start * (-1) ** sweep)

    def test_sample_conditional_draws_exact_conditionals(self):
        # The unobserved spins of a row belong to a single block, so one Gibbs sweep draws them
        # from their exact conditional distribution given the observed spins, whatever their
        # random initialization
        model = five_cycle_with_chord()
        sampler = BlockSampler(model, None, 1)
        block = sampler.partition[0]
        spins = torch.tensor([[1.0, -1.0, 1.0, 1.0, -1.0]])
        spins[:, block] = torch.nan
        with RecordedBernoulli() as bernoulli:
            samples = sampler.sample(spins, num_samples=3, sweeps=1)

        filled = torch.nan_to_num(spins, nan=1.0).expand(3, -1)
        expected = exact_update_probabilities(
            model, filled, model.linear.detach(), model.quadratic.detach(), block, 1.0, "Gibbs"
        )
        torch.testing.assert_close(bernoulli.probabilities[0], expected)

        with self.subTest("The draws are the free spins; the observed spins are kept"):
            observed = ~torch.isnan(spins[0])
            torch.testing.assert_close(
                samples[0][:, block], 2 * (bernoulli.probabilities[0] > 0.5).float() - 1
            )
            torch.testing.assert_close(samples[0][:, observed], spins[0, observed].expand(3, -1))

        with self.subTest("The model's conditional expectations agree"):
            torch.testing.assert_close(
                expected, ((1 + model.conditional_expectation(spins)[:, block]) / 2).expand(3, -1)
            )

    def test_sample_biases(self):
        model_a = five_cycle_with_chord()
        model_b = five_cycle_with_chord()
        set_weights(model_b, [-0.4, 0.3, 0.1, -0.5, 0.2], [0.5, 0.9, -0.4, 0.6, -0.8, 0.3])
        linear = torch.stack([model_a.linear, model_b.linear]).detach()
        quadratic = torch.stack([model_a.quadratic, model_b.quadratic]).detach()

        # A sampler bound to the bare graph samples any biases on it. With the initial spins and
        # the Bernoulli draws under control, the sweeps replay exactly, model by model, from the
        # energies of the models, at the sampler's inverse temperature like every other route
        graph = GraphIndex(model_a.nodes, model_a.edges)
        sampler = BlockSampler(graph, beta=0.5)
        with constant_randspin(1.0), RecordedBernoulli() as bernoulli:
            samples = sampler.sample_biases(linear, quadratic, sweeps=2, num_samples=3)
        self.assertEqual((2, 3, 5), tuple(samples.shape))
        n_blocks = len(sampler.partition)
        self.assertEqual(2 * n_blocks, len(bernoulli.probabilities))
        state = torch.ones(2, 3, 5)
        for sweep in range(2):
            recorded = bernoulli.probabilities[sweep * n_blocks:(sweep + 1) * n_blocks]
            state = replay_sweep(graph, state, linear, quadratic, sampler.partition, 0.5, "Gibbs",
                                 recorded)
        torch.testing.assert_close(samples, state)

        with self.subTest("Unbatched biases give (num_samples, n_nodes)"):
            samples = sampler.sample_biases(model_a.linear, model_a.quadratic, sweeps=1, num_samples=7)
            self.assertEqual((7, 5), tuple(samples.shape))
            self.assertTrue(torch.all(samples.abs() == 1))

        with self.subTest("Arbitrary batch dimensions"):
            samples = sampler.sample_biases(linear.reshape(2, 1, 5), quadratic.reshape(2, 1, 6),
                                            sweeps=1, num_samples=3)
            self.assertEqual((2, 1, 3, 5), tuple(samples.shape))

        with self.subTest("Invalid inputs"):
            with self.assertRaisesRegex(ValueError, "one per node"):
                sampler.sample_biases(torch.zeros(2, 4), quadratic, sweeps=1)
            with self.assertRaisesRegex(ValueError, "one per edge"):
                sampler.sample_biases(linear, torch.zeros(2, 5, 4), sweeps=1)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                sampler.sample_biases(linear, quadratic, sweeps=1, num_samples=0)
            # integers and mixed precisions used to fail inside a matrix product
            with self.assertRaisesRegex(ValueError, "linear.*floating dtype"):
                sampler.sample_biases(linear.long(), quadratic.long(), sweeps=1)
            with self.assertRaisesRegex(ValueError, "quadratic.*floating dtype"):
                sampler.sample_biases(linear, quadratic.long(), sweeps=1)
            with self.assertRaisesRegex(ValueError, "same dtype"):
                sampler.sample_biases(linear, quadratic.double(), sweeps=1)
            with self.assertRaisesRegex(TypeError, "quadratic.*torch.Tensor, got list"):
                sampler.sample_biases(linear, quadratic.tolist(), sweeps=1)

        with self.subTest("Biases in double precision give spins in double precision"):
            samples = sampler.sample_biases(linear.double(), quadratic.double(), sweeps=1, num_samples=3)
            self.assertEqual(torch.float64, samples.dtype)

        with self.subTest("A graph-bound sampler has no parameters to sample"):
            with self.assertRaisesRegex(TypeError, "GraphRestrictedBoltzmannMachine"):
                sampler.sample()
            with self.assertRaisesRegex(TypeError, "GraphRestrictedBoltzmannMachine"):
                sampler.complete(torch.ones(1, 5))

        with self.subTest("A model-bound sampler samples other biases without touching its chains"):
            sampler = BlockSampler(model_a)
            chains = sampler.state.clone()
            samples = sampler.sample_biases(model_b.linear, model_b.quadratic, sweeps=1, num_samples=7)
            self.assertEqual((7, 5), tuple(samples.shape))
            self.assertTrue(torch.equal(chains, sampler.state))

    def test_non_finite_biases_are_refused(self):
        # A NaN or infinite bias used to reach torch.bernoulli as an invalid probability. It
        # raises an error that names the biases, before any spin is drawn
        nodes = list("abcde")
        edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("e", "a"), ("a", "c")]
        spins = torch.tensor([[1.0, torch.nan, 1.0, torch.nan, -1.0]])
        for name, bad in (("linear", math.nan), ("quadratic", math.inf), ("quadratic", -math.inf)):
            model = GRBM(nodes, edges, hidden_nodes=["b"])
            sampler = BlockSampler(model, num_chains=3, seed=0)
            chains = sampler.state.clone()
            with torch.no_grad():
                getattr(model, name)[1] = bad
            for call in (
                sampler.sample,
                lambda: sampler.sample(spins, sweeps=1),
                lambda: sampler.complete(torch.ones(2, 4), sweeps=1),
            ):
                with self.assertRaisesRegex(ValueError, f"{name}.*finite"):
                    call()
            self.assertTrue(torch.equal(chains, sampler.state))

        with self.subTest("Explicit biases"):
            sampler = BlockSampler(GraphIndex(nodes, edges))
            linear, quadratic = torch.zeros(2, 5), torch.zeros(2, 6)
            for name, bad in (("linear", math.nan), ("quadratic", math.inf)):
                biases = dict(linear=linear.clone(), quadratic=quadratic.clone())
                biases[name][1, 2] = bad
                with self.assertRaisesRegex(ValueError, f"{name}.*finite"):
                    sampler.sample_biases(**biases, sweeps=1)

    def test_model_cast_after_construction(self):
        # Casting the model alone leaves the chains of its samplers in the earlier dtype. The
        # next call says so and names the remedy, where a matrix product used to fail on the
        # dtypes
        model = five_cycle_with_chord()
        first = BlockSampler(model, num_chains=4, seed=0)
        second = BlockSampler(model, num_chains=4, seed=1)
        model.double()
        for sampler in (first, second):
            with self.assertRaisesRegex(
                RuntimeError,
                "chains of the sampler are torch.float32 on cpu, but the biases of the model "
                "are torch.float64 on cpu.* Cast or move this sampler",
            ):
                sampler.sample()

        first.double()  # a sampler converts its model and its chains together
        self.assertEqual(torch.float64, first.sample().dtype)
        with self.subTest("A second sampler of the model was left behind by the first"):
            with self.assertRaisesRegex(RuntimeError, "Cast or move this sampler"):
                second.sample()
            second.to(model.linear.dtype)
            self.assertEqual(torch.float64, second.sample().dtype)

        with self.subTest("Calls that start from new spins hold no chains to fall behind"):
            model.float()
            spins = torch.tensor([[1.0, torch.nan, 1.0, torch.nan, -1.0]])
            self.assertEqual(torch.float32, first.sample(spins, sweeps=1).dtype)
            biased = first.sample_biases(model.linear, model.quadratic, sweeps=1)
            self.assertEqual(torch.float32, biased.dtype)

    @parameterized.expand(["Gibbs", "Metropolis"])
    def test_stationary_distribution(self, pac):
        # Statistical integration test of whole sweeps: with 100k chains the expected total
        # variation to the exact distribution is below 0.01 with a standard deviation of about
        # 0.001, so the tolerance holds for any seed; the seed only makes a failure reproducible.
        model = five_cycle_with_chord()
        sampler = BlockSampler(model, None, 100_000, 1.0, pac, seed=1)
        self.assertEqual(3, len(sampler.partition))
        self.assertLess(total_variation(model, sampler.sample(sweeps=6)), 0.02)

    @parameterized.expand(["Gibbs", "Metropolis"])
    def test_stationary_distribution_at_another_inverse_temperature(self, pac):
        # At inverse temperature 0.5 the chains follow the Boltzmann distribution of the halved
        # biases. Six sweeps of 100k chains lie within 0.01 of it (four seeded runs of each
        # update gave 0.005 to 0.009) and 0.28 from the distribution of the model itself
        model = five_cycle_with_chord()
        sampler = BlockSampler(model, None, 100_000, 0.5, pac, seed=1)
        samples = sampler.sample(sweeps=6)
        self.assertLess(total_variation(model, samples, beta=0.5), 0.02)
        self.assertGreater(total_variation(model, samples), 0.2)

    def test_seeds(self):
        model = five_cycle_with_chord()
        with self.subTest("Same seed, same samples"):
            s1 = BlockSampler(model, None, 50, seed=3).sample()
            s2 = BlockSampler(model, None, 50, seed=3).sample()
            self.assertTrue(torch.equal(s1, s2))
        with self.subTest("Different seeds, different samples"):
            s3 = BlockSampler(model, None, 50, seed=4).sample()
            self.assertFalse(torch.equal(s1, s3))
        with self.subTest("No seed uses the global generator"):
            torch.manual_seed(0)
            s4 = BlockSampler(model, None, 50).sample()
            torch.manual_seed(0)
            s5 = BlockSampler(model, None, 50).sample()
            s6 = BlockSampler(model, None, 50).sample()
            self.assertTrue(torch.equal(s4, s5))
            self.assertFalse(torch.equal(s5, s6))

    def test_single_random_stream(self):
        # The initial states and every later draw descend from one generator seeded once
        model = five_cycle_with_chord()
        sampler = BlockSampler(model, None, 4, seed=11)
        generator = torch.Generator().manual_seed(11)
        with self.subTest("The initial states are the first draws of the seeded generator"):
            expected = (2 * torch.randint(0, 2, (4, model.n_nodes), generator=generator) - 1).float()
            torch.testing.assert_close(sampler.state, expected)
        with self.subTest("Sweeps continue that stream instead of restarting it from the seed"):
            torch.testing.assert_close(
                torch.rand(3, generator=sampler.generator()), torch.rand(3, generator=generator)
            )
        with self.subTest("An unseeded sampler uses the global generator"):
            self.assertIsNone(BlockSampler(model, None, 4).generator())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_single_random_stream_cuda(self):
        # A device generator is seeded from the CPU stream: equal seeds still give equal samples,
        # and the device stream is derived from the seed rather than a replay of it
        model = five_cycle_with_chord()
        first = BlockSampler(model, None, 8, seed=5).cuda()
        second = BlockSampler(model, None, 8, seed=5).cuda()
        self.assertTrue(torch.equal(first.sample(), second.sample()))
        self.assertEqual("cuda", first.generator().device.type)
        self.assertNotEqual(5, first.generator().initial_seed())
        self.assertEqual(first.generator().initial_seed(), second.generator().initial_seed())

    # ------------------------------------------------------------------ module behaviour --------

    def test_device(self):
        grbm = GRBM(list("ab"), [["a", "b"]])
        bss = BlockSampler(grbm, self.crayon_veqa, 10, 1.0, "Gibbs", seed=2)
        result = bss.to("meta")
        self.assertIs(bss, result)
        self.assertEqual("meta", bss.model.linear.device.type)
        self.assertEqual("meta", bss.model.quadratic.device.type)
        self.assertEqual("meta", bss.state.device.type)
        for block in bss.partition:
            self.assertEqual("meta", block.device.type)

    def test_state_dict(self):
        grbm = GRBM(list("ab"), [["a", "b"]])
        bss = BlockSampler(grbm, self.crayon_veqa, 4, seed=2)
        state_dict = bss.state_dict()
        # The chains and the parameters; blocks and index buffers are derived, not saved
        self.assertSetEqual({"state"} | {f"model.{key}" for key in grbm.state_dict()}, set(state_dict))
        self.assertTrue({"model.linear", "model.quadratic"} <= set(state_dict))
        self.assertEqual(0, len(list(bss.parameters())) - len(list(grbm.parameters())))

        with self.subTest("The chains are restored from the state dict"):
            other = BlockSampler(grbm, self.crayon_veqa, 4, seed=3)
            other.load_state_dict(state_dict)
            self.assertTrue(torch.equal(bss.state, other.state))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda(self):
        model = five_cycle_with_chord()
        sampler = BlockSampler(model, None, 20_000, seed=1).cuda()
        self.assertTrue(sampler.model.linear.is_cuda and sampler.state.is_cuda)
        samples = sampler.sample(sweeps=6)
        self.assertTrue(samples.is_cuda)
        self.assertLess(total_variation(model.cpu(), samples.cpu()), 0.05)
        sampler = sampler.cuda()
        spins = torch.tensor([[float("nan"), 1.0, -1.0, 1.0, float("nan")]])
        conditional = sampler.sample(spins, num_samples=3, sweeps=1)
        self.assertTrue(conditional.is_cuda)
        self.assertEqual((1, 3, 5), tuple(conditional.shape))
        self.assertTrue(torch.all(conditional[..., 1:4].cpu() == spins[:, 1:4]))


if __name__ == "__main__":
    unittest.main()
