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
"""Tests of tempered sampling. The free energies of the path and the exchange of replicas are
checked exactly against enumeration; that the samplers converge on the distributions they claim
is checked statistically on models small enough to enumerate, with seeded chains and bounds
wide enough not to flake."""

import itertools
import math
import unittest
import unittest.mock

import torch

from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine as GRBM
from dwave.plugins.torch.samplers import (
    BlockSampler,
    ParallelTemperingSampler,
    PartitionEstimate,
    annealed_importance_sampling,
    tempering_ladder,
)


def every_state(n: int) -> torch.Tensor:
    return torch.tensor(list(itertools.product([-1.0, 1.0], repeat=n)))


def code(spins: torch.Tensor) -> torch.Tensor:
    """The row index in ``every_state`` of every row of spins."""
    weights = 2 ** torch.arange(spins.shape[-1] - 1, -1, -1)
    return ((spins > 0).long() * weights).sum(-1)


def build(kind: str, seed: int = 0) -> GRBM:
    """Small models of the three layouts of the path: hidden units summed out with and without
    edges among the visible units, hidden units that are adjacent, and no hidden units."""
    visible, hidden = [f"v{i}" for i in range(4)], [f"h{j}" for j in range(3)]
    edges = [(v, h) for v in visible for h in hidden]
    if kind == "restricted":
        nodes = visible + hidden
    elif kind == "lateral":  # edges among the visible units, and an interleaved node order
        edges += [("v0", "v1"), ("v1", "v2"), ("v0", "v3")]
        nodes = ["h0", "v0", "v1", "h1", "v2", "v3", "h2"]
    elif kind == "connected":  # adjacent hidden units: nothing is summed out
        edges += [("h0", "h1"), ("v0", "v1")]
        nodes = visible + hidden
    elif kind == "visible":
        nodes, hidden = list(range(6)), None
        edges = [(i, j) for i in nodes for j in nodes if i < j]
    model = GRBM(nodes, edges, hidden)
    generator = torch.Generator().manual_seed(seed)
    model.set_linear(0.4 * torch.randn(model.n_nodes, generator=generator))
    model.set_quadratic(0.7 * torch.randn(model.n_edges, generator=generator))
    return model


def exact_law(model: GRBM, beta: float = 1.0, base: torch.Tensor | None = None):
    """The states of all nodes and their probabilities on the path at ``beta``, in float64, and
    the logarithm of the partition function there."""
    states = every_state(model.n_nodes)
    with torch.no_grad():
        exponent = -beta * model(states).double()
    if base is not None:
        exponent = exponent - (1 - beta) * (states[:, model.visible_idx] @ base).double()
    log_partition = torch.logsumexp(exponent, 0)
    return states, torch.exp(exponent - log_partition), float(log_partition)


def total_variation(samples: torch.Tensor, probabilities: torch.Tensor) -> float:
    counts = torch.bincount(code(samples), minlength=probabilities.numel()).double()
    return 0.5 * float((counts / counts.sum() - probabilities).abs().sum())


KINDS = ("restricted", "lateral", "connected", "visible")


class TestTemperingLadder(unittest.TestCase):
    def test_ladder(self):
        torch.testing.assert_close(
            tempering_ladder(5, 0), torch.tensor([0, 0.25, 0.5, 0.75, 1], dtype=torch.float64)
        )
        # two further rungs between 0 and the lowest rung, each at half the one above it
        torch.testing.assert_close(
            tempering_ladder(5, 2),
            torch.tensor([0, 0.0625, 0.125, 0.25, 0.5, 0.75, 1], dtype=torch.float64),
        )
        default = tempering_ladder()
        self.assertEqual((36, torch.float64), (default.numel(), default.dtype))
        self.assertEqual((0.0, 1.0), (float(default[0]), float(default[-1])))
        self.assertTrue((default[1:] > default[:-1]).all())
        for bad in ((1, 0), (4, -1), (2.5, 1)):
            with self.assertRaisesRegex(ValueError, "whole numbers"):
                tempering_ladder(*bad)
        with self.assertRaisesRegex(ValueError, "underflow"):  # 2^-1100 is zero
            tempering_ladder(4, 1100)


class TestPath(unittest.TestCase):
    """The free energies of the path and its sweep, through a sampler's path."""

    def test_free_energies_match_enumeration(self):
        # F_beta of the retained spins is minus the log of the sum, over the hidden units that
        # are summed out, of exp(-(1 - beta) b . v - beta E): at every layout, inverse
        # temperature and base model
        for kind in KINDS:
            model = build(kind)
            base = 0.5 * torch.randn(model.n_visible, generator=torch.Generator().manual_seed(1))
            for given in (None, base):
                sampler = ParallelTemperingSampler(model, betas=[0.0, 1.0], base=given)
                path = sampler._path()
                states = every_state(model.n_nodes)
                retained = states[:, sampler._retained]
                terms = path.terms(retained)
                tilt = 0.0 if given is None else states[:, model.visible_idx] @ given
                for beta in (0.0, 0.3, 1.0, 1.4):
                    with torch.no_grad():
                        exponent = (-(1 - beta) * tilt - beta * model(states)).double()
                    # sum over the summed-out hidden units: group the states by retained spins
                    groups = code(retained)
                    expected = -torch.stack([
                        torch.logsumexp(exponent[groups == g], 0) for g in groups
                    ])
                    got = path.free_energy(terms, torch.tensor(beta, dtype=torch.float64))
                    self.assertEqual(got.dtype, torch.float64)
                    torch.testing.assert_close(got, expected, rtol=0, atol=1e-5, msg=f"{kind} {beta}")
                with self.subTest("The partition function of the base model", kind=kind):
                    _, _, log_partition = exact_law(model, 0.0, given)
                    self.assertAlmostEqual(path.log_base_partition, log_partition, places=5)

    def test_layouts(self):
        # hidden units that are not adjacent are summed out and the visible units retained;
        # otherwise every spin is retained
        expected = {"restricted": (4, 3), "lateral": (4, 3), "connected": (7, 0), "visible": (6, 0)}
        for kind, (n_retained, n_summed) in expected.items():
            model = build(kind)
            sampler = ParallelTemperingSampler(model, betas=[0.0, 1.0])
            self.assertEqual(
                (sampler._retained.numel(), sampler._summed.numel()), (n_retained, n_summed), kind
            )
            if n_summed:
                self.assertEqual(sampler._retained.tolist(), model.visible_idx.tolist())
                self.assertEqual(sampler._summed.tolist(), model.hidden_idx.tolist())
            # the blocks that are updated together partition the retained spins, and no edge
            # joins two spins of one block
            groups = sampler._path().groups
            members = torch.cat(groups)
            self.assertEqual(sorted(members.tolist()), list(range(n_retained)), kind)
            block_of = torch.empty(model.n_nodes, dtype=torch.long).fill_(-1)
            for k, group in enumerate(groups):
                block_of[sampler._retained[group]] = k
            same = (block_of[model.edge_idx_i] == block_of[model.edge_idx_j])
            self.assertFalse((same & (block_of[model.edge_idx_i] >= 0)).any(), kind)

    def test_sweep_leaves_every_rung_invariant(self):
        # Chains started from exact samples of the path at beta, swept once at beta, are still
        # samples of the path at beta: the sweep of every layout, with a base model
        generator = torch.Generator().manual_seed(2)
        for kind in KINDS:
            model = build(kind)
            base = 0.5 * torch.randn(model.n_visible, generator=generator)
            sampler = ParallelTemperingSampler(model, betas=[0.0, 0.6, 1.0], base=base, seed=3)
            path = sampler._path()
            for beta in (0.6, 1.0):
                states, probabilities, _ = exact_law(model, beta, base)
                rows = torch.multinomial(probabilities, 40000, replacement=True, generator=generator)
                v = states[rows][:, sampler._retained].clone()
                hidden = path.sweep(
                    v, torch.tensor(beta), path.terms(v)[2], sampler._rng(v.device)
                )
                joint = torch.empty(40000, model.n_nodes)
                joint[:, sampler._retained], joint[:, sampler._summed] = v, hidden
                # 40000 samples of at most 128 states: the distance of an exact sample is
                # about 0.02
                self.assertLess(total_variation(joint, probabilities), 0.05, f"{kind} {beta}")


class TestParallelTemperingSampler(unittest.TestCase):
    def test_construction(self):
        model = build("restricted")
        sampler = ParallelTemperingSampler(model, betas=tempering_ladder(4, 1), num_chains=6, seed=0)
        self.assertIsInstance(sampler, BlockSampler)
        self.assertEqual((5, 6, 7), tuple(sampler.state.shape))
        self.assertEqual(6, sampler.num_chains)
        self.assertIsInstance(sampler.betas, tuple)
        self.assertEqual(sampler.betas, tuple(tempering_ladder(4, 1).tolist()))
        self.assertEqual((sampler.betas[0], sampler.betas[1], sampler.betas[-1]), (0.0, 1 / 6, 1.0))
        self.assertIsNone(sampler.base)
        self.assertTrue((sampler.state.abs() == 1).all())
        self.assertEqual((6, 7), tuple(sampler.sample().shape))
        self.assertEqual((5, 6, 7), tuple(sampler.state.shape))
        default = ParallelTemperingSampler(model)
        self.assertEqual(default.betas, tuple(tempering_ladder().tolist()))
        self.assertEqual((36, 1, 7), tuple(default.state.shape))

        with self.subTest("Every replica starts from the given chains"):
            start = every_state(7)[[3, 77, 120]]
            sampler = ParallelTemperingSampler(model, betas=[0.0, 0.5, 1.0], num_chains=3,
                                               initial_states=start)
            torch.testing.assert_close(sampler.state, start.expand(3, 3, 7))

        with self.subTest("The visible units start from the base model"):
            # a bias of 20 holds a spin at -1, one of -20 at +1
            base = torch.tensor([20.0, -20.0, 20.0, -20.0])
            sampler = ParallelTemperingSampler(model, betas=[0.0, 1.0], base=base, num_chains=5)
            torch.testing.assert_close(sampler.base, base)
            expected = torch.tensor([-1.0, 1.0, -1.0, 1.0]).expand(2, 5, 4)
            torch.testing.assert_close(sampler.state[..., model.visible_idx], expected)

        with self.subTest("Inverse temperatures beyond the model's"):
            sampler = ParallelTemperingSampler(model, betas=[0.0, 0.5, 1.0, 1.5], num_chains=2)
            self.assertEqual(2, sampler._target)
            self.assertEqual((2, 7), tuple(sampler.sample().shape))

        with self.subTest("The arguments are copied"):
            # the ladder, the base model and the initial states are the sampler's own: changing
            # the caller's tensors afterwards, or sampling, changes neither side
            betas, base = tempering_ladder(6, 0), torch.full((4,), 0.3)
            start = torch.ones(3, 7)
            sampler = ParallelTemperingSampler(model, betas=betas, base=base, num_chains=3,
                                               initial_states=start, seed=0)
            sampler.sample(sweeps=3)
            self.assertTrue(torch.equal(start, torch.ones(3, 7)))
            betas.mul_(3)
            base.zero_()
            self.assertEqual(sampler.betas, tuple(tempering_ladder(6, 0).tolist()))
            torch.testing.assert_close(sampler.base, torch.full((4,), 0.3))

        with self.subTest("A model whose units are all hidden"):
            hidden = GRBM(range(3), [], hidden_nodes=[0, 1, 2], linear=torch.full((3,), 20.0))
            sampler = ParallelTemperingSampler(hidden, betas=[0.0, 1.0], num_chains=5, seed=0)
            torch.testing.assert_close(sampler.sample(sweeps=2), -torch.ones(5, 3))

    def test_validation(self):
        model = build("restricted")
        with self.assertRaisesRegex(TypeError, "GraphRestrictedBoltzmannMachine"):
            ParallelTemperingSampler(GraphIndex(model.nodes, model.edges))
        for bad, message in (
            ([0.0, 0.5], "include 1"),
            ([1.0], "at least two"),
            ([0.0, 0.5, 0.5, 1.0], "increasing"),
            ([1.0, 0.0], "increasing"),
            ([-0.5, 1.0], "non-negative"),
            ([0.0, math.nan, 1.0], "finite"),
            (torch.ones(2, 2), "one dimension"),
        ):
            with self.assertRaisesRegex(ValueError, message, msg=str(bad)):
                ParallelTemperingSampler(model, betas=bad)
        with self.assertRaisesRegex(ValueError, r"4 finite linear biases \(one per visible unit\)"):
            ParallelTemperingSampler(model, base=torch.zeros(7))
        with self.assertRaisesRegex(ValueError, "finite linear biases"):
            ParallelTemperingSampler(model, base=torch.tensor([0.0, math.inf, 0.0, 0.0]))
        # beyond the model, the path with a base model is not the model at another scale
        with self.assertRaisesRegex(ValueError, "above 1 need the uniform base model"):
            ParallelTemperingSampler(model, betas=[0.0, 1.0, 2.0], base=torch.zeros(4))
        for call in (
            lambda sampler: sampler.sample(sweeps=0),
            lambda sampler: sampler.sample(torch.full((1, 7), torch.nan), sweeps=0),
            lambda sampler: sampler.sample_biases(model.linear, model.quadratic, sweeps=0),
        ):
            with self.assertRaisesRegex(ValueError, "`sweeps` should be a positive integer"):
                call(ParallelTemperingSampler(model))
        with self.assertRaisesRegex(ValueError, "positive integer"):
            ParallelTemperingSampler(model, num_chains=0)
        # the replicas give one sample per chain: a number of samples is not ignored
        with self.assertRaisesRegex(ValueError, r"one sample per chain \(3 here\)"):
            ParallelTemperingSampler(model, num_chains=3).sample(num_samples=2)

    def test_exchange_uses_the_exact_acceptance_probabilities(self):
        # With the uniform draws of the acceptance test fixed at 1/2, neighbouring replicas
        # exchange their retained spins exactly where the Metropolis ratio of the free energies
        # of the path, computed by enumeration, exceeds 1/2
        betas = [0.0, 0.4, 0.7, 1.0]
        for kind in KINDS:
            model = build(kind)
            base = 0.5 * torch.randn(model.n_visible, generator=torch.Generator().manual_seed(4))
            sampler = ParallelTemperingSampler(model, betas=betas, base=base, num_chains=64, seed=5)
            # the replicas start from the same chains: give each its own states to exchange
            generator = torch.Generator().manual_seed(6)
            sampler.state.copy_(2.0 * torch.randint(0, 2, sampler.state.shape, generator=generator) - 1)
            retained = sampler._retained
            states = every_state(model.n_nodes)
            groups = code(states[:, retained])

            def free_energy(v: torch.Tensor, beta: float) -> torch.Tensor:
                with torch.no_grad():
                    tilt = states[:, model.visible_idx] @ base
                    exponent = (-(1 - beta) * tilt - beta * model(states)).double()
                table = torch.zeros(2 ** retained.numel(), dtype=torch.float64)
                for g in groups.unique():
                    table[g] = -torch.logsumexp(exponent[groups == g], 0)
                return table[code(v)]

            exchanged = []
            for sweep, pairs in ((0, ((0, 1), (2, 3))), (1, ((1, 2),))):
                sampler._sweeps = sweep
                path = sampler._path()
                v = sampler.state[..., retained].clone()
                before = v.clone()
                with unittest.mock.patch(
                    "torch.rand", side_effect=lambda shape, **kwargs: torch.full(shape, 0.5, dtype=kwargs["dtype"])
                ):
                    sampler._exchange(
                        path, v, path.terms(v), torch.tensor(betas, dtype=torch.float64)
                    )
                expected = before.clone()
                for low, high in pairs:
                    log_ratio = (
                        free_energy(before[low], betas[low]) + free_energy(before[high], betas[high])
                        - free_energy(before[high], betas[low]) - free_energy(before[low], betas[high])
                    )
                    swap = (log_ratio > math.log(0.5)).unsqueeze(-1)
                    exchanged.append(swap)
                    expected[low] = torch.where(swap, before[high], before[low])
                    expected[high] = torch.where(swap, before[low], before[high])
                torch.testing.assert_close(v, expected, msg=f"{kind} sweep {sweep}")
            # the fixture exercises both outcomes
            exchanged = torch.cat(exchanged)
            self.assertTrue(exchanged.any() and not exchanged.all(), kind)

    def test_converges_on_the_model(self):
        # The replica at unit inverse temperature samples the model: the states of all nodes at
        # every layout, with a base model; and a replica in between samples the path there
        generator = torch.Generator().manual_seed(6)
        for kind in KINDS:
            model = build(kind)
            base = 0.5 * torch.randn(model.n_visible, generator=generator)
            sampler = ParallelTemperingSampler(
                model, betas=[0.0, 0.3, 0.6, 1.0], base=base, num_chains=4000, seed=7
            )
            sampler.sample(sweeps=100)
            samples, between = [], []
            for _ in range(10):
                samples.append(sampler.sample(sweeps=5))
                between.append(sampler.state[2, :, sampler._retained].clone())
            _, probabilities, _ = exact_law(model)
            # an exact sample of 40000 rows sits at a distance of about 0.02; the ten samples
            # of a chain are dependent, hence the wider bound (the worst of 32 seeded runs was
            # 0.017)
            self.assertLess(total_variation(torch.cat(samples), probabilities), 0.05, kind)
            with self.subTest("A replica between the base model and the model", kind=kind):
                states, probabilities, _ = exact_law(model, 0.6, base)
                marginal = torch.zeros(2 ** sampler._retained.numel(), dtype=torch.float64)
                marginal.index_add_(0, code(states[:, sampler._retained]), probabilities)
                self.assertLess(total_variation(torch.cat(between), marginal), 0.05, kind)

    def test_crosses_between_modes(self):
        # Fourteen spins that agree, under a small field: two modes of unequal weights with no
        # cheap path between them. Chains that all start in the lighter mode stay there under
        # block-Gibbs sampling; parallel tempering finds the weights of the modes
        n = 14
        edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
        model = GRBM(range(n), edges, linear=torch.full((n,), 0.035),
                     quadratic=torch.full((len(edges),), -0.3))
        states, probabilities, _ = exact_law(model)
        lighter = float(probabilities[states.mean(1) > 0].sum())
        self.assertTrue(0.2 < lighter < 0.35)
        start = torch.ones(1000, n)
        gibbs = BlockSampler(model, num_chains=1000, schedule=[1.0] * 300,
                             initial_states=start, seed=8)
        self.assertGreater(float((gibbs.sample().mean(1) > 0).float().mean()), 0.99)
        tempered = ParallelTemperingSampler(model, betas=tempering_ladder(12, 2), num_chains=1000,
                                            initial_states=start, seed=9)
        share = float((tempered.sample(sweeps=300).mean(1) > 0).float().mean())
        # the standard error of the share of 1000 independent chains is 0.014
        self.assertAlmostEqual(share, lighter, delta=0.07)
        self.assertGreater(float(tempered.swap_rates.min()), 0.2)
        self.assertGreater(tempered.round_trips, 1.0)

    def test_follows_the_biases_of_the_model(self):
        # Every call reads the current biases: fields of 20 on every spin leave no chain of the
        # model's replica a spin at +1
        model = build("lateral")
        sampler = ParallelTemperingSampler(model, betas=[0.0, 0.5, 1.0], num_chains=50, seed=10)
        sampler.sample(sweeps=3)
        model.set_linear(torch.full((7,), 20.0))
        model.set_quadratic(torch.zeros(model.n_edges))
        torch.testing.assert_close(sampler.sample(), -torch.ones(50, 7))

    def test_statistics(self):
        # A model without biases: every replica samples the uniform distribution, so every
        # proposed exchange is accepted and the states travel along the ladder at full speed
        model = GRBM(range(4), [(0, 1), (1, 2), (2, 3)], init_temperature=math.inf)
        sampler = ParallelTemperingSampler(model, betas=[0.0, 0.5, 1.0], num_chains=8, seed=11)
        self.assertTrue(sampler.swap_rates.isnan().all())
        self.assertEqual(0.0, sampler.round_trips)
        sampler.sample()  # proposes the pair (0, 1) only
        self.assertEqual([1.0], sampler.swap_rates[:1].tolist())
        self.assertTrue(sampler.swap_rates[1].isnan())
        sampler.sample(sweeps=39)
        self.assertEqual([1.0, 1.0], sampler.swap_rates.tolist())
        # a state crosses the two pairs of the ladder in two sweeps, and returns in two more
        self.assertGreater(sampler.round_trips, 5.0)
        sampler.reset_statistics()
        self.assertTrue(sampler.swap_rates.isnan().all())
        self.assertEqual(0.0, sampler.round_trips)

        with self.subTest("Round trips are journeys to the model's replica, whatever lies beyond"):
            # an inverse temperature of 60 beyond the model's: its replica is frozen and hardly
            # ever exchanges with the model's, which is fed from the base model all the same
            edges = [(i, j) for i in range(10) for j in range(i + 1, 10)]
            weak = GRBM(range(10), edges, linear=torch.zeros(10), quadratic=torch.full((45,), -0.05))
            trips = []
            for betas in ([0.0, 0.5, 1.0], [0.0, 0.5, 1.0, 60.0]):
                sampler = ParallelTemperingSampler(weak, betas=betas, num_chains=200, seed=12)
                sampler.sample(sweeps=100)
                trips.append(sampler.round_trips)
            self.assertLess(float(sampler.swap_rates[-1]), 0.1)
            # about 40 round trips in 100 sweeps, with and without the frozen replica
            self.assertGreater(min(trips), 30.0)
            self.assertAlmostEqual(trips[0], trips[1], delta=3.0)

        with self.subTest("A ladder cut in two: no exchanges, no round trips"):
            # couplings of 5 between all pairs: a replica at beta = 1 holds aligned states, one
            # at 0 independent ones, and they never exchange
            edges = [(i, j) for i in range(8) for j in range(i + 1, 8)]
            cold = GRBM(range(8), edges, linear=torch.zeros(8), quadratic=torch.full((28,), -5.0))
            sampler = ParallelTemperingSampler(cold, betas=[0.0, 1.0], num_chains=64, seed=12)
            sampler.sample(sweeps=20)  # the chains of the model align
            sampler.reset_statistics()
            sampler.sample(sweeps=40)
            # an independent state is aligned, and exchanged, once in 2^7 times
            self.assertLess(float(sampler.swap_rates[0]), 0.05)
            self.assertLess(sampler.round_trips, 0.1)

    def test_conditional_sampling_is_the_block_samplers(self):
        # Partially observed spins are completed by block-Gibbs updates at unit inverse
        # temperature, without the replicas
        model = build("restricted")
        sampler = ParallelTemperingSampler(model, betas=[0.0, 1.0], num_chains=4, seed=13)
        state = sampler.state.clone()
        observations = every_state(4)[[1, 6, 11]]
        completed = sampler.complete(observations, num_samples=5)
        self.assertEqual((3, 5, 7), tuple(completed.shape))
        torch.testing.assert_close(
            completed[..., model.visible_idx], observations.unsqueeze(1).expand(3, 5, 4)
        )
        self.assertTrue((completed.abs() == 1).all())
        torch.testing.assert_close(sampler.state, state)
        biased = sampler.sample_biases(torch.full((2, 7), 20.0), torch.zeros(2, model.n_edges),
                                       num_samples=3)
        torch.testing.assert_close(biased, -torch.ones(2, 3, 7))
        torch.testing.assert_close(sampler.state, state)

        with self.subTest("`sweeps` is the number of block-Gibbs sweeps of these calls too"):
            # hidden units that are adjacent are not completed exactly by one sweep
            connected = build("connected")
            sampler = ParallelTemperingSampler(connected, betas=[0.0, 1.0], num_chains=4, seed=13)
            with unittest.mock.patch.object(sampler, "_step", wraps=sampler._step) as step:
                sampler.complete(observations)
                self.assertEqual(1, step.call_count)
                sampler.complete(observations, num_samples=2, sweeps=6)
                self.assertEqual(1 + 6, step.call_count)
                sampler.sample_biases(connected.linear, connected.quadratic, sweeps=4)
                self.assertEqual(1 + 6 + 4, step.call_count)

    def test_seeds_and_state_dict(self):
        model = build("lateral")
        kwargs = dict(betas=[0.0, 0.5, 1.0], num_chains=5)
        first = ParallelTemperingSampler(model, seed=14, **kwargs)
        second = ParallelTemperingSampler(model, seed=14, **kwargs)
        torch.testing.assert_close(first.sample(sweeps=4), second.sample(sweeps=4))
        self.assertFalse(torch.equal(
            first.sample(sweeps=4), ParallelTemperingSampler(model, seed=15, **kwargs).sample(sweeps=4)
        ))
        # the chains of every replica are saved; what the constructor derives is not
        state = first.state_dict()
        self.assertEqual({"state", "model.linear", "model.quadratic"}, set(state))
        self.assertEqual((3, 5, 7), tuple(state["state"].shape))
        restored = ParallelTemperingSampler(build("lateral", seed=1), seed=16, **kwargs)
        restored.load_state_dict(state)
        torch.testing.assert_close(restored.state, first.state)
        torch.testing.assert_close(restored.model.quadratic, model.quadratic)
        # the ladder is exact in every dtype the sampler is converted to
        for convert in (torch.nn.Module.double, torch.nn.Module.half, torch.nn.Module.float):
            self.assertEqual(convert(restored).betas, (0.0, 0.5, 1.0))
        self.assertEqual((5, 7), tuple(restored.sample(sweeps=2).shape))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda(self):
        model = build("lateral")
        base = torch.tensor([0.3, -0.2, 0.1, 0.0])
        sampler = ParallelTemperingSampler(model, betas=[0.0, 0.5, 1.0], base=base,
                                           num_chains=2000, seed=17).cuda()
        self.assertEqual("cuda", model.linear.device.type)
        samples = sampler.sample(sweeps=60)
        self.assertEqual("cuda", samples.device.type)
        self.assertEqual("cuda", sampler.swap_rates.device.type)
        _, probabilities, _ = exact_law(model.cpu())
        self.assertLess(total_variation(samples.cpu(), probabilities), 0.1)


class TestAnnealedImportanceSampling(unittest.TestCase):
    def test_exact_without_couplings(self):
        # Independent spins, with the base model at the model's own biases on the visible
        # units: every state has the same weight, the ratio of the two partition functions,
        # so the estimate is exact whatever the chains do
        nodes = list("abcdef")
        linear = torch.tensor([0.3, -0.7, 0.2, 1.1, -0.4, 0.6])
        for hidden in (None, ["b", "e"]):
            model = GRBM(nodes, [("a", "b"), ("c", "d"), ("e", "f")], hidden,
                         linear=linear, quadratic=torch.zeros(3))
            estimate = annealed_importance_sampling(
                model, betas=torch.linspace(0, 1, 7), num_chains=9,
                base=linear[model.visible_idx], seed=0,
            )
            self.assertIsInstance(estimate, PartitionEstimate)
            self.assertEqual((9,), tuple(estimate.log_weights.shape))
            self.assertEqual(torch.float64, estimate.log_partition.dtype)
            exact = float(torch.log(2 * torch.cosh(linear.double())).sum())
            self.assertAlmostEqual(float(estimate.log_partition), exact, places=5)
            self.assertLess(float(estimate.log_weights.std()), 1e-5)

    def test_one_step_is_importance_sampling(self):
        # Without intermediate inverse temperatures the weights are those of plain importance
        # sampling from the base model, exp(F_0(v) - F_1(v)): their exact mean over the base
        # model, by enumeration, is the ratio of the partition functions
        for kind in KINDS:
            model = build(kind)
            _, _, log_partition = exact_law(model)
            estimate = annealed_importance_sampling(
                model, betas=[0.0, 1.0], num_chains=50000, seed=1
            )
            # the weights of the uniform base model against these models are spread widely
            # (the worst error of 32 seeded runs was 0.033); a wrong weight is off by far more
            self.assertAlmostEqual(float(estimate.log_partition), log_partition, delta=0.1, msg=kind)
            self.assertAlmostEqual(
                float(torch.logsumexp(estimate.log_weights, 0)) - math.log(50000),
                float(estimate.log_partition), places=10,
            )

    def test_estimates_the_partition_function(self):
        generator = torch.Generator().manual_seed(2)
        for kind in KINDS:
            model = build(kind, seed=3)
            _, _, log_partition = exact_law(model)
            base = 0.3 * torch.randn(model.n_visible, generator=generator)
            for given in (None, base):
                estimate = annealed_importance_sampling(
                    model, betas=torch.linspace(0, 1, 200), num_chains=1000, base=given, seed=4
                )
                # 200 inverse temperatures leave the log weights a spread of about 0.1 to 0.2,
                # and their mean over 1000 chains an error below 0.01
                self.assertAlmostEqual(
                    float(estimate.log_partition), log_partition, delta=0.05, msg=f"{kind} {given}"
                )
                self.assertLess(float(estimate.log_weights.std()), 0.5, kind)

    def test_log_likelihood(self):
        # With the estimate, the log likelihood of observations is minus their free energy
        # minus log Z
        model = build("lateral", seed=5)
        states, probabilities, _ = exact_law(model)
        visible = torch.zeros(2 ** 4, dtype=torch.float64).index_add_(
            0, code(states[:, model.visible_idx]), probabilities
        )
        observations = every_state(4)
        estimate = annealed_importance_sampling(
            model, betas=torch.linspace(0, 1, 300), num_chains=1000, seed=6
        )
        with torch.no_grad():
            log_likelihood = -model.free_energy(observations).double() - estimate.log_partition
        torch.testing.assert_close(log_likelihood, visible.log(), rtol=0, atol=0.05)

    def test_validation(self):
        model = build("restricted")
        with self.assertRaisesRegex(TypeError, "GraphRestrictedBoltzmannMachine"):
            annealed_importance_sampling(GraphIndex(model.nodes, model.edges))
        for bad, message in (
            ([0.1, 1.0], "start at 0"),
            ([0.0, 0.9], "end at 1"),
            ([0.0, 0.5, 0.5, 1.0], "increasing"),
            ([0.0], "at least two"),
        ):
            with self.assertRaisesRegex(ValueError, message, msg=str(bad)):
                annealed_importance_sampling(model, betas=bad)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            annealed_importance_sampling(model, num_chains=0)
        with self.assertRaisesRegex(ValueError, "one per visible unit"):
            annealed_importance_sampling(model, base=torch.zeros(7))
        # the arguments come in the order of the sampler's: the model, the ladder, the base model
        estimate = annealed_importance_sampling(model, [0.0, 0.5, 1.0], torch.zeros(4), num_chains=3)
        self.assertEqual((3,), tuple(estimate.log_weights.shape))
        with self.assertRaisesRegex(ValueError, "not a valid colouring"):
            annealed_importance_sampling(model, colouring=lambda node: 0)

    def test_seed(self):
        model = build("connected")
        kwargs = dict(betas=torch.linspace(0, 1, 20), num_chains=30)
        first = annealed_importance_sampling(model, seed=7, **kwargs)
        again = annealed_importance_sampling(model, seed=7, **kwargs)
        other = annealed_importance_sampling(model, seed=8, **kwargs)
        torch.testing.assert_close(first.log_weights, again.log_weights)
        self.assertFalse(torch.equal(first.log_weights, other.log_weights))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda(self):
        model = build("restricted", seed=9)
        _, _, log_partition = exact_law(model)
        estimate = annealed_importance_sampling(
            model.cuda(), betas=torch.linspace(0, 1, 100), num_chains=1000, seed=10
        )
        self.assertEqual("cuda", estimate.log_weights.device.type)
        self.assertAlmostEqual(float(estimate.log_partition), log_partition, delta=0.05)


if __name__ == "__main__":
    unittest.main()
