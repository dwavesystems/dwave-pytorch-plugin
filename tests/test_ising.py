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
"""Tests of the Ising layer, its statistics and the gradient estimator behind them.

The estimator is tested exactly: on a three-node model every set of ``M`` samples is enumerated,
so the expectation of the estimated gradient is computed exactly and compared with the gradient of
the exact expectation, obtained by autograd through the enumerated probabilities."""

import itertools
import unittest

import torch
from dimod import BQM, ExactSolver

from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine as GRBM
from dwave.plugins.torch.nn import Ising, Mean, SquaredMMD
from dwave.plugins.torch.nn.functional import expectation, leave_one_out
from dwave.plugins.torch.nn.functional import maximum_mean_discrepancy_loss as mmd_loss
from dwave.plugins.torch.pseudolikelihood import fit_inverse_temperature
from dwave.plugins.torch.samplers import BlockSampler, DimodSampler, to_bqm
from dwave.samplers import SimulatedAnnealingSampler as Neal
from dwave.system.temperatures import maximum_pseudolikelihood_temperature as mple
from tests.helper_functions import randspins

# ---------------------------------------------------------------- exact enumeration ------------

GRAPH = GraphIndex("abc", [("a", "b"), ("b", "c"), ("a", "c")])
CONFIGURATIONS = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)), dtype=torch.float64)


def biases(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    linear = (0.7 * torch.randn(3, generator=generator, dtype=torch.float64)).requires_grad_()
    quadratic = (0.7 * torch.randn(3, generator=generator, dtype=torch.float64)).requires_grad_()
    return linear, quadratic


def sample_sets(n_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    """All sets of ``n_samples`` configurations, and the indices of their configurations."""
    idx = torch.tensor(list(itertools.product(range(len(CONFIGURATIONS)), repeat=n_samples)))
    return CONFIGURATIONS[idx], idx


def boltzmann_probabilities(model: GraphIndex, **biases: torch.Tensor) -> torch.Tensor:
    """The probabilities of the eight configurations under the energy of ``model``."""
    return torch.softmax(-model.energy(CONFIGURATIONS, **biases), 0)


def exact_gradient(linear, quadratic, statistic, n_samples, weights, *inputs):
    """The gradient of the exact expectation of ``weights @ statistic`` over sets of ``n_samples``
    samples, by autograd through the enumerated probabilities (the statistic is constant)."""
    sets, idx = sample_sets(n_samples)
    probabilities = boltzmann_probabilities(GRAPH, linear=linear, quadratic=quadratic)[idx].prod(-1)
    with torch.no_grad():
        values = statistic(sets, *inputs) @ weights
    return torch.autograd.grad((probabilities * values).sum(), (linear, quadratic))


def mean_estimated_gradient(linear, quadratic, statistic, n_samples, weights, *inputs):
    """The exact expectation of the gradient estimated by ``expectation``, over all sample sets."""
    sets, idx = sample_sets(n_samples)
    with torch.no_grad():
        probabilities = boltzmann_probabilities(GRAPH, linear=linear, quadratic=quadratic)
        probabilities = probabilities[idx].prod(-1)
    values = expectation(GRAPH, sets, statistic, *inputs, linear=linear, quadratic=quadratic) @ weights
    return torch.autograd.grad((probabilities * values).sum(), (linear, quadratic))


def relative_error(estimate, exact) -> float:
    return max((a - b).norm().item() / b.norm().item() for a, b in zip(estimate, exact))


def kappa3(a, b, c):
    """A symmetric kernel of three arguments."""
    return torch.exp(-(((a - b) ** 2).sum(-1) + ((b - c) ** 2).sum(-1) + ((c - a) ** 2).sum(-1)) / 8)


class DegreeThree(torch.nn.Module):
    """A U-statistic of degree three: the mean of ``kappa3`` over all triples of samples."""

    def forward(self, spins):
        triples = itertools.combinations(range(spins.shape[-2]), 3)
        values = [kappa3(spins[..., a, :], spins[..., b, :], spins[..., c, :]) for a, b, c in triples]
        return torch.stack(values, -1).mean(-1, keepdim=True)


def gaussian_kernel(rows, others):
    """The Gaussian kernel of the battery, exp(-d / sqrt(N)) at the real distance d."""
    n = rows.shape[-1]
    return torch.exp(-((n - rows @ others.mT) / 2) / n ** 0.5)


class BiasedMMD(torch.nn.Module):
    """The biased (V-statistic) squared MMD, which is symmetric but not a U-statistic."""

    def forward(self, spins, reference):
        reference = reference.expand(*spins.shape[:-2], *reference.shape[-2:])
        return (gaussian_kernel(spins, spins).mean((-2, -1))
                - 2 * gaussian_kernel(spins, reference).mean((-2, -1))
                + gaussian_kernel(reference, reference).mean((-2, -1))).unsqueeze(-1)


class ExpMean(torch.nn.Module):
    """A nonlinear function of a sample mean, symmetric but not a U-statistic."""

    def forward(self, spins):
        return torch.exp(spins[..., 0].mean(-1)).unsqueeze(-1)


class Scale(torch.nn.Module):
    """A per-sample transform with a parameter."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))

    def forward(self, spins):
        return self.scale * spins


class TiedModel(GraphIndex):
    """A model of another class: a graph module whose biases are tied, with one field for all
    nodes and one coupling for all edges."""

    def __init__(self, nodes, edges):
        super().__init__(nodes, edges)
        self.field = torch.nn.Parameter(torch.tensor(0.3, dtype=torch.float64))
        self.coupling = torch.nn.Parameter(torch.tensor(-0.4, dtype=torch.float64))

    @property
    def linear(self):
        return self.field.expand(self.n_nodes)

    @property
    def quadratic(self):
        return self.coupling.expand(self.n_edges)


class ThreeBodyModel(GraphIndex):
    """A model with an energy of its own: that of its biases plus the product of the three
    spins, weighted by a parameter that the graph does not know."""

    def __init__(self, nodes, edges):
        super().__init__(nodes, edges)
        self.linear = torch.nn.Parameter(torch.tensor([0.3, -0.5, 0.2], dtype=torch.float64))
        self.quadratic = torch.nn.Parameter(torch.tensor([0.4, -0.3, 0.6], dtype=torch.float64))
        self.cubic = torch.nn.Parameter(torch.tensor(0.7, dtype=torch.float64))

    def energy(self, spins, *, linear=None, quadratic=None):
        pairwise = super().energy(spins, linear=linear, quadratic=quadratic)
        return pairwise + self.cubic * spins.to(pairwise.dtype).prod(-1)


REFERENCE = torch.tensor([[0.8, -0.9, 1.0], [-1.0, 1.0, 0.7]], dtype=torch.float64)


class TestMean(unittest.TestCase):
    def test_value_and_leave_one_out(self):
        spins = randspins(2, 5, 3, seed=1)
        mean = Mean()
        torch.testing.assert_close(mean(spins), spins.mean(-2))
        with self.subTest("The closed-form leave-one-out values are the means of the other samples"):
            generic = leave_one_out(lambda s: s.mean(-2), spins)
            torch.testing.assert_close(mean.leave_one_out(spins), generic)
            self.assertEqual((2, 5, 3), tuple(generic.shape))

    def test_transform(self):
        spins = randspins(2, 5, 3, seed=2)
        with self.subTest("A bound method of a graph is a transform"):
            mean = Mean(GRAPH.sufficient_statistics)
            torch.testing.assert_close(mean(spins), GRAPH.sufficient_statistics(spins).mean(-2))
            self.assertEqual((2, 6), tuple(mean(spins).shape))
        with self.subTest("A module is a submodule whose parameters are exposed"):
            scale = Scale()
            mean = Mean(scale)
            self.assertIs(scale, dict(mean.named_children())["transform"])
            self.assertEqual(1, len(list(mean.parameters())))
        with self.subTest("Further inputs reach the transform"):
            mean = Mean(lambda s, shift: s + shift)
            torch.testing.assert_close(mean(spins, torch.tensor(1.0)), spins.mean(-2) + 1)

    def test_sufficient_statistics_of_graph(self):
        spins = randspins(4, 3, seed=3)
        expected = torch.cat([spins, spins[:, [0, 1, 0]] * spins[:, [1, 2, 2]]], -1)
        torch.testing.assert_close(GRAPH.sufficient_statistics(spins), expected)
        linear, quadratic = torch.randn(3), torch.randn(3)
        torch.testing.assert_close(
            GRAPH.sufficient_statistics(spins) @ torch.cat([linear, quadratic]),
            GRAPH.energy(spins, linear=linear, quadratic=quadratic),
        )
        with self.subTest("Their mean over the samples is the moments of the graph"):
            torch.testing.assert_close(Mean(GRAPH.sufficient_statistics)(spins), GRAPH.moments(spins))

    def test_validation(self):
        mean, spins = Mean(), randspins(5, 3, seed=4)
        for method in (mean, mean.per_sample, mean.leave_one_out):
            with self.subTest(method=getattr(method, "__name__", "forward")):
                with self.assertRaisesRegex(ValueError, "spins must have at least 2 dimension"):
                    method(spins[0])
                with self.assertRaisesRegex(ValueError, "these are bits"):
                    method((spins + 1) / 2)
                with self.assertRaisesRegex(ValueError, "spins must have a floating dtype"):
                    method(spins.long())
                with self.assertRaisesRegex(TypeError, "spins must be a torch.Tensor, got list"):
                    method(spins.tolist())
        with self.subTest("One sample leaves none when it is left out"):
            with self.assertRaisesRegex(ValueError, "At least 2 samples"):
                mean.leave_one_out(spins[:1])
            with self.assertRaisesRegex(ValueError, "At least two samples are required to leave"):
                leave_one_out(lambda s: s.mean(-2), spins[:1])
        with self.subTest("The function checks the samples of a statistic that does not"):
            with self.assertRaisesRegex(ValueError, "these are bits"):
                leave_one_out(lambda s: s.mean(-2), (spins + 1) / 2)
            with self.assertRaisesRegex(ValueError, "spins must have at least 2 dimension"):
                leave_one_out(lambda s: s.mean(-2), spins[0])


class TestSquaredMMD(unittest.TestCase):
    def test_matches_functional(self):
        # One value per profile: [0] the Gaussian headline, [k] the order-k kernel
        spins = randspins(5, 3, seed=4).double()
        statistic = SquaredMMD()
        self.assertEqual((4,), tuple(statistic(spins, REFERENCE).shape))
        torch.testing.assert_close(statistic(spins, REFERENCE), mmd_loss(spins, REFERENCE))
        with self.subTest("Batches of sample sets, one reference sample for all"):
            batch = randspins(2, 5, 3, seed=5).double()
            values = statistic(batch, REFERENCE)
            self.assertEqual((2, 4), tuple(values.shape))
            for b in range(2):
                torch.testing.assert_close(values[b], mmd_loss(batch[b], REFERENCE))
        with self.subTest("One reference sample per set"):
            references = torch.stack([REFERENCE, -REFERENCE])
            values = statistic(batch, references)
            for b in range(2):
                torch.testing.assert_close(values[b], mmd_loss(batch[b], references[b]))
        with self.subTest("Kernel weights make the headline the alpha row"):
            alpha = torch.tensor([0.5, 0.2, 0.3], dtype=torch.float64)
            weighted = SquaredMMD(alpha)(batch, REFERENCE)
            torch.testing.assert_close(weighted[:, 1:], values[:, 1:] * 0 + statistic(batch, REFERENCE)[:, 1:])
            torch.testing.assert_close(weighted[:, 0], statistic(batch, REFERENCE)[:, 1:] @ alpha)

    def test_two_dtypes_are_scored_in_the_wider_one(self):
        # float32 samples of a model against a float64 reference and float64 kernel weights
        spins = randspins(2, 6, 3, seed=7)
        self.assertEqual(torch.float32, spins.dtype)
        alpha = torch.tensor([0.5, 0.2, 0.3], dtype=torch.float64)
        for statistic in (SquaredMMD(), SquaredMMD(alpha)):
            with self.subTest(alpha=statistic.alpha):
                value = statistic(spins, REFERENCE)
                self.assertEqual(torch.float64, value.dtype)
                torch.testing.assert_close(value, statistic(spins.double(), REFERENCE))
                torch.testing.assert_close(
                    statistic.leave_one_out(spins, REFERENCE),
                    statistic.leave_one_out(spins.double(), REFERENCE),
                )
        with self.subTest("Through `expectation`, to the float32 biases of a model"):
            model = GRBM(GRAPH.nodes, GRAPH.edges)
            value = expectation(model, spins[0], SquaredMMD(alpha), REFERENCE)
            value[0].backward()
            self.assertEqual(torch.float32, model.quadratic.grad.dtype)
            self.assertTrue(bool(torch.isfinite(model.quadratic.grad).all()))

    def test_leave_one_out(self):
        spins = randspins(2, 6, 3, seed=6).double()
        for statistic in (SquaredMMD(), SquaredMMD(torch.tensor([0.5, 0.2, 0.3], dtype=torch.float64))):
            with self.subTest(alpha=statistic.alpha):
                generic = leave_one_out(lambda s, z: statistic(s, z), spins, REFERENCE)
                self.assertEqual((2, 6, 4), tuple(generic.shape))
                torch.testing.assert_close(statistic.leave_one_out(spins, REFERENCE), generic)

    def test_validation(self):
        statistic = SquaredMMD()
        with self.assertRaisesRegex(ValueError, "At least 2 samples"):
            statistic(randspins(1, 3).double(), REFERENCE)
        with self.assertRaisesRegex(ValueError, "At least 3 samples"):
            statistic.leave_one_out(randspins(2, 3).double(), REFERENCE)
        with self.assertRaisesRegex(ValueError, "At least two reference rows"):
            statistic(randspins(4, 3).double(), REFERENCE[:1])
        with self.assertRaisesRegex(ValueError, "reference must have one column for each of the 3"):
            statistic(randspins(4, 3).double(), REFERENCE[:, :2])
        with self.assertRaisesRegex(ValueError, r"reference must hold values in \[-1, 1\]"):
            statistic(randspins(4, 3).double(), 2 * REFERENCE)
        with self.assertRaisesRegex(ValueError, "reference must hold finite values"):
            statistic(randspins(4, 3).double(), REFERENCE * torch.nan)
        with self.assertRaisesRegex(ValueError, "spins must have a floating dtype"):
            statistic(randspins(4, 3).long(), REFERENCE)
        with self.assertRaisesRegex(TypeError, "reference must be a torch.Tensor, got list"):
            statistic(randspins(4, 3).double(), REFERENCE.tolist())
        with self.assertRaisesRegex(ValueError, "one weight per order"):
            SquaredMMD(torch.ones(2))(randspins(4, 3).double(), REFERENCE)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            SquaredMMD(-torch.ones(3))
        with self.subTest("One reference sample for all sets, or one per set"):
            batch = randspins(2, 5, 3, seed=5).double()
            with self.assertRaisesRegex(ValueError, r"reference must have shape \(R, 3\) or \(2, R, 3\)"):
                statistic(batch, torch.stack([REFERENCE] * 3))
            with self.assertRaisesRegex(ValueError, r"reference must have shape \(R, 3\) to go"):
                statistic(batch[0], torch.stack([REFERENCE] * 3))

    def test_bits_are_refused(self):
        # Bits lie in [-1, 1] like the soft spins that the statistic takes, and used to be
        # scored as such, as samples and as the reference
        statistic, spins = SquaredMMD(), randspins(6, 3, seed=6)
        data = randspins(8, 3, seed=7)
        for method in (statistic, statistic.leave_one_out):
            with self.assertRaisesRegex(ValueError, "reference must hold .* these are bits"):
                method(spins, (data + 1) / 2)
            with self.assertRaisesRegex(ValueError, "spins must hold .* these are bits"):
                method((spins + 1) / 2, data)
        with self.subTest("Through `expectation`, where the data are a further input"):
            with self.assertRaisesRegex(ValueError, "reference must hold .* these are bits"):
                expectation(GRBM(GRAPH.nodes, GRAPH.edges), spins, statistic, (data + 1) / 2)


class TestExpectation(unittest.TestCase):
    """Exact tests of the gradient estimator by enumeration of all sample sets."""

    def test_unbiased_for_means_and_u_statistics(self):
        # For a sample mean and for U-statistics the expectation over M samples equals the one over
        # M - 1 samples, and the estimator is unbiased for the gradient of both
        linear, quadratic = biases()
        cases = [
            ("mean spins", Mean(), 3, torch.tensor([0.3, -1.2, 0.5], dtype=torch.float64), ()),
            ("mean sufficient statistics", Mean(GRAPH.sufficient_statistics), 3,
             torch.arange(1.0, 7.0, dtype=torch.float64), ()),
            ("squared MMD (degree 2, every profile)", SquaredMMD(), 3,
             torch.tensor([1.0, 0.3, -0.7, 0.2], dtype=torch.float64), (REFERENCE,)),
            ("degree 3", DegreeThree(), 4, torch.ones(1, dtype=torch.float64), ()),
        ]
        for name, statistic, n_samples, weights, inputs in cases:
            with self.subTest(name):
                estimate = mean_estimated_gradient(linear, quadratic, statistic, n_samples, weights, *inputs)
                for m in (n_samples, n_samples - 1):
                    exact = exact_gradient(linear, quadratic, statistic, m, weights, *inputs)
                    self.assertLess(relative_error(estimate, exact), 1e-9, f"{name}, {m} samples")

    def test_symmetric_statistics_target_one_sample_fewer(self):
        # For any symmetric statistic the estimator is unbiased for the gradient of the expectation
        # over M - 1 samples, which differs from the one over M samples by the statistic's own bias
        linear, quadratic = biases(1)
        weights = torch.ones(1, dtype=torch.float64)
        for name, statistic, inputs in [("V-statistic", BiasedMMD(), (REFERENCE,)),
                                        ("nonlinear in a mean", ExpMean(), ())]:
            with self.subTest(name):
                estimate = mean_estimated_gradient(linear, quadratic, statistic, 3, weights, *inputs)
                self.assertLess(
                    relative_error(estimate, exact_gradient(linear, quadratic, statistic, 2, weights, *inputs)),
                    1e-9,
                )
                self.assertGreater(
                    relative_error(estimate, exact_gradient(linear, quadratic, statistic, 3, weights, *inputs)),
                    1e-3,
                )

    def test_covariance_form(self):
        # For a sample mean the gradient is the unbiased sample covariance of the transform with
        # the sufficient statistics, which the layer of an earlier release computed by hand
        spins = torch.tensor([[[-1, -1, -1], [-1, 1, 1], [1, 1, 1]],
                              [[1, -1, 1], [-1, -1, 1], [-1, -1, 1]]]).float().requires_grad_()
        transform = lambda s: torch.cat([s[..., [1]], s[..., [0, 1]] * s[..., [1, 2]]], -1)
        linear = torch.zeros((2, 3), requires_grad=True)
        quadratic = torch.zeros((2, 3), requires_grad=True)
        output = expectation(GRAPH, spins, Mean(transform), linear=linear, quadratic=quadratic)
        torch.testing.assert_close(output, torch.tensor([[1 / 3, 1 / 3, 1], [-1, 1 / 3, -1]]))
        (output ** 2).sum().backward()
        grads = []
        for b in range(2):
            t = spins[b].detach()
            stat = torch.hstack([t[..., [1]], t[..., [0, 1]] * t[..., [1, 2]]])
            sufficient = torch.hstack([t, t[..., [0, 1, 0]] * t[..., [1, 2, 2]]])
            grads.append(2 * output[b] @ (-torch.cat([stat, sufficient], -1).mT.cov()[:3, 3:]))
        grad = torch.vstack(grads)
        torch.testing.assert_close(grad[:, :3], linear.grad)
        torch.testing.assert_close(grad[:, 3:], quadratic.grad)
        with self.subTest("Spins receive no gradient"):
            self.assertIsNone(spins.grad)

    def test_gradients_of_statistic_parameters_and_inputs(self):
        linear, quadratic = biases(2)
        spins = randspins(4, 7, 3, seed=7).double()
        with self.subTest("A parameter of the transform receives the mean pathwise derivative"):
            scale = Scale()
            upstream = torch.randn(4, 3, dtype=torch.float64)
            output = expectation(GRAPH, spins, Mean(scale), linear=linear.detach().expand(4, 3),
                                 quadratic=quadratic.detach().expand(4, 3))
            grad, = torch.autograd.grad((output * upstream).sum(), scale.scale)
            torch.testing.assert_close(grad, (spins.mean(1) * upstream).sum())
        with self.subTest("The reference sample of the MMD receives its pathwise gradient"):
            reference = REFERENCE.clone().requires_grad_()
            statistic = SquaredMMD()
            output = expectation(GRAPH, spins, statistic, reference, linear=linear, quadratic=quadratic)
            through_layer, = torch.autograd.grad(output[..., 0].sum(), reference)
            direct, = torch.autograd.grad(statistic(spins, reference)[..., 0].sum(), reference)
            torch.testing.assert_close(through_layer, direct)
            self.assertIsNone(spins.grad)

    def test_boltzmann_machine_prior(self):
        # The functional takes a Boltzmann machine alone: the biases left out are its own, and
        # its parameters receive the MMD gradient
        prior = GRBM("abc", [("a", "b"), ("b", "c")], linear={"a": 0.2, "b": 0.0, "c": 0.0},
                     quadratic={("a", "b"): -0.5, ("b", "c"): 0.3})
        samples = BlockSampler(prior, num_chains=8, seed=0).sample()
        reference = randspins(5, 3, seed=8)
        loss = expectation(prior, samples, SquaredMMD(), reference)
        self.assertEqual((4,), tuple(loss.shape))
        loss[0].backward()
        self.assertTrue(prior.linear.grad.isfinite().all() and prior.quadratic.grad.isfinite().all())
        gradients = prior.linear.grad.clone(), prior.quadratic.grad.clone()

        with self.subTest("Its own biases given explicitly give the same value and gradient"):
            prior.zero_grad()
            explicit = expectation(prior, samples, SquaredMMD(), reference,
                                   linear=prior.linear, quadratic=prior.quadratic)
            torch.testing.assert_close(explicit, loss)
            explicit[0].backward()
            torch.testing.assert_close(prior.linear.grad, gradients[0])
            torch.testing.assert_close(prior.quadratic.grad, gradients[1])

        with self.subTest("Biases are keyword arguments: given by position, the call says so"):
            with self.assertRaisesRegex(TypeError, r"\(graph, spins, statistic, \*inputs\)"):
                expectation(prior, prior.linear, prior.quadratic, samples, SquaredMMD(), reference)

        with self.subTest("A graph without biases of its own needs them"):
            with self.assertRaisesRegex(TypeError, "no linear biases of its own"):
                expectation(GRAPH, samples, SquaredMMD(), reference)
            with self.assertRaisesRegex(TypeError, "no quadratic biases of its own"):
                expectation(GRAPH, samples, SquaredMMD(), reference, linear=prior.linear)

    def test_graph_module_with_tied_biases(self):
        # A model is any graph module that holds `linear` and `quadratic`, whatever its class.
        # Here the biases are tied to two parameters: they are resolved from the module, and
        # the gradient reaches the parameters behind them, exactly on average over all sample
        # sets, for a mean and for the squared MMD
        model = TiedModel(GRAPH.nodes, GRAPH.edges)
        parameters = (model.field, model.coupling)
        sets, idx = sample_sets(3)
        cases = [(Mean(), torch.tensor([0.3, -1.2, 0.5], dtype=torch.float64), ()),
                 (SquaredMMD(), torch.tensor([1.0, 0.3, -0.7, 0.2], dtype=torch.float64), (REFERENCE,))]
        for statistic, weights, inputs in cases:
            with self.subTest(statistic=type(statistic).__name__):
                probabilities = boltzmann_probabilities(model)[idx].prod(-1)
                values = expectation(model, sets, statistic, *inputs) @ weights
                estimate = torch.autograd.grad((probabilities.detach() * values).sum(), parameters)
                exact = torch.autograd.grad((probabilities * values.detach()).sum(), parameters)
                self.assertLess(relative_error(estimate, exact), 1e-9)

    def test_graph_module_with_an_energy_of_its_own(self):
        # A module that overrides `energy` is the model that its energy defines. Here the energy
        # holds the product of the three spins, with a parameter of its own. The samples follow
        # that energy, and on average over all sample sets the gradient is exact in the biases
        # and in the parameter of the further term, which the energy of the graph alone would
        # leave without a gradient
        model = ThreeBodyModel(GRAPH.nodes, GRAPH.edges)
        sets, idx = sample_sets(3)
        cases = [(Mean(), torch.tensor([0.3, -1.2, 0.5], dtype=torch.float64), ()),
                 (SquaredMMD(), torch.tensor([1.0, 0.3, -0.7, 0.2], dtype=torch.float64), (REFERENCE,))]
        for statistic, weights, inputs in cases:
            name = type(statistic).__name__
            given = dict(zip(("linear", "quadratic"), biases(4)))
            for case, call_biases in (("its own biases", {}), ("biases of the call", given)):
                with self.subTest(case, statistic=name):
                    parameters = (
                        call_biases.get("linear", model.linear),
                        call_biases.get("quadratic", model.quadratic),
                        model.cubic,
                    )
                    probabilities = boltzmann_probabilities(model, **call_biases)[idx].prod(-1)
                    values = expectation(model, sets, statistic, *inputs, **call_biases) @ weights
                    estimate = torch.autograd.grad((probabilities.detach() * values).sum(), parameters)
                    exact = torch.autograd.grad((probabilities * values.detach()).sum(), parameters)
                    self.assertLess(relative_error(estimate, exact), 1e-9)
                    self.assertGreater(exact[2].abs().item(), 1e-3)  # the further term matters
        with self.subTest("The energy of the graph alone is that of another model"):
            pairwise = boltzmann_probabilities(GRAPH, linear=model.linear, quadratic=model.quadratic)
            self.assertGreater((boltzmann_probabilities(model) - pairwise).abs().max().item(), 0.05)
        with self.subTest("An energy that is not one value per sample is refused"):
            # one value per model would broadcast against the weights of the samples, which sum
            # to zero: the gradient would vanish without an error
            class MeanEnergy(ThreeBodyModel):
                def energy(self, spins, *, linear=None, quadratic=None):
                    return super().energy(spins, linear=linear, quadratic=quadratic).mean(-1, True)

            message = r"`energy` of MeanEnergy must return one energy per sample, shape \(512, 3\)"
            with self.assertRaisesRegex(ValueError, message + r", got \(512, 1\)"):
                expectation(MeanEnergy(GRAPH.nodes, GRAPH.edges), sets, Mean())

    def test_batch_dimensions(self):
        linear = torch.randn(2, 3, 3, requires_grad=True)
        quadratic = torch.randn(2, 3, 3, requires_grad=True)
        spins = randspins(2, 3, 6, 3, seed=9)
        output = expectation(GRAPH, spins, Mean(), linear=linear, quadratic=quadratic)
        self.assertEqual((2, 3, 3), tuple(output.shape))
        output.sum().backward()
        with self.subTest("Every model of the batch is treated on its own"):
            for b, c in itertools.product(range(2), range(3)):
                h = linear[b, c].detach().requires_grad_()
                J = quadratic[b, c].detach().requires_grad_()
                single = expectation(GRAPH, spins[b, c], Mean(), linear=h, quadratic=J)
                self.assertEqual((3,), tuple(single.shape))
                torch.testing.assert_close(single, output[b, c])
                single.sum().backward()
                torch.testing.assert_close(h.grad, linear.grad[b, c])
                torch.testing.assert_close(J.grad, quadratic.grad[b, c])
        with self.subTest("Unbatched biases apply to a batch of sample sets"):
            h, J = torch.randn(3), torch.randn(3)
            self.assertEqual((2, 3, 3), tuple(expectation(GRAPH, spins, Mean(), linear=h, quadratic=J).shape))

    def test_validation(self):
        h, J, spins = torch.zeros(3), torch.zeros(3), randspins(2, 4, 3)
        with self.assertRaisesRegex(ValueError, r"spins must have shape \(\.\.\., M, 3\)"):
            expectation(GRAPH, randspins(2, 4, 2), Mean(), linear=h, quadratic=J)
        with self.assertRaisesRegex(ValueError, "At least two samples"):
            expectation(GRAPH, randspins(2, 1, 3), Mean(), linear=h, quadratic=J)
        with self.assertRaisesRegex(ValueError, "batched like the biases"):
            expectation(GRAPH, spins, Mean(), linear=torch.zeros(3, 3), quadratic=torch.zeros(3, 3))
        with self.assertRaisesRegex(ValueError, "one per edge"):
            expectation(GRAPH, spins, Mean(), linear=h, quadratic=torch.zeros(2))
        with self.assertRaisesRegex(ValueError, "one row of values per model"):
            expectation(GRAPH, spins, lambda s: s.mean((-2, -1)), linear=h, quadratic=J)
        with self.assertRaisesRegex(ValueError, "leave-one-out statistics must have shape"):
            class BadLeaveOneOut(Mean):
                def leave_one_out(self, spins, *inputs):
                    return super().leave_one_out(spins, *inputs)[..., :-1, :]
            expectation(GRAPH, spins, BadLeaveOneOut(), linear=h, quadratic=J)

    def test_samples_must_be_spins(self):
        # The gradient is that of samples of the model, whose entries are -1 or +1. Bits
        # b = (s + 1) / 2 and scaled spins 3 s were once averaged as given: they have a quarter
        # and nine times the variance of the spins, and with it of the derivative of a mean spin
        # with respect to its own linear bias
        h, J = torch.zeros(3, requires_grad=True), torch.zeros(3, requires_grad=True)
        spins = randspins(6, 3, seed=11)
        with self.assertRaisesRegex(ValueError, r"spins must hold only -1 and \+1.* these are bits"):
            expectation(GRAPH, (spins + 1) / 2, Mean(), linear=h, quadratic=J)
        with self.assertRaisesRegex(ValueError, "18 of 18 entries are something else"):
            expectation(GRAPH, 3 * spins, Mean(), linear=h, quadratic=J)
        unknown = spins.clone()
        unknown[0, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, "1 of 18 entries are something else"):
            expectation(GRAPH, unknown, Mean(), linear=h, quadratic=J)
        for integers in (spins.long(), spins > 0):
            with self.assertRaisesRegex(ValueError, f"spins must have a floating dtype, got {integers.dtype}"):
                expectation(GRAPH, integers, Mean(), linear=h, quadratic=J)
        with self.assertRaisesRegex(TypeError, "spins must be a torch.Tensor, got list"):
            expectation(GRAPH, spins.tolist(), Mean(), linear=h, quadratic=J)

    def test_value_is_exactly_the_statistic(self):
        # The gradient rides on a term that is zero in the forward pass. Added to the value
        # before its detached copy was subtracted, it left a rounding error in the value, which
        # grew with the size of the biases
        spins, reference = randspins(50, 3, seed=12), randspins(20, 3, seed=13)
        generator = torch.Generator().manual_seed(14)
        for scale in (1.0, 1000.0):
            linear = scale * torch.randn(3, generator=generator)
            quadratic = scale * torch.randn(3, generator=generator)
            for statistic, inputs in ((Mean(), ()), (SquaredMMD(), (reference,))):
                with self.subTest(scale=scale, statistic=type(statistic).__name__):
                    value = expectation(GRAPH, spins, statistic, *inputs, linear=linear, quadratic=quadratic)
                    self.assertTrue(torch.equal(value, statistic(spins, *inputs)))

    def test_spins_and_biases_of_two_floating_dtypes(self):
        # Spins are exact in every floating dtype, so the float32 samples of a sampler go with
        # float64 biases and float64 samples with float32 biases: the value is that of the
        # statistic, in the wider dtype, and the gradient that of spins in the dtype of the biases
        linear, quadratic = biases(3)  # float64
        spins = randspins(6, 3, seed=15)  # float32
        weights = torch.tensor([0.3, -1.2, 0.5], dtype=torch.float64)
        expected = expectation(GRAPH, spins.double(), Mean(), linear=linear, quadratic=quadratic)
        expected_gradients = torch.autograd.grad(expected @ weights, (linear, quadratic))
        with self.subTest("float32 spins, float64 biases"):
            value = expectation(GRAPH, spins, Mean(), linear=linear, quadratic=quadratic)
            self.assertEqual(torch.float64, value.dtype)
            self.assertTrue(torch.equal(value, spins.mean(-2).double()))
            gradients = torch.autograd.grad(value @ weights, (linear, quadratic))
            for gradient, expected_gradient in zip(gradients, expected_gradients):
                torch.testing.assert_close(gradient, expected_gradient, rtol=1e-5, atol=1e-6)
        with self.subTest("float64 spins, float32 biases"):
            h, J = linear.detach().float().requires_grad_(), quadratic.detach().float().requires_grad_()
            value = expectation(GRAPH, spins.double(), Mean(), linear=h, quadratic=J)
            self.assertEqual(torch.float64, value.dtype)
            self.assertTrue(torch.equal(value, expected))
            gradients = torch.autograd.grad(value @ weights, (h, J))
            for gradient, expected_gradient in zip(gradients, expected_gradients):
                self.assertEqual(torch.float32, gradient.dtype)
                torch.testing.assert_close(gradient.double(), expected_gradient, rtol=1e-5, atol=1e-6)
        with self.subTest("Biases of two dtypes are refused by name"):
            with self.assertRaisesRegex(ValueError, "linear and quadratic .* dtype"):
                expectation(GRAPH, spins, Mean(), linear=linear.float(), quadratic=quadratic)


class TestIsing(unittest.TestCase):
    NODES = "abc"
    EDGES = [("a", "b"), ("a", "c"), ("b", "c")]

    def test_has_properties(self):
        statistic = SquaredMMD()
        ising = Ising(self.NODES, self.EDGES, statistic=statistic)
        self.assertTupleEqual(("a", "b", "c"), ising.nodes)
        self.assertTupleEqual((("a", "b"), ("a", "c"), ("b", "c")), ising.edges)
        self.assertDictEqual({"a": 0, "b": 1, "c": 2}, ising.node_to_idx)
        self.assertEqual(3, ising.n_nodes)
        self.assertEqual(3, ising.n_edges)
        self.assertIs(statistic, dict(ising.named_children())["statistic"])
        self.assertEqual(0, len(list(ising.parameters())))
        self.assertIn("n_nodes=3, n_edges=3", repr(ising))

        with self.subTest("The default statistic is the mean of the spins"):
            ising = Ising(self.NODES, self.EDGES)
            self.assertIsInstance(ising.statistic, Mean)
            self.assertIsNone(ising.statistic.transform)

    def test_correct_node_indices_of_edges(self):
        ising = Ising("abc", [("b", "a"), ("a", "c"), ("b", "c")])
        # Canonical (upper-triangular) orientation regardless of the given orientation
        self.assertListEqual([0, 0, 1], ising.edge_idx_i.tolist())
        self.assertListEqual([1, 2, 2], ising.edge_idx_j.tolist())
        self.assertDictEqual(
            {("b", "a"): 0, ("a", "b"): 0, ("a", "c"): 1, ("c", "a"): 1, ("b", "c"): 2, ("c", "b"): 2},
            ising.edge_to_idx,
        )

    def test_quadratic_matrix(self):
        ising = Ising("abc", [("b", "a"), ("a", "c"), ("b", "c")])
        per_edge = torch.tensor([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
        matrix = ising.quadratic_matrix(per_edge)
        self.assertEqual((2, 3, 3), tuple(matrix.shape))
        torch.testing.assert_close(matrix[0], torch.tensor([[0.0, 1.0, 2.0],
                                                            [1.0, 0.0, 3.0],
                                                            [2.0, 3.0, 0.0]]))
        torch.testing.assert_close(matrix[..., ising.edge_idx_i, ising.edge_idx_j], per_edge)
        with self.assertRaisesRegex(ValueError, "Expected 3 edge biases"):
            ising.quadratic_matrix(torch.zeros(2, 2))

    def test_invalid_graph(self):
        with self.assertRaisesRegex(ValueError, "Self-loops"):
            Ising("abc", [("a", "a")])
        with self.assertRaisesRegex(ValueError, "Duplicate edges"):
            Ising("abc", [("a", "b"), ("b", "a")])

    def test_forward_is_the_functional(self):
        ising = Ising(self.NODES, self.EDGES, statistic=Mean(GRAPH.sufficient_statistics))
        linear, quadratic = torch.randn(2, 3, requires_grad=True), torch.randn(2, 3, requires_grad=True)
        spins = randspins(2, 5, 3, seed=10)
        output = ising(linear, quadratic, spins)
        expected = expectation(ising, spins, ising.statistic, linear=linear, quadratic=quadratic)
        torch.testing.assert_close(output, expected)
        upstream = torch.randn(2, 6)
        grads = torch.autograd.grad((output * upstream).sum(), (linear, quadratic))
        expected_grads = torch.autograd.grad((expected * upstream).sum(), (linear, quadratic))
        for grad, expected_grad in zip(grads, expected_grads):
            torch.testing.assert_close(grad, expected_grad)
        with self.subTest("Further inputs are passed to the statistic"):
            ising = Ising(self.NODES, self.EDGES, statistic=SquaredMMD())
            reference = randspins(4, 3, seed=11)
            self.assertEqual((2, 4), tuple(ising(linear, quadratic, spins, reference).shape))

    def test_input_validation(self):
        ising = Ising("abc", [("a", "b")])
        linear, quadratic, spins = torch.zeros(2, 3), torch.zeros(2, 1), torch.ones(2, 5, 3)
        with self.assertRaisesRegex(ValueError, "linear"):
            ising(torch.zeros(2, 4), quadratic, spins)
        with self.assertRaisesRegex(ValueError, "one per edge"):
            ising(linear, torch.zeros(2, 2), spins)
        with self.assertRaisesRegex(ValueError, "batched like the biases"):
            ising(linear, quadratic, torch.ones(3, 5, 3))
        with self.assertRaisesRegex(ValueError, r"spins must have shape \(\.\.\., M, 3\)"):
            ising(linear, quadratic, torch.ones(2, 5, 2))
        with self.subTest("The samples must be spins"):
            # Bits were once averaged as given: (1 + m) / 2 in the place of a mean spin m
            samples = randspins(2, 5, 3, seed=16)
            with self.assertRaisesRegex(ValueError, "these are bits"):
                ising(linear, quadratic, (samples + 1) / 2)
            with self.assertRaisesRegex(ValueError, r"spins must hold only -1 and \+1; 30 of 30"):
                ising(linear, quadratic, 3 * samples)
            with self.assertRaisesRegex(ValueError, "spins must have a floating dtype"):
                ising(linear, quadratic, samples.long())
            with self.assertRaisesRegex(TypeError, "spins must be a torch.Tensor"):
                ising(linear, quadratic, samples.tolist())

    def test_energy(self):
        # The layer inherits the batched energies of its graph
        ising = Ising(self.NODES, self.EDGES)
        linear = torch.tensor([[0.1, 0.2, 0.4], [-0.9, -0.8, -0.6]])
        edge_biases = torch.tensor([[1.0, 9.0, 4.0], [0.9, 8.0, -12.0]])
        spins = randspins(2, 6, 3, seed=1)
        energies = ising.energy(spins, linear=linear, quadratic=edge_biases)
        self.assertEqual((2, 6), tuple(energies.shape))
        for b in range(2):
            bqm = to_bqm(ising, linear=linear[b], quadratic=edge_biases[b])
            expected = bqm.energies((spins[b].numpy(), list(ising.nodes)))
            torch.testing.assert_close(energies[b], torch.tensor(expected, dtype=torch.float32))

    def test_inverse_temperature_of_samples(self):
        # The layer has no method that estimates the inverse temperature of samples. As its
        # docstring says, it is the graph of `fit_inverse_temperature`, here for two models,
        # against the inverse of dimod's estimate of the temperature
        s1 = [[-1, -1, -1],
              [-1,  1,  1],
              [1,  1,  1]]
        s2 = [[1,  -1,  1],
              [-1, -1, 1],
              [-1, -1, 1]]
        linear = torch.tensor([[0.1, 0.2, 0.4],
                               [-0.9, -0.8, -0.6]])
        quadratic = torch.tensor([[1.0, 9.0, 4.0],
                                  [0.9, 8.0, -12.0]])
        ising = Ising(self.NODES, self.EDGES)
        spins = torch.tensor([s1, s2]).float()
        self.assertFalse(hasattr(ising, "estimate_betas"))

        fit = fit_inverse_temperature(ising, spins, linear=linear, quadratic=quadratic)

        dimod_estimates = []
        for h, J, s in zip(linear, quadratic, (s1, s2)):
            bqm = BQM.from_ising(dict(zip("abc", h.tolist())), dict(zip(self.EDGES, J.tolist())))
            dimod_estimates.append(1 / float(mple(bqm, (s, list("abc")))[0]))
        torch.testing.assert_close(fit.beta, torch.tensor(dimod_estimates, dtype=torch.float64))
        self.assertEqual((2,), tuple(fit.standard_error.shape))

    def test_sampling_with_block_sampler(self):
        # The layer is sampled on its own graph by a sampler bound to it; strong fields make the
        # Gibbs draws deterministic (a spin flips against a field of 10 with probability e^-20)
        ising = Ising("abc", [("a", "b"), ("a", "c")])
        sampler = BlockSampler(ising)
        linear = torch.tensor([[10.0] * 3, [-10.0] * 3])
        quadratic = torch.zeros(2, 2)
        spins = sampler.sample_biases(linear, quadratic, num_samples=100, sweeps=5)
        self.assertEqual((2, 100, 3), tuple(spins.shape))
        torch.testing.assert_close(
            ising(linear, quadratic, spins), torch.tensor([[-1.0] * 3, [1.0] * 3])
        )

        with self.subTest("The layer holds no biases of its own to sample"):
            with self.assertRaisesRegex(TypeError, "biases"):
                sampler.sample()

    def test_sampling_with_dimod_sampler(self):
        ising = Ising("abc", [("a", "b"), ("a", "c")])
        bs = 4
        quadratic = torch.zeros((bs, 2))

        with self.subTest("An exactly enumerated uniform prior gives exactly zero statistics"):
            # ExactSolver returns every configuration once, which is the Boltzmann distribution
            # of zero biases, so the layer's averages vanish exactly
            sampler = DimodSampler(ising, ExactSolver())
            linear = torch.zeros(bs, 3)
            spins = sampler.sample_biases(linear, quadratic)
            self.assertEqual((bs, 8, 3), tuple(spins.shape))
            torch.testing.assert_close(ising(linear, quadratic, spins), torch.zeros(bs, 3))

        with self.subTest("The prefactor of a sampler at another inverse temperature scales the biases"):
            # Scaled to 1e14, the fields pin every spin of every read of simulated annealing
            sampler = DimodSampler(ising, Neal(), prefactor=1e20,
                                   sample_kwargs=dict(num_sweeps=1, num_reads=10, beta_range=[1, 1]))
            linear = torch.ones((bs, 3)) * 1e-6
            spins = sampler.sample_biases(linear, quadratic)
            self.assertEqual((bs, 10, 3), tuple(spins.shape))
            torch.testing.assert_close(ising(linear, quadratic, spins), -torch.ones(bs, 3))

        with self.subTest("The rows per model are the reads of the wrapped sampler"):
            # as the layer's docstring says: `num_reads`, where a block sampler takes `num_samples`
            spins = sampler.sample_biases(linear, quadratic, num_reads=7)
            self.assertEqual((bs, 7, 3), tuple(spins.shape))
            with self.assertRaisesRegex(TypeError, "num_reads"):
                sampler.sample_biases(linear, quadratic, num_samples=7)

    def test_statistic_moves_with_layer(self):
        ising = Ising("abc", [("a", "b")], statistic=SquaredMMD(torch.ones(3))).to("meta")
        self.assertEqual("meta", ising.statistic.alpha.device.type)
        self.assertIn("statistic.alpha", ising.state_dict())


if __name__ == "__main__":
    unittest.main()
