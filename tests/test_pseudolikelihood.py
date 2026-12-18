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
"""Tests of maximum pseudolikelihood estimation.

Rows are drawn at random in one test only. The negative log-pseudolikelihood is checked against
values worked out by hand on a fixed model and fixed configurations; the fit of the inverse
temperature against dwave-system's estimator on fixed configurations, against an analytic
single-spin case and against the planted inverse temperature of deterministic rows; the joint
fit against dwave-system's general estimator with one binary quadratic model per bias, and
against the planted biases of deterministic rows. The deterministic rows of a model hold every
configuration as often as its Boltzmann probability says, rounded to a count, so their
statistics are those of the model up to the rounding. The diagnostics of strongly dependent data
are checked on two such sets of rows: of the model of ``examples/pseudolikelihood.py`` with
quadratic biases five times as strong, whose planted biases come from a seeded generator as in
the example, and of a frustrated triangle. A third case, three spins that never all agree,
pins what the two diagnostics do not see. An ``l1`` fit is checked against the minimizer that
proximal gradient steps reach. The one random test holds the standard error of the inverse
temperature against the spread of the estimate over 2000 seeded sets of exact samples."""
import itertools
import math
import unittest
import warnings
from unittest import mock

import dimod
import networkx as nx
import torch
import torch.nn.functional as F
from dwave.system.temperatures import maximum_pseudolikelihood as mpl
from dwave.system.temperatures import maximum_pseudolikelihood_temperature as mple

from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.pseudolikelihood import (
    InverseTemperatureFit,
    PseudolikelihoodFit,
    fit_inverse_temperature,
    fit_pseudolikelihood,
)
from dwave.plugins.torch.pseudolikelihood import negative_log_pseudolikelihood as nlpl
from dwave.plugins.torch.samplers import to_bqm

# The triangle a, b, c with the dangling node d in the node order "dbac" (d=0, b=1, a=2, c=3), the
# fixture of the graph tests, with the same biases and configurations
GRAPH = GraphIndex("dbac", [("a", "b"), ("a", "c"), ("a", "d"), ("b", "c")])
CONFIGURATIONS = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=4)), dtype=torch.float64)
LINEAR = torch.tensor([1.0, -2.0, 3.0, 0.0], dtype=torch.float64)  # h_d, h_b, h_a, h_c
QUADRATIC = torch.tensor([1.0, 2.0, 3.0, -4.0], dtype=torch.float64)  # J_ab, J_ac, J_ad, J_bc
SPINS = torch.tensor([[1.0, 1.0, 1.0, 1.0],
                      [-1.0, -1.0, -1.0, -1.0],
                      [1.0, -1.0, 1.0, -1.0],
                      [1.0, 1.0, -1.0, -1.0]], dtype=torch.float64)
# The excitation energies 2 s_k theta_k of the four configurations, theta_k = h_k + sum_l J_kl s_l
# being the effective fields (4, -5, 9, -2), (-2, 1, -3, 2), (4, 3, 3, 6) and (-2, 1, 5, -6)
EXCITATIONS = torch.tensor([[8.0, -10.0, 18.0, -4.0],
                            [4.0, -2.0, 6.0, -4.0],
                            [8.0, -6.0, 6.0, -12.0],
                            [-4.0, 2.0, -10.0, 12.0]], dtype=torch.float64)
# The negative log-pseudolikelihood of a configuration is the sum over its spins of the softplus
# of their excitation energies
NLPL = F.softplus(EXCITATIONS).sum(-1)
# A second model with the biases negated and the couplings doubled, and the excitation energies
# of the third and the fourth configuration under it
LINEAR_2 = torch.stack([LINEAR, -LINEAR])
QUADRATIC_2 = torch.stack([QUADRATIC, 2 * QUADRATIC])
EXCITATIONS_2 = torch.tensor([[10.0, -24.0, -6.0, -24.0],
                              [-14.0, 16.0, -2.0, 24.0]], dtype=torch.float64)
NLPL_2 = F.softplus(EXCITATIONS_2).sum(-1)
# Milder planted biases for the fits, whose Boltzmann distribution spreads over every
# configuration, with the energies of the 16 configurations in the order of CONFIGURATIONS, all spins
# down first: for that one, -(0.25 - 0.5 + 0.75) + (0.5 - 0.25 + 0.75 - 1) = -0.5
PLANTED_LINEAR = torch.tensor([0.25, -0.5, 0.75, 0.0], dtype=torch.float64)
PLANTED_QUADRATIC = torch.tensor([0.5, -0.25, 0.75, -1.0], dtype=torch.float64)
PLANTED_ENERGIES = torch.tensor([-0.5, 2.0, -1.0, 0.5, -0.5, -2.0, 1.0, -1.5,
                                 -1.5, 1.0, 1.0, 2.5, -1.5, -3.0, 3.0, 0.5], dtype=torch.float64)
# Twelve configurations, with repeats, standing in for samples in comparisons with dwave-system
SAMPLES = CONFIGURATIONS[[0, 3, 5, 5, 6, 9, 10, 12, 15, 15, 1, 7]]
SINGLE = GraphIndex([0], [])  # one spin, no edges


def planted_rows(num_samples: int, beta: float = 1.0) -> torch.Tensor:
    """The rows of the planted model at inverse temperature ``beta`` in which every configuration
    appears as often as its Boltzmann probability says, rounded to a count."""
    probabilities = torch.softmax(-beta * PLANTED_ENERGIES, 0)
    return CONFIGURATIONS.repeat_interleave(torch.round(probabilities * num_samples).long(), 0)


def rounded_rows(graph, linear, quadratic, num_samples: int) -> torch.Tensor:
    """The deterministic rows of any small model: every configuration appears as often as its
    Boltzmann probability says, rounded to a count, so a configuration that less than half a row
    is due is absent."""
    # Every configuration, all spins down first, as itertools.product orders them: spin k is
    # bit k of the row number, the first column being the most significant bit
    bits = torch.arange(2 ** graph.n_nodes)[:, None] >> torch.arange(graph.n_nodes - 1, -1, -1)
    configurations = 2.0 * (bits & 1).double() - 1.0
    energies = graph.energy(configurations, linear=linear, quadratic=quadratic)
    probabilities = torch.softmax(-energies, 0)
    return configurations.repeat_interleave(torch.round(probabilities * num_samples).long(), 0)


def ocean_biases(graph, spins):
    """dwave-system's maximum pseudolikelihood estimate of every bias of the model on ``graph``.

    ``maximum_pseudolikelihood`` fits the coefficients ``c`` of a sum of given binary quadratic
    models, so the models declare the parameters: one with a unit linear bias on a node, for
    that node's bias, and one with a unit quadratic bias on an edge, for that edge's, with every
    node present (at zero) so that all of them line up with the columns of the spins. The sum
    is then the Ising energy with biases ``c``, and the fit is the joint maximum pseudolikelihood
    estimate by SciPy's optimizer. dwave-system fits the exponent of ``exp(c E)`` rather than
    ``exp(-E)``, so the biases are ``-c``."""
    bqms = [dimod.BQM.from_ising({node: 1.0}, {}) for node in graph.nodes]
    bqms += [dimod.BQM.from_ising({}, {edge: 1.0}) for edge in graph.edges]
    for bqm in bqms:
        for node in graph.nodes:
            bqm.add_variable(node, 0.0)
    coefficients, _ = mpl(bqms=bqms, sampleset=(spins.numpy(), list(graph.nodes)))
    biases = -torch.tensor(coefficients, dtype=torch.float64)
    return biases[:graph.n_nodes], biases[graph.n_nodes:]


def ocean_beta(graph, linear, quadratic, spins) -> float:
    """dwave-system's maximum pseudolikelihood estimate of the inverse temperature."""
    bqm = to_bqm(graph, linear, quadratic)
    return 1.0 / mple(bqm, (spins.numpy(), list(graph.nodes)))[0]


class TestNegativeLogPseudolikelihood(unittest.TestCase):
    def test_hand_worked_values(self):
        torch.testing.assert_close(nlpl(GRAPH, SPINS, linear=LINEAR, quadratic=QUADRATIC, reduction="none"), NLPL)
        torch.testing.assert_close(nlpl(GRAPH, SPINS, linear=LINEAR, quadratic=QUADRATIC), NLPL.mean())
        torch.testing.assert_close(nlpl(GRAPH, SPINS, linear=LINEAR, quadratic=QUADRATIC, reduction="sum"), NLPL.sum())
        with self.subTest("The value is in the dtype of the biases, whatever the spins' dtype"):
            value = nlpl(GRAPH, SPINS.double(), linear=LINEAR.float(), quadratic=QUADRATIC.float())
            self.assertEqual(torch.float32, value.dtype)
            torch.testing.assert_close(value, NLPL.mean().float())
        with self.subTest("Integer spins are refused, not converted"):
            with self.assertRaisesRegex(ValueError, "floating dtype"):
                nlpl(GRAPH, SPINS.long(), linear=LINEAR, quadratic=QUADRATIC)

    def test_batched_models(self):
        # The first two configurations under the first model, the last two under the second
        spins = torch.stack([SPINS[:2], SPINS[2:]])
        values = nlpl(GRAPH, spins, linear=LINEAR_2, quadratic=QUADRATIC_2, reduction="none")
        torch.testing.assert_close(values, torch.stack([NLPL[:2], NLPL_2]))
        means = nlpl(GRAPH, spins, linear=LINEAR_2, quadratic=QUADRATIC_2)
        torch.testing.assert_close(means, torch.stack([NLPL[:2].mean(), NLPL_2.mean()]))
        with self.subTest("Unbatched biases apply to every leading index of the spins"):
            values = nlpl(GRAPH, SPINS.reshape(2, 2, 4), linear=LINEAR, quadratic=QUADRATIC)
            torch.testing.assert_close(values, NLPL.reshape(2, 2).mean(-1))

    def test_gradients(self):
        # The objective is differentiable in the biases on both evaluation paths
        for dense in (True, False):
            with self.subTest(dense=dense):
                biases = LINEAR.clone().requires_grad_(), QUADRATIC.clone().requires_grad_()
                self.assertTrue(torch.autograd.gradcheck(
                    lambda h, J: nlpl(GRAPH, SPINS, linear=h, quadratic=J, dense=dense), biases
                ))
        with self.subTest("The scatter path gives the hand-worked values, batched too"):
            spins = torch.stack([SPINS[:2], SPINS[2:]])
            values = nlpl(GRAPH, spins, linear=LINEAR_2, quadratic=QUADRATIC_2, reduction="none", dense=False)
            torch.testing.assert_close(values, torch.stack([NLPL[:2], NLPL_2]))

    def test_validation(self):
        spins = SPINS[:3]
        with self.assertRaisesRegex(ValueError, "reduction"):
            nlpl(GRAPH, spins, linear=LINEAR, quadratic=QUADRATIC, reduction="max")
        with self.assertRaisesRegex(ValueError, "one per node"):
            nlpl(GRAPH, spins, linear=LINEAR[:3], quadratic=QUADRATIC)
        with self.assertRaisesRegex(ValueError, "one per edge"):
            nlpl(GRAPH, spins, linear=LINEAR, quadratic=QUADRATIC[:3])
        with self.assertRaisesRegex(ValueError, "same batch of models"):
            nlpl(GRAPH, spins, linear=LINEAR_2, quadratic=QUADRATIC)
        with self.assertRaisesRegex(ValueError, r"spins must have shape \(\.\.\., M, 4\)"):
            nlpl(GRAPH, spins[:, :3], linear=LINEAR, quadratic=QUADRATIC)
        with self.assertRaisesRegex(ValueError, r"spins must have shape \(\.\.\., M, 4\)"):
            nlpl(GRAPH, spins[0], linear=LINEAR, quadratic=QUADRATIC)
        with self.assertRaisesRegex(ValueError, "batched like the biases"):
            nlpl(GRAPH, SPINS.expand(3, 4, 4), linear=LINEAR_2, quadratic=QUADRATIC_2)
        with self.assertRaisesRegex(ValueError, "At least one sample"):
            nlpl(GRAPH, spins[:0], linear=LINEAR, quadratic=QUADRATIC)
        with self.assertRaisesRegex(ValueError, r"only -1 and \+1"):
            nlpl(GRAPH, spins * 0.5, linear=LINEAR, quadratic=QUADRATIC)
        with self.assertRaisesRegex(ValueError, r"only -1 and \+1"):
            nlpl(GRAPH, spins.clone().fill_(torch.nan), linear=LINEAR, quadratic=QUADRATIC)


class TestBiasesAreChecked(unittest.TestCase):
    """The two functions that take biases check them with the graph's ``validate_biases`` before
    they compute: wrong biases raise an error that names them, not one from inside torch and
    not a number."""

    ENTRIES = {
        "negative_log_pseudolikelihood": lambda linear, quadratic: nlpl(
            GRAPH, SAMPLES, linear=linear, quadratic=quadratic
        ),
        "fit_inverse_temperature": lambda linear, quadratic: fit_inverse_temperature(
            GRAPH, SAMPLES, linear=linear, quadratic=quadratic
        ),
    }

    def test_wrong_biases_raise_named_errors(self):
        not_a_number, infinite = LINEAR.clone(), QUADRATIC.clone()
        not_a_number[1], infinite[2] = math.nan, math.inf
        cases = {
            # the fit of the inverse temperature used to return beta = nan, flagged as not
            # converged
            "a bias that is not a number": (not_a_number, QUADRATIC, ValueError, "linear.*finite"),
            "an infinite bias": (LINEAR, infinite, ValueError, "quadratic.*finite"),
            # as a float64 estimate given beside the float32 biases of a model
            "two dtypes": (LINEAR.float(), QUADRATIC, ValueError, "dtype"),
            "an integer dtype": (LINEAR.long(), QUADRATIC.long(), ValueError, "floating dtype"),
            "a list": (LINEAR.tolist(), QUADRATIC, TypeError, "linear must be a torch.Tensor"),
        }
        for entry, call in self.ENTRIES.items():
            for name, (linear, quadratic, error, message) in cases.items():
                with self.subTest(entry=entry, biases=name), self.assertRaisesRegex(error, message):
                    call(linear, quadratic)


class TestSpinsAreChecked(unittest.TestCase):
    """Every function of the module checks its spins against the convention of the package
    before it computes: spins that break it raise an error that says what was found."""

    ENTRIES = {
        "negative_log_pseudolikelihood": lambda spins: nlpl(
            GRAPH, spins, linear=LINEAR, quadratic=QUADRATIC
        ),
        "fit_inverse_temperature": lambda spins: fit_inverse_temperature(
            GRAPH, spins, linear=LINEAR, quadratic=QUADRATIC
        ),
        "fit_pseudolikelihood": lambda spins: fit_pseudolikelihood(GRAPH, spins),
    }

    def test_wrong_spins_raise_named_errors(self):
        spins = planted_rows(200)
        unknown = spins.clone()
        unknown[0, 0] = torch.nan
        cases = {
            "bits": ((spins + 1) / 2, ValueError, "these are bits"),
            "integers": (spins.long(), ValueError, "floating dtype"),
            "booleans": (spins > 0, ValueError, "floating dtype"),
            "soft spins": (0.5 * spins, ValueError, r"only -1 and \+1"),
            "an unknown spin": (unknown, ValueError, r"only -1 and \+1"),
            "another width": (spins[:, :3], ValueError, r"\(\.\.\., M, 4\)"),
            "one configuration without the dimension of rows": (spins[0], ValueError, r"M, 4\)"),
            "no configuration": (spins[:0], ValueError, "At least one sample"),
            "a list": (spins.tolist(), TypeError, "must be a torch.Tensor, got list"),
            "a NumPy array": (spins.numpy(), TypeError, "must be a torch.Tensor, got ndarray"),
        }
        for entry, call in self.ENTRIES.items():
            for name, (wrong, error, message) in cases.items():
                with self.subTest(entry=entry, spins=name), self.assertRaisesRegex(error, message):
                    call(wrong)

    def test_spins_are_checked_once_per_call(self):
        # The check runs once, at the boundary of a call. The chunks that a fit evaluates, at
        # every step of its optimizer, are not checked again: their fields come from the
        # unchecked functions of dwave.plugins.torch.functional, not from the graph's methods
        spins = planted_rows(200)
        biases = dict(linear=LINEAR, quadratic=QUADRATIC)
        calls = {
            "negative_log_pseudolikelihood": lambda: nlpl(GRAPH, spins, **biases),
            "fit_inverse_temperature": lambda: fit_inverse_temperature(
                GRAPH, spins, sample_chunk=7, **biases
            ),
            "fit_pseudolikelihood": lambda: fit_pseudolikelihood(GRAPH, spins, sample_chunk=7),
        }
        checked = AssertionError("a checked method of the graph ran on a chunk")
        for entry, call in calls.items():
            with self.subTest(entry=entry):
                with mock.patch.object(
                    GraphIndex, "validate_spins", autospec=True, side_effect=GraphIndex.validate_spins
                ) as check, mock.patch.object(
                    GraphIndex, "effective_field", side_effect=checked
                ), mock.patch.object(GraphIndex, "excitation_energies", side_effect=checked):
                    call()
                self.assertEqual(1, check.call_count)

    def test_spins_of_another_floating_dtype_are_converted(self):
        # Exact for ±1: single-precision spins give the values of double-precision ones
        spins = planted_rows(200)
        results = {
            entry: (call(spins.float()), call(spins)) for entry, call in self.ENTRIES.items()
        }
        single, double = results["negative_log_pseudolikelihood"]
        torch.testing.assert_close(single, double, rtol=0, atol=0)
        single, double = results["fit_inverse_temperature"]
        torch.testing.assert_close(single.beta, double.beta, rtol=0, atol=0)
        single, double = results["fit_pseudolikelihood"]
        torch.testing.assert_close(single.linear, double.linear, rtol=0, atol=0)
        torch.testing.assert_close(single.quadratic, double.quadratic, rtol=0, atol=0)


class TestOwnBiases(unittest.TestCase):
    """Biases that are left out are those of the graph module: a model is passed alone."""

    @classmethod
    def setUpClass(cls):
        cls.model = GraphRestrictedBoltzmannMachine(GRAPH.nodes, GRAPH.edges).double()
        cls.model.set_linear(LINEAR)
        cls.model.set_quadratic(QUADRATIC)

    def test_a_model_is_scored_under_its_own_biases(self):
        torch.testing.assert_close(
            nlpl(self.model, SPINS, reduction="none"),
            nlpl(GRAPH, SPINS, linear=LINEAR, quadratic=QUADRATIC, reduction="none"),
        )
        # the value is differentiable in the parameters of the model: a training loss
        self.model.zero_grad()
        nlpl(self.model, SPINS).backward()
        expected = torch.autograd.grad(
            nlpl(GRAPH, SPINS, linear=(h := LINEAR.clone().requires_grad_()),
                 quadratic=(J := QUADRATIC.clone().requires_grad_())),
            (h, J),
        )
        torch.testing.assert_close(self.model.linear.grad, expected[0])
        torch.testing.assert_close(self.model.quadratic.grad, expected[1])
        with self.subTest("One of the biases given, the other the model's own"):
            torch.testing.assert_close(
                nlpl(self.model, SPINS, quadratic=2 * QUADRATIC),
                nlpl(GRAPH, SPINS, linear=LINEAR, quadratic=2 * QUADRATIC),
            )

    def test_the_inverse_temperature_of_samples_of_a_model(self):
        own = fit_inverse_temperature(self.model, SAMPLES)
        explicit = fit_inverse_temperature(GRAPH, SAMPLES, linear=LINEAR, quadratic=QUADRATIC)
        torch.testing.assert_close(own.beta, explicit.beta)
        torch.testing.assert_close(own.standard_error, explicit.standard_error)
        with self.subTest("One estimate per leading index, as one per submission to a sampler"):
            batches = SAMPLES[:12].reshape(3, 4, 4)
            fit = fit_inverse_temperature(self.model, batches)
            self.assertEqual((3,), tuple(fit.beta.shape))
            for b in range(3):
                single = fit_inverse_temperature(self.model, batches[b])
                torch.testing.assert_close(fit.beta[b], single.beta)

    def test_the_setters_of_a_model_take_a_fit(self):
        # A fit is a function of a graph and data: it returns the estimate and leaves a model
        # that was passed as the graph as it is. The setters of the model write the estimate
        # in, cast to the dtype of the model
        spins = planted_rows(2000)
        model = GraphRestrictedBoltzmannMachine(GRAPH.nodes, GRAPH.edges)
        before = model.quadratic.detach().clone()
        fit = fit_pseudolikelihood(model, spins)
        torch.testing.assert_close(model.quadratic.detach(), before, rtol=0, atol=0)
        model.set_linear(fit.linear)
        model.set_quadratic(fit.quadratic)
        self.assertEqual(torch.float32, model.linear.dtype)
        torch.testing.assert_close(model.linear.detach(), fit.linear.float())
        torch.testing.assert_close(model.quadratic.detach(), fit.quadratic.float())
        self.assertTrue(model.linear.requires_grad and model.quadratic.requires_grad)
        # Under the model that holds their fit, the data are at inverse temperature 1, up to
        # the rounding of the estimate to float32
        own = fit_inverse_temperature(model, spins)
        self.assertAlmostEqual(1.0, float(own.beta), places=5)
        self.assertTrue(bool(own.converged))

    def test_a_graph_without_biases_needs_them(self):
        with self.assertRaisesRegex(TypeError, "GraphIndex holds no linear biases of its own"):
            nlpl(GRAPH, SPINS)
        with self.assertRaisesRegex(TypeError, "GraphIndex holds no quadratic biases of its own"):
            fit_inverse_temperature(GRAPH, SAMPLES, linear=LINEAR)


class TestFitInverseTemperature(unittest.TestCase):
    def test_matches_dwave_system(self):
        cases = {
            "The fixture": (LINEAR, QUADRATIC, SAMPLES),
            "The planted model": (PLANTED_LINEAR, PLANTED_QUADRATIC, SAMPLES),
            "The second model": (-LINEAR, 2 * QUADRATIC, SAMPLES[:7]),
        }
        for name, (linear, quadratic, spins) in cases.items():
            with self.subTest(name):
                fit = fit_inverse_temperature(GRAPH, spins, linear=linear, quadratic=quadratic)
                self.assertIsInstance(fit, InverseTemperatureFit)
                self.assertEqual((), tuple(fit.beta.shape))
                self.assertEqual(torch.float64, fit.beta.dtype)
                self.assertTrue(bool(fit.converged))
                expected = ocean_beta(GRAPH, linear, quadratic, spins)
                self.assertAlmostEqual(expected, float(fit.beta), places=10)
                self.assertTrue(0 < float(fit.standard_error) < math.inf)
        with self.subTest("float32 biases and spins give the same estimate"):
            fit = fit_inverse_temperature(GRAPH, SAMPLES, linear=LINEAR, quadratic=QUADRATIC)
            fit32 = fit_inverse_temperature(GRAPH, SAMPLES.float(), linear=LINEAR.float(), quadratic=QUADRATIC.float())
            self.assertEqual(torch.float64, fit32.beta.dtype)
            torch.testing.assert_close(fit32.beta, fit.beta, rtol=1e-5, atol=1e-6)
        with self.subTest("Integer spins are refused, not converted"):
            with self.assertRaisesRegex(ValueError, "floating dtype"):
                fit_inverse_temperature(GRAPH, SAMPLES.long(), linear=LINEAR, quadratic=QUADRATIC)

    def test_single_spin_analytic(self):
        # One spin under the field h = 1/2, observed down three times and up once, so that the
        # excitation energies 2 h s are the spins themselves. For a single spin the
        # pseudolikelihood is the likelihood, and its maximum matches the mean spin of the
        # model, -tanh(beta h), to that of the rows, -1/2: tanh(beta / 2) = 1/2, beta = log(3).
        # The standard error is the sandwich of fit_inverse_temperature's docstring. With
        # t = tanh(beta / 2) = 1/2, the score of a spin is s sigmoid(beta s) = (s + t) / 2, half
        # its deviation from the model's mean spin: -1/4 for the down spins and 3/4 for the up
        # one, of mean zero and unbiased variance (3 (1/4)^2 + (3/4)^2) / 3 = 1/4. The curvature
        # is sigmoid(beta) sigmoid(-beta) = (1 - t^2) / 4 = 3/16, so the standard error is
        # sqrt((1/4) / 4) / (3/16) = 4/3.
        spins = torch.tensor([[-1.0], [-1.0], [-1.0], [1.0]])
        fit = fit_inverse_temperature(SINGLE, spins, linear=torch.tensor([0.5]), quadratic=torch.zeros(0))
        torch.testing.assert_close(fit.beta, torch.tensor(math.log(3.0), dtype=torch.float64))
        torch.testing.assert_close(fit.standard_error, torch.tensor(4 / 3, dtype=torch.float64))
        self.assertTrue(bool(fit.converged))

    def test_recovers_planted_inverse_temperature(self):
        # The deterministic rows at inverse temperature 1.7 are at 1.7 up to the rounding of
        # their counts; the standard error says what random draws of that number would add
        cold = planted_rows(20000, beta=1.7)
        fit = fit_inverse_temperature(GRAPH, cold, linear=PLANTED_LINEAR, quadratic=PLANTED_QUADRATIC)
        torch.testing.assert_close(fit.beta, torch.tensor(1.7, dtype=torch.float64), rtol=0, atol=1e-3)
        self.assertLess(float(fit.standard_error), 0.05)
        with self.subTest("The rows at unit inverse temperature"):
            fit = fit_inverse_temperature(
                GRAPH, planted_rows(20000), linear=PLANTED_LINEAR, quadratic=PLANTED_QUADRATIC
            )
            torch.testing.assert_close(fit.beta, torch.tensor(1.0, dtype=torch.float64), rtol=0, atol=1e-3)

    def test_the_standard_error_is_the_spread_over_repeated_samples(self):
        # 2000 independent sets of 400 exact samples of the planted model, drawn from its
        # enumerated probabilities with a seeded generator, and one estimate per set. The
        # spread of the 2000 estimates is what their standard errors claim to be, and the
        # planted value lies within 1.96 standard errors of 95% of them. Over forty seeds the
        # ratio below had mean 0.98 to 0.99 and standard deviation 0.017 or less, and the
        # coverage mean 0.945 and standard deviation 0.005: the bounds are four of those or
        # more away from the means
        generator = torch.Generator().manual_seed(0)
        for beta in (1.0, 1.7):
            with self.subTest(beta=beta):
                probabilities = torch.softmax(-beta * PLANTED_ENERGIES, 0)
                drawn = torch.multinomial(
                    probabilities.expand(2000, -1), 400, replacement=True, generator=generator
                )
                fit = fit_inverse_temperature(
                    GRAPH, CONFIGURATIONS[drawn], linear=PLANTED_LINEAR, quadratic=PLANTED_QUADRATIC
                )
                self.assertEqual((2000,), tuple(fit.beta.shape))
                self.assertTrue(bool(fit.converged.all()) and bool(fit.beta.isfinite().all()))
                self.assertAlmostEqual(beta, float(fit.beta.mean()), delta=0.02)
                ratio = float(fit.standard_error.mean() / fit.beta.std())
                self.assertTrue(0.90 < ratio < 1.08, ratio)
                within = ((fit.beta - beta).abs() < 1.96 * fit.standard_error).double().mean()
                self.assertTrue(0.92 < float(within) < 0.97, float(within))

    def test_the_unit_of_the_energies_does_not_matter(self):
        # Biases multiplied by a factor are the same model in another unit of energy, so
        # the estimate and its standard error are divided by that factor, exactly. The stopping
        # rule must not depend on the unit either: a rule with an absolute threshold accepts the
        # first Newton step wherever the estimate is small, here 64% off at the factor 1e12
        cold = planted_rows(20000, beta=1.7)
        fit = fit_inverse_temperature(GRAPH, cold, linear=PLANTED_LINEAR, quadratic=PLANTED_QUADRATIC)
        for factor in (1e-100, 1e-9, 1e9, 1e12, 1e100):
            with self.subTest(factor=factor):
                scaled = fit_inverse_temperature(
                    GRAPH, cold, linear=factor * PLANTED_LINEAR, quadratic=factor * PLANTED_QUADRATIC
                )
                self.assertTrue(bool(scaled.converged))
                torch.testing.assert_close(factor * scaled.beta, fit.beta, rtol=1e-9, atol=0)
                torch.testing.assert_close(factor * scaled.standard_error, fit.standard_error, rtol=1e-9, atol=0)
        for factor in (1e-200, 1e200):
            with self.subTest("Energies whose squares underflow or overflow: no Newton step, "
                              "and the estimate is flagged", factor=factor):
                scaled = fit_inverse_temperature(
                    GRAPH, cold, linear=factor * PLANTED_LINEAR, quadratic=factor * PLANTED_QUADRATIC
                )
                self.assertFalse(bool(scaled.converged))

    def test_batched_models(self):
        linear = torch.stack([LINEAR, -LINEAR, PLANTED_LINEAR])
        quadratic = torch.stack([QUADRATIC, 2 * QUADRATIC, PLANTED_QUADRATIC])
        spins = torch.stack([SAMPLES, -SAMPLES, SAMPLES.flip(0)])
        fit = fit_inverse_temperature(GRAPH, spins, linear=linear, quadratic=quadratic)
        for field in (fit.beta, fit.standard_error, fit.converged):
            self.assertEqual((3,), tuple(field.shape))
        for b in range(3):
            single = fit_inverse_temperature(GRAPH, spins[b], linear=linear[b], quadratic=quadratic[b])
            torch.testing.assert_close(fit.beta[b], single.beta)
            torch.testing.assert_close(fit.standard_error[b], single.standard_error)
            self.assertTrue(bool(fit.converged[b]))
        with self.subTest("Any batch shape"):
            fit = fit_inverse_temperature(GRAPH, spins[:, None], linear=linear[:, None], quadratic=quadratic[:, None])
            self.assertEqual((3, 1), tuple(fit.beta.shape))
        with self.subTest("Unbatched biases give one estimate per leading index of the spins"):
            fit = fit_inverse_temperature(GRAPH, spins, linear=LINEAR, quadratic=QUADRATIC)
            self.assertEqual((3,), tuple(fit.beta.shape))
            single = fit_inverse_temperature(GRAPH, spins[2], linear=LINEAR, quadratic=QUADRATIC)
            torch.testing.assert_close(fit.beta[2], single.beta)

    def test_limits(self):
        # Under the field 0.5, rows of down spins have no excitation, the limit of an infinite
        # inverse temperature; up spins are all excited, the limit of the opposite sign; and no
        # field at all leaves beta unidentifiable
        linear, quadratic = torch.tensor([0.5]), torch.zeros(0)
        with self.subTest("No excitation: an infinite inverse temperature"):
            fit = fit_inverse_temperature(SINGLE, -torch.ones(3, 1), linear=linear, quadratic=quadratic)
            self.assertEqual(math.inf, float(fit.beta))
            self.assertTrue(math.isnan(float(fit.standard_error)))
            self.assertTrue(bool(fit.converged))
        with self.subTest("No relaxed spin: the opposite limit"):
            fit = fit_inverse_temperature(SINGLE, torch.ones(3, 1), linear=linear, quadratic=quadratic)
            self.assertEqual(-math.inf, float(fit.beta))
            self.assertTrue(math.isnan(float(fit.standard_error)))
            self.assertTrue(bool(fit.converged))
        with self.subTest("No field: unidentifiable"):
            with self.assertRaisesRegex(ValueError, "unidentifiable"):
                fit_inverse_temperature(SINGLE, torch.ones(3, 1), linear=torch.zeros(1), quadratic=quadratic)
        with self.subTest("Limits and finite estimates coexist in a batch"):
            spins = torch.tensor([[[-1.0], [-1.0]], [[-1.0], [1.0]]])
            fit = fit_inverse_temperature(SINGLE, spins, linear=linear.expand(2, 1), quadratic=quadratic.expand(2, 0))
            torch.testing.assert_close(fit.beta, torch.tensor([math.inf, 0.0], dtype=torch.float64))
            # The scores -1/2 and 1/2 at beta = 0 have variance 1/2 and the curvature is 1/4
            torch.testing.assert_close(
                fit.standard_error, torch.tensor([math.nan, 2.0], dtype=torch.float64), equal_nan=True
            )
            self.assertEqual([True, True], fit.converged.tolist())

    def test_options(self):
        fit = fit_inverse_temperature(GRAPH, SAMPLES, linear=LINEAR, quadratic=QUADRATIC)
        with self.subTest("Chunking does not change the estimate"):
            for sample_chunk in (7, None):
                chunked = fit_inverse_temperature(
                    GRAPH, SAMPLES, linear=LINEAR, quadratic=QUADRATIC, sample_chunk=sample_chunk
                )
                torch.testing.assert_close(chunked.beta, fit.beta)
                torch.testing.assert_close(chunked.standard_error, fit.standard_error)
        with self.subTest("The scatter path gives the same estimate"):
            scattered = fit_inverse_temperature(GRAPH, SAMPLES, linear=LINEAR, quadratic=QUADRATIC, dense=False)
            torch.testing.assert_close(scattered.beta, fit.beta)
            torch.testing.assert_close(scattered.standard_error, fit.standard_error)
        with self.subTest("A single Newton step is the moment estimate, and is not converged"):
            # From zero, the first step is -2 sum(eps) / sum(eps ** 2) over the excitation energies
            moment = -2 * EXCITATIONS.sum() / EXCITATIONS.square().sum()
            one_step = fit_inverse_temperature(GRAPH, SPINS, linear=LINEAR, quadratic=QUADRATIC, max_iter=1)
            torch.testing.assert_close(one_step.beta, moment)
            self.assertFalse(bool(one_step.converged))
        with self.subTest("A single configuration has no standard error"):
            single = fit_inverse_temperature(GRAPH, SPINS[:1], linear=LINEAR, quadratic=QUADRATIC)
            self.assertTrue(math.isnan(float(single.standard_error)))
        for kwargs in (dict(max_iter=0), dict(max_iter=2.5), dict(tolerance=0.0), dict(tolerance=math.inf),
                       dict(tolerance=math.nan), dict(sample_chunk=0), dict(sample_chunk=2.5)):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, next(iter(kwargs))):
                fit_inverse_temperature(GRAPH, SAMPLES, linear=LINEAR, quadratic=QUADRATIC, **kwargs)


class TestFitPseudolikelihood(unittest.TestCase):
    def setUp(self):
        self.spins = planted_rows(2000)

    def test_matches_dwave_system(self):
        fit = fit_pseudolikelihood(GRAPH, self.spins)
        self.assertIsInstance(fit, PseudolikelihoodFit)
        expected_linear, expected_quadratic = ocean_biases(GRAPH, self.spins)
        torch.testing.assert_close(fit.linear, expected_linear, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(fit.quadratic, expected_quadratic, rtol=1e-5, atol=1e-6)
        with self.subTest("Diagnostics"):
            self.assertTrue(fit.converged)
            self.assertLessEqual(fit.grad_inf_norm, 1e-7)
            self.assertGreater(fit.n_iterations, 0)
            self.assertGreaterEqual(fit.n_function_evals, fit.n_iterations)
            value = nlpl(GRAPH, self.spins, linear=fit.linear, quadratic=fit.quadratic)
            self.assertAlmostEqual(float(value), fit.nlpl, places=12)
            self.assertEqual(torch.float64, fit.linear.dtype)
            self.assertEqual(torch.float64, fit.quadratic.dtype)
        with self.subTest("The estimate is stationary along its own ray"):
            # Up to the precision of the joint fit: a gradient of 1e-7 moves the root by ~1e-7
            own = fit_inverse_temperature(GRAPH, self.spins, linear=fit.linear, quadratic=fit.quadratic)
            self.assertAlmostEqual(1.0, float(own.beta), places=6)
            tight = fit_pseudolikelihood(GRAPH, self.spins, tolerance_grad=1e-10)
            own = fit_inverse_temperature(GRAPH, self.spins, linear=tight.linear, quadratic=tight.quadratic)
            self.assertAlmostEqual(1.0, float(own.beta), places=7)

    def test_recovers_planted_biases(self):
        # The 20000 deterministic rows are the planted model up to the rounding of their counts
        fit = fit_pseudolikelihood(GRAPH, planted_rows(20000))
        torch.testing.assert_close(fit.linear, PLANTED_LINEAR, rtol=0, atol=2e-3)
        torch.testing.assert_close(fit.quadratic, PLANTED_QUADRATIC, rtol=0, atol=2e-3)
        with self.subTest("Data at inverse temperature 2 are fitted by twice the biases, are at "
                          "inverse temperature 2 under the planted ones and at 1 under the fit"):
            cold = planted_rows(20000, beta=2.0)
            fit = fit_pseudolikelihood(GRAPH, cold)
            torch.testing.assert_close(fit.linear, 2 * PLANTED_LINEAR, rtol=0, atol=1e-2)
            torch.testing.assert_close(fit.quadratic, 2 * PLANTED_QUADRATIC, rtol=0, atol=1e-2)
            against_planted = fit_inverse_temperature(GRAPH, cold, linear=PLANTED_LINEAR, quadratic=PLANTED_QUADRATIC)
            torch.testing.assert_close(
                against_planted.beta, torch.tensor(2.0, dtype=torch.float64), rtol=0, atol=1e-3
            )
            own = fit_inverse_temperature(GRAPH, cold, linear=fit.linear, quadratic=fit.quadratic)
            self.assertAlmostEqual(1.0, float(own.beta), places=6)

    def test_ends_at_the_tolerance_or_at_the_iteration_cap(self):
        # torch's L-BFGS also stops after max_eval evaluations of the objective, by default
        # 1.25 per iteration: a cap of 2 evaluations ended a fit of max_iter=2 after one
        # iteration, and one of 3 a fit of max_iter=3 after two. The cap is lifted: a fit whose
        # gradient has not met tolerance_grad has made every one of its max_iter iterations
        for max_iter in (1, 2, 3, 8):
            with self.subTest(max_iter=max_iter):
                fit = fit_pseudolikelihood(GRAPH, self.spins, max_iter=max_iter)
                self.assertEqual((max_iter, False), (fit.n_iterations, fit.converged))
                self.assertGreater(fit.n_function_evals, max_iter)
        with self.subTest("A fit that meets the tolerance stops there"):
            fit = fit_pseudolikelihood(GRAPH, self.spins)
            self.assertTrue(fit.converged)
            self.assertLess(fit.n_iterations, 500)

    def test_degenerate_data(self):
        spins = self.spins.clone()
        spins[:, 0] = 1.0  # the spin of node "d" is pinned
        with self.assertRaisesRegex(ValueError, r"degenerate.*nodes \['d'\]"):
            fit_pseudolikelihood(GRAPH, spins)
        with self.subTest("A penalty bounds the estimate"):
            fit = fit_pseudolikelihood(GRAPH, spins, l2=1e-3)
            self.assertTrue(fit.converged)
            self.assertTrue(bool(torch.isfinite(fit.linear).all()))
        with self.subTest("A constant endpoint product is degenerate too"):
            spins = self.spins.clone()
            spins[:, 1] = spins[:, 2]  # nodes "b" and "a" always agree: the edge ("a", "b")
            with self.assertRaisesRegex(ValueError, r"edges \[\('a', 'b'\)\]"):
                fit_pseudolikelihood(GRAPH, spins)

    def test_penalties(self):
        pure = fit_pseudolikelihood(GRAPH, self.spins)
        pure_norm = float(torch.cat([pure.linear, pure.quadratic]).norm())
        for kwargs in (dict(l2=0.05), dict(l1=0.05), dict(l1=0.02, l2=0.02)):
            with self.subTest(**kwargs):
                fit = fit_pseudolikelihood(GRAPH, self.spins, **kwargs)
                self.assertLess(float(torch.cat([fit.linear, fit.quadratic]).norm()), pure_norm)
                # The reported NLPL is the unpenalized one, which the pure fit minimizes
                self.assertGreater(fit.nlpl, pure.nlpl)
        # A penalty that overflows the objective used to return biases that are not numbers
        for kwargs in (dict(l2=1e300), dict(l1=1e300), dict(l2=1e300, dense=False)):
            with self.subTest(**kwargs), self.assertRaisesRegex(ValueError, "not finite.*penalty"):
                fit_pseudolikelihood(GRAPH, self.spins, **kwargs)

    def test_l1_is_judged_by_the_proximal_residual(self):
        # With an l1 penalty the objective is f(b) + l1 |b|_1, b being the biases and f the NLPL
        # plus the l2 term. A point b minimizes it exactly when the proximal residual
        # b - soft(b - grad f(b), l1) vanishes, soft being the soft threshold. The fit reports
        # the infinity norm of that residual and judges its convergence by it. The yardstick
        # is the minimizer itself, reached here by accelerated proximal gradient steps on the
        # 16 configurations of the rows with their counts
        counts = torch.round(torch.softmax(-PLANTED_ENERGIES, 0) * 2000)
        weights = counts / counts.sum()

        def smooth(b: torch.Tensor, l2: float) -> torch.Tensor:
            values = nlpl(GRAPH, CONFIGURATIONS, linear=b[:4], quadratic=b[4:], reduction="none")
            return values @ weights + l2 * b.square().sum()

        def residual(b: torch.Tensor, l1: float, l2: float) -> torch.Tensor:
            b = b.detach().clone().requires_grad_(True)
            (gradient,) = torch.autograd.grad(smooth(b, l2), b)
            step = b.detach() - gradient
            return b.detach() - step.sign() * (step.abs() - l1).clamp(min=0)

        def minimizer(l1: float, l2: float) -> torch.Tensor:
            # The curvature of f is at most 16 here, hence steps of 1 / 16
            b = torch.zeros(8, dtype=torch.float64)
            ahead, t = b.clone(), 1.0
            for _ in range(1000):
                ahead.requires_grad_(True)
                (gradient,) = torch.autograd.grad(smooth(ahead, l2), ahead)
                z = ahead.detach() - gradient / 16
                new = z.sign() * (z.abs() - l1 / 16).clamp(min=0)
                t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
                ahead, b, t = new + (t - 1) / t_new * (new - b), new, t_new
            return b

        for l1, l2 in ((0.05, 0.0), (0.2, 0.0), (0.05, 0.05)):
            with self.subTest(l1=l1, l2=l2):
                exact = minimizer(l1, l2)
                self.assertLess(float(residual(exact, l1, l2).abs().max()), 1e-8)
                self.assertTrue(bool((exact == 0).any()))  # a proximal method selects
                for tolerance_grad in (1e-7, 1e-2):
                    fit = fit_pseudolikelihood(
                        GRAPH, self.spins, l1=l1, l2=l2, tolerance_grad=tolerance_grad
                    )
                    biases = torch.cat([fit.linear, fit.quadratic])
                    expected = float(residual(biases, l1, l2).abs().max())
                    self.assertAlmostEqual(expected, fit.grad_inf_norm, delta=1e-12)
                    self.assertEqual(fit.grad_inf_norm <= tolerance_grad, fit.converged)
                    # the residual is the size of the error of the biases
                    error = float((biases - exact).abs().max())
                    self.assertLess(error, 10 * fit.grad_inf_norm)
                    self.assertGreater(error, fit.grad_inf_norm / 10)
                    # l1 shrinks and does not select: where the minimizer holds a zero, the fit
                    # holds a small bias, and no bias of the fit is exactly zero
                    self.assertFalse(bool((biases == 0).any()))
                    self.assertLess(float(biases[exact == 0].abs().max()), l1)
        with self.subTest("Without l1 the measure is the gradient of the objective"):
            for l2 in (0.0, 0.05):
                fit = fit_pseudolikelihood(GRAPH, self.spins, l2=l2)
                biases = torch.cat([fit.linear, fit.quadratic])
                expected = float(residual(biases, 0.0, l2).abs().max())  # the gradient of f
                self.assertAlmostEqual(expected, fit.grad_inf_norm, delta=1e-12)
                self.assertTrue(fit.converged)
        with self.subTest("A fit whose minimizer is the origin stays there"):
            fit = fit_pseudolikelihood(GRAPH, self.spins, l1=5.0)
            self.assertEqual(0.0, fit.max_abs_bias)
            self.assertEqual((0.0, True), (fit.grad_inf_norm, fit.converged))

    def test_options_and_graphs(self):
        fit = fit_pseudolikelihood(GRAPH, self.spins)
        with self.subTest("Chunking is exact"):
            for sample_chunk in (7, None):
                chunked = fit_pseudolikelihood(GRAPH, self.spins, sample_chunk=sample_chunk)
                torch.testing.assert_close(chunked.linear, fit.linear, rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(chunked.quadratic, fit.quadratic, rtol=1e-5, atol=1e-6)
        with self.subTest("The scatter path gives the same estimate"):
            sparse = fit_pseudolikelihood(GRAPH, self.spins, dense=False)
            torch.testing.assert_close(sparse.linear, fit.linear, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(sparse.quadratic, fit.quadratic, rtol=1e-5, atol=1e-6)
        with self.subTest("A graph without edges fits independent spins by their log-odds"):
            graph = GraphIndex("dbac", [])
            fit = fit_pseudolikelihood(graph, self.spins)
            torch.testing.assert_close(fit.linear, -torch.atanh(self.spins.mean(0)), rtol=1e-5, atol=1e-6)
            self.assertEqual((0,), tuple(fit.quadratic.shape))
            self.assertTrue(fit.converged)
        with self.subTest("Invalid options and data"):
            for kwargs in (
                dict(sample_chunk=0), dict(sample_chunk=2.5),
                dict(l1=-1.0), dict(l1=math.nan), dict(l2=math.inf), dict(l2=math.nan),
                dict(max_iter=0), dict(max_iter=-3), dict(max_iter=2.5),
                dict(tolerance_grad=0.0), dict(tolerance_grad=-1e-7),
                dict(tolerance_grad=math.nan), dict(tolerance_grad=math.inf),
            ):
                # the error names the option
                with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, next(iter(kwargs))):
                    fit_pseudolikelihood(GRAPH, self.spins, **kwargs)
            with self.subTest("The threshold of torch's L-BFGS on small changes is not an option"):
                with self.assertRaisesRegex(TypeError, "tolerance_change"):
                    fit_pseudolikelihood(GRAPH, self.spins, tolerance_change=1e-9)
            with self.assertRaisesRegex(ValueError, "single model"):
                fit_pseudolikelihood(GRAPH, self.spins[None])
            with self.assertRaisesRegex(ValueError, r"only -1 and \+1"):
                fit_pseudolikelihood(GRAPH, self.spins * 2)
            with self.assertRaisesRegex(ValueError, r"\(\.\.\., M, 4\)"):
                fit_pseudolikelihood(GRAPH, self.spins[:, :3])


def fit_and_warnings(graph, spins, **kwargs):
    """A joint fit and the warnings that it raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = fit_pseudolikelihood(graph, spins, **kwargs)
    return fit, caught


class TestStronglyDependentData(unittest.TestCase):
    """Data can leave the joint estimate undetermined although no spin and no product along an
    edge is constant. The fit then reports it in two fields of its result and warns; the
    estimate itself is what the optimizer reached."""

    def assert_warns_once(self, fit, caught, num_samples: int, num_predicted: int):
        """One warning, attributed to the caller, that gives both numbers and both remedies."""
        (warning,) = caught
        self.assertIs(warning.category, RuntimeWarning)
        self.assertEqual(warning.filename, __file__)
        message = str(warning.message)
        self.assertIn(f"{num_predicted} of {fit.predicted.numel()}", message)
        self.assertIn(f"Largest absolute bias: {fit.max_abs_bias:.3g}", message)
        self.assertIn(f"0.5 * log(num_samples) = {0.5 * math.log(num_samples):.3g}", message)
        self.assertIn("more rows", message)
        self.assertIn("l2=1/num_samples", message)

    def assert_fields(self, graph, spins, fit):
        """The two fields are what their definitions say, computed here from the estimate."""
        biases = torch.cat([fit.linear, fit.quadratic])
        self.assertEqual(float(biases.abs().max()), fit.max_abs_bias)
        excitations = graph.excitation_energies(spins, linear=fit.linear, quadratic=fit.quadratic)
        # predicted: every row holds the spin on the side that its effective field favours
        self.assertEqual((torch.bool, (graph.n_nodes,)), (fit.predicted.dtype, tuple(fit.predicted.shape)))
        self.assertEqual((excitations < 0).all(0).tolist(), fit.predicted.tolist())

    def test_a_spin_that_its_neighbours_predict_in_every_row(self):
        # The model of examples/pseudolikelihood.py, a 4-by-4 grid, with quadratic biases five
        # times as strong, and its 20,000 deterministic rows. One spin sits on the
        # side that its neighbours favour in every row, so no row says how unlikely the other
        # side is: the biases of that spin grow for as long as the optimizer runs
        generator = torch.Generator().manual_seed(0)
        grid = nx.grid_2d_graph(4, 4)
        graph = GraphIndex(grid.nodes, grid.edges)
        linear = (0.3 * torch.randn(16, generator=generator)).double()
        quadratic = 5 * (0.5 * torch.randn(24, generator=generator)).double()
        spins = rounded_rows(graph, linear, quadratic, 20000)
        num_samples = spins.shape[0]

        fit, caught = fit_and_warnings(graph, spins)
        self.assert_fields(graph, spins, fit)
        num_predicted = int(fit.predicted.sum())
        self.assertGreaterEqual(num_predicted, 1)
        self.assert_warns_once(fit, caught, num_samples, num_predicted)
        # the message names the predicted spins by their nodes
        first = graph.nodes[int(fit.predicted.nonzero()[0])]
        self.assertIn(repr(first), str(caught[0].message))
        # The largest bias is beyond what the frequencies of the rows can show, and it is not
        # an estimate: it moves with the tolerance of the optimizer, here by more than 1
        bound = 0.5 * math.log(num_samples)
        self.assertGreater(fit.max_abs_bias, bound)
        self.assertTrue(fit.converged)
        loose, caught = fit_and_warnings(graph, spins, tolerance_grad=1e-5)
        self.assertEqual(1, len(caught))
        self.assertTrue(loose.converged)
        self.assertTrue(bool(loose.predicted.any()))
        self.assertGreater(fit.max_abs_bias, loose.max_abs_bias + 1)

        with self.subTest("A penalty bounds the estimate: the fields are filled, nothing warns"):
            bounded, caught = fit_and_warnings(graph, spins, l2=1 / num_samples)
            self.assertEqual([], caught)
            self.assert_fields(graph, spins, bounded)
            self.assertLess(bounded.max_abs_bias, bound)
            self.assertTrue(bool(bounded.predicted.any()))

    def test_too_few_rows_for_the_strength_of_the_biases(self):
        # Three spins that all penalize agreement, with planted quadratic biases 1.5, 1.2 and
        # 1.8. The two configurations in which all spins agree are due less than half a row in
        # 200, so the deterministic rows lack them, and nothing bounds the three biases: the
        # estimate grows with the optimizer's effort. No spin is predicted in every row, since
        # a spin whose neighbours disagree is free. The largest bias gives the fit away
        graph = GraphIndex("abc", [("a", "b"), ("b", "c"), ("a", "c")])
        linear = torch.tensor([0.1, -0.2, 0.05], dtype=torch.float64)
        quadratic = torch.tensor([1.5, 1.2, 1.8], dtype=torch.float64)
        spins = rounded_rows(graph, linear, quadratic, 200)
        num_samples = spins.shape[0]
        self.assertEqual(0, int((spins.sum(1).abs() == 3).sum()))

        fit, caught = fit_and_warnings(graph, spins)
        self.assert_fields(graph, spins, fit)
        self.assertFalse(bool(fit.predicted.any()))
        self.assertGreater(fit.max_abs_bias, 0.5 * math.log(num_samples))
        self.assertGreater(fit.max_abs_bias, 2 * float(quadratic.max()))
        self.assert_warns_once(fit, caught, num_samples, num_predicted=0)

        with self.subTest("A penalty bounds the estimate and nothing warns"):
            bounded, caught = fit_and_warnings(graph, spins, l2=1 / num_samples)
            self.assertEqual([], caught)
            self.assertLess(bounded.max_abs_bias, 0.5 * math.log(num_samples))
        with self.subTest("More rows determine the estimate and nothing warns"):
            # 5,000 rows hold the two configurations in which all spins agree
            spins = rounded_rows(graph, linear, quadratic, 5000)
            self.assertGreater(int((spins.sum(1).abs() == 3).sum()), 0)
            fit, caught = fit_and_warnings(graph, spins)
            self.assertEqual([], caught)
            self.assert_fields(graph, spins, fit)
            self.assertFalse(bool(fit.predicted.any()))
            self.assertLess(fit.max_abs_bias, 0.5 * math.log(spins.shape[0]))
            torch.testing.assert_close(fit.quadratic, quadratic, rtol=0, atol=0.05)

    def test_an_undetermined_estimate_can_pass_both_signs(self):
        # Documented behaviour, not a goal: the warning rests on two signs and does not see
        # every undetermined estimate. Three spins that never all agree: the six such
        # configurations, equally often, in 300,000 rows. At equal quadratic biases J the
        # gradient is 4/3 sigmoid(-4 J), which vanishes only as J grows without bound, so
        # nothing determines the three biases. Yet no spin is predicted in every row, since a
        # spin is free wherever its two neighbours disagree. And the fit stops where its
        # gradient meets the tolerance, at biases that 0.5 * log(num_samples) = 6.31 exceeds
        graph = GraphIndex("abc", [("a", "b"), ("b", "c"), ("a", "c")])
        six = [[1, 1, -1], [1, -1, 1], [-1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]
        spins = torch.tensor(six, dtype=torch.float64).repeat(50000, 1)
        bound = 0.5 * math.log(spins.shape[0])
        fits = {}
        for tolerance_grad in (1e-3, 1e-5):
            fit, caught = fit_and_warnings(
                graph, spins, tolerance_grad=tolerance_grad, sample_chunk=None
            )
            fits[tolerance_grad] = fit
            with self.subTest("The fit converges and is silent", tolerance_grad=tolerance_grad):
                self.assertTrue(fit.converged)
                self.assertEqual([], caught)
                self.assertFalse(bool(fit.predicted.any()))
                self.assertLess(fit.max_abs_bias, bound - 1)
        with self.subTest("The estimate moves with the tolerance: the data do not determine it"):
            # the gradient falls by a factor of 100 where J grows by log(100) / 4 = 1.15
            default, caught = fit_and_warnings(graph, spins, sample_chunk=None)
            self.assertGreater(fits[1e-5].max_abs_bias, fits[1e-3].max_abs_bias + 0.4)
            self.assertGreater(default.max_abs_bias, fits[1e-3].max_abs_bias + 1)
            # At the default tolerance the fit stopped between 4.3 and 6.3 in our runs, on
            # either side of bounds near these. It warns exactly when a bias passes the bound
            self.assertFalse(bool(default.predicted.any()))
            self.assertEqual(default.max_abs_bias > bound, bool(caught))
        with self.subTest("A penalty determines the estimate, whatever the tolerance"):
            l2 = 1 / spins.shape[0]
            first, _ = fit_and_warnings(graph, spins, l2=l2, sample_chunk=None)
            second, _ = fit_and_warnings(
                graph, spins, l2=l2, tolerance_grad=1e-9, sample_chunk=None
            )
            torch.testing.assert_close(first.quadratic, second.quadratic, rtol=0, atol=5e-3)
            self.assertLess(first.max_abs_bias, fits[1e-5].max_abs_bias)

    def test_well_determined_data_are_silent(self):
        spins = planted_rows(2000)
        fit, caught = fit_and_warnings(GRAPH, spins)
        self.assertEqual([], caught)
        self.assert_fields(GRAPH, spins, fit)
        self.assertFalse(bool(fit.predicted.any()))
        self.assertLess(fit.max_abs_bias, 0.5 * math.log(2000))
        with self.subTest("An isolated spin never exceeds the bound"):
            # One row of num_samples on the rarer side: the estimate is half the log odds,
            # 0.5 * log(num_samples - 1), the largest that a spin without neighbours can show
            for num_samples in (10, 1000):
                spins = torch.ones(num_samples, 1, dtype=torch.float64)
                spins[0] = -1.0
                fit, caught = fit_and_warnings(SINGLE, spins, tolerance_grad=1e-9)
                self.assertEqual([], caught)
                self.assertAlmostEqual(0.5 * math.log(num_samples - 1), fit.max_abs_bias, places=5)
        with self.subTest("A spin in a zero field is not predicted"):
            # Two balanced spins without an edge: both biases are zero, and so are both fields
            graph = GraphIndex("ab", [])
            spins = torch.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]]).repeat(5, 1)
            fit, caught = fit_and_warnings(graph, spins)
            self.assertEqual([], caught)
            self.assertEqual((0.0, [False, False]), (fit.max_abs_bias, fit.predicted.tolist()))


if __name__ == "__main__":
    unittest.main()
