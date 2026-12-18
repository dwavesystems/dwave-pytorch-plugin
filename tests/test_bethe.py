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
"""Tests of the Bethe inverse. The estimate is exact on the moments of tree models, which are
computed by enumeration, so most assertions are exact to rounding; the fit from data is checked
against the estimate from the data's own moments and, statistically, against the planted
model."""

import itertools
import math
import unittest
from unittest import mock

import torch

from dwave.plugins.torch import functional
from dwave.plugins.torch.bethe import BetheFit, bethe_inverse, fit_bethe
from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine as GRBM
from dwave.plugins.torch.pseudolikelihood import negative_log_pseudolikelihood

# A tree on six nodes (a star at node 0 with a tail 3 - 4 - 5), and the complete graph on them
NODES = list(range(6))
TREE = [(0, 1), (0, 2), (0, 3), (3, 4), (4, 5)]
COMPLETE = [(i, j) for i in NODES for j in NODES if i < j]
TREE_LINEAR = torch.tensor([0.3, -0.5, 0.1, 0.0, 0.7, -0.2], dtype=torch.float64)
TREE_QUADRATIC = torch.tensor([-0.8, 0.6, -0.4, 0.9, -0.3], dtype=torch.float64)


def enumerate_model(model: GRBM) -> tuple[torch.Tensor, torch.Tensor]:
    """Every configuration of a small model and its probability, in float64."""
    configurations = torch.tensor(
        list(itertools.product([-1.0, 1.0], repeat=model.n_nodes)), dtype=torch.float64
    )
    with torch.no_grad():
        energies = model.energy(
            configurations, linear=model.linear.double(), quadratic=model.quadratic.double()
        )
    return configurations, torch.softmax(-energies, 0)


def exact_moments(model: GRBM) -> tuple[torch.Tensor, torch.Tensor]:
    """The means and the covariance matrix of the spins of a small model, by enumeration."""
    configurations, probabilities = enumerate_model(model)
    mean = probabilities @ configurations
    covariance = (
        (configurations * probabilities[:, None]).T @ configurations - torch.outer(mean, mean)
    )
    return mean, covariance


def tree_model() -> GRBM:
    """The planted tree model, in float64 so that its biases are the planted ones exactly."""
    model = GRBM(NODES, TREE).double()
    model.set_linear(TREE_LINEAR)
    model.set_quadratic(TREE_QUADRATIC)
    return model


class TestBetheInverse(unittest.TestCase):
    def test_two_spins_hand_worked(self):
        # Two spins with P(s) = (1 + m1 s1 + m2 s2 + (c + m1 m2) s1 s2) / 4: the biases of the
        # Ising model with this table are minus the coefficients of its logarithm
        m1, m2, c = 0.3, -0.5, 0.2
        cells = {(s1, s2): (1 + m1 * s1 + m2 * s2 + (c + m1 * m2) * s1 * s2) / 4
                 for s1 in (1, -1) for s2 in (1, -1)}
        log = {key: math.log(value) for key, value in cells.items()}
        coupling = -(log[1, 1] + log[-1, -1] - log[1, -1] - log[-1, 1]) / 4
        field_1 = -(log[1, 1] + log[1, -1] - log[-1, 1] - log[-1, -1]) / 4
        field_2 = -(log[1, 1] + log[-1, 1] - log[1, -1] - log[-1, -1]) / 4
        graph = GraphIndex("ab", [("a", "b")])
        mean = torch.tensor([m1, m2], dtype=torch.float64)
        covariance = torch.tensor([[1 - m1**2, c], [c, 1 - m2**2]], dtype=torch.float64)
        fit = bethe_inverse(graph, mean, covariance)
        self.assertIsInstance(fit, BetheFit)
        self.assertEqual((fit.linear.dtype, fit.quadratic.dtype), (torch.float64, torch.float64))
        torch.testing.assert_close(fit.linear, torch.tensor([field_1, field_2], dtype=torch.float64))
        torch.testing.assert_close(fit.quadratic, torch.tensor([coupling], dtype=torch.float64))
        self.assertEqual((fit.capped.tolist(), fit.smoothing), ([False], 0.0))
        # moments given in single precision agree with each other to single precision
        single = bethe_inverse(graph, mean.float(), covariance.float())
        torch.testing.assert_close(single.quadratic, fit.quadratic, rtol=1e-6, atol=1e-6)
        # positively correlated spins are rewarded for agreeing: a negative quadratic bias
        self.assertLess(float(fit.quadratic), 0.0)

        with self.subTest("The estimate is the model of the table"):
            model = GRBM("ab", [("a", "b")], linear=fit.linear, quadratic=fit.quadratic)
            configurations, probabilities = enumerate_model(model)
            for pair, probability in zip(configurations.tolist(), probabilities.tolist()):
                self.assertAlmostEqual(probability, cells[pair[0], pair[1]], places=6)

    def test_exact_on_a_tree(self):
        # On the exact moments of a tree model the estimate is the model
        model = tree_model()
        mean, covariance = exact_moments(model)
        fit = bethe_inverse(model, mean, covariance)
        torch.testing.assert_close(fit.linear, TREE_LINEAR, rtol=0, atol=1e-12)
        torch.testing.assert_close(fit.quadratic, TREE_QUADRATIC, rtol=0, atol=1e-12)
        self.assertFalse(fit.capped.any())

        with self.subTest("On the complete graph, the edges off the tree are given zero"):
            complete = GraphIndex(NODES, COMPLETE)
            everywhere = bethe_inverse(complete, mean, covariance)
            planted = complete.quadratic_from_matrix(
                model.quadratic_matrix(TREE_QUADRATIC)
            )
            self.assertEqual(5, int((planted != 0).sum()))
            torch.testing.assert_close(everywhere.quadratic, planted, rtol=0, atol=1e-12)
            torch.testing.assert_close(everywhere.linear, TREE_LINEAR, rtol=0, atol=1e-12)

        with self.subTest("The order of the nodes and the orientation of the edges do not matter"):
            order = [3, 5, 0, 4, 2, 1]
            edges = [(v, u) for u, v in TREE[::-1]]
            permuted = GraphIndex(order, edges)
            again = bethe_inverse(permuted, mean[order], covariance[order][:, order])
            torch.testing.assert_close(again.linear, TREE_LINEAR[order], rtol=0, atol=1e-12)
            torch.testing.assert_close(again.quadratic, TREE_QUADRATIC.flip(0), rtol=0, atol=1e-12)

        with self.subTest("A graph that lacks an edge of the tree leaves it out of the fields"):
            # Without the edge (4, 5), node 5 is fitted as an independent spin: its linear bias
            # is the one of its mean alone
            pruned = bethe_inverse(GraphIndex(NODES, TREE[:-1]), mean, covariance)
            torch.testing.assert_close(pruned.quadratic, TREE_QUADRATIC[:-1], rtol=0, atol=1e-12)
            torch.testing.assert_close(pruned.linear[5], -torch.atanh(mean[5]))
            torch.testing.assert_close(pruned.linear[:4], TREE_LINEAR[:4], rtol=0, atol=1e-12)

    def test_smoothing_weakens_and_creates_nothing(self):
        model = tree_model()
        mean, covariance = exact_moments(model)
        complete = GraphIndex(NODES, COMPLETE)
        exact = bethe_inverse(complete, mean, covariance).quadratic
        on_tree = complete.quadratic_from_matrix(model.quadratic_matrix().detach()) != 0
        previous = exact.abs()
        for smoothing in (0.01, 0.2, 0.9):
            fit = bethe_inverse(complete, mean, covariance, smoothing=smoothing)
            self.assertEqual(fit.smoothing, smoothing)
            # the edges off the tree stay at zero, the others shrink without changing sign
            torch.testing.assert_close(
                fit.quadratic[~on_tree], torch.zeros(10, dtype=torch.float64), rtol=0, atol=1e-12
            )
            self.assertTrue((fit.quadratic[on_tree].abs() < previous[on_tree]).all())
            self.assertTrue((fit.quadratic[on_tree].sign() == exact[on_tree].sign()).all())
            previous = fit.quadratic.abs()

    def test_loops_are_an_approximation(self):
        # A triangle of spins that agree: the estimate reads every coupling too strong, and no
        # exception is made for a graph with loops
        model = GRBM(range(3), [(0, 1), (0, 2), (1, 2)], quadratic=torch.full((3,), -0.6))
        fit = bethe_inverse(model, *exact_moments(model))
        self.assertTrue((fit.quadratic < -0.6).all() and (fit.quadratic > -1.0).all())
        torch.testing.assert_close(fit.linear, torch.zeros(3, dtype=torch.float64), atol=1e-12, rtol=0)

    def test_capped_edges(self):
        # Strong couplings with unequal means: for two of the edges the Bethe equation has no
        # solution. Without smoothing their biases would be infinite; with smoothing they are
        # bounded, flagged, and grow as the smoothing shrinks
        model = GRBM(range(3), [(0, 1), (0, 2), (1, 2)], linear=torch.tensor([-1.0, -2.0, 1.0]),
                     quadratic=torch.tensor([2.0, -1.0, -3.0]))
        mean, covariance = exact_moments(model)
        with self.assertRaisesRegex(ValueError, "no solution for the edges .* smoothing > 0"):
            bethe_inverse(model, mean, covariance)
        with self.assertRaisesRegex(ValueError, "no solution"):  # a share that rounds to none
            bethe_inverse(model, mean, covariance, smoothing=1e-17)
        loose = bethe_inverse(model, mean, covariance, smoothing=1e-2)
        tight = bethe_inverse(model, mean, covariance, smoothing=1e-6)
        self.assertEqual(loose.capped.tolist(), tight.capped.tolist())
        self.assertTrue(loose.capped.any() and not loose.capped.all())
        self.assertTrue(loose.quadratic.isfinite().all() and tight.quadratic.isfinite().all())
        capped = loose.capped
        self.assertTrue((tight.quadratic[capped].abs() > loose.quadratic[capped].abs() + 1).all())

    def test_degenerate_inputs(self):
        with self.subTest("Moments of an integer dtype"):
            graph = GraphIndex(range(3), [(0, 1), (1, 2)])
            fit = bethe_inverse(
                graph, torch.zeros(3, dtype=torch.long), torch.eye(3, dtype=torch.long)
            )
            torch.testing.assert_close(fit.quadratic, torch.zeros(2, dtype=torch.float64))
        with self.subTest("Without edges the spins are independent, and nothing is inverted"):
            # three configurations of four spins: their covariance matrix has no inverse
            spins = torch.tensor([[1.0, 1.0, -1.0, 1.0], [-1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 1.0, -1.0]])
            fit = fit_bethe(GraphIndex(range(4), []), spins, smoothing=0.0)
            torch.testing.assert_close(fit.linear, -torch.atanh(spins.double().mean(0)))
            self.assertEqual((0,), tuple(fit.quadratic.shape))
            self.assertEqual((torch.bool, (0,)), (fit.capped.dtype, tuple(fit.capped.shape)))

    def test_validation(self):
        graph = GraphIndex(NODES, TREE)
        mean, covariance = exact_moments(tree_model())
        with self.assertRaisesRegex(ValueError, r"means of shape \(6,\)"):
            bethe_inverse(graph, mean[:5], covariance)
        with self.assertRaisesRegex(ValueError, r"covariances of shape \(6, 6\)"):
            bethe_inverse(graph, mean, covariance[:5])
        for bad in (-0.1, 1.0, math.nan):
            with self.assertRaisesRegex(ValueError, "smoothing must lie in"):
                bethe_inverse(graph, mean, covariance, smoothing=bad)
        constant = mean.clone()
        constant[2] = 1.0
        with self.assertRaisesRegex(ValueError, r"spins of nodes \[2\] are constant"):
            bethe_inverse(graph, constant, covariance)
        skewed = covariance.clone()
        skewed[0, 1] += 0.1
        with self.assertRaisesRegex(ValueError, "symmetric"):
            bethe_inverse(graph, mean, skewed)
        with self.assertRaisesRegex(ValueError, "diagonal of the covariance"):
            bethe_inverse(graph, mean, covariance + 0.1 * torch.eye(6, dtype=torch.float64))
        # a spin that repeats another: a covariance matrix without an inverse
        repeated = covariance.clone()
        repeated[1], repeated[:, 1] = covariance[0], covariance[:, 0]
        repeated[1, 1] = covariance[0, 0]
        same_mean = mean.clone()
        same_mean[1] = mean[0]
        with self.assertRaisesRegex(ValueError, "no inverse"):
            bethe_inverse(graph, same_mean, repeated)
        with self.subTest("Moments that are not finite, or not tensors, are refused by name"):
            for bad in (math.nan, math.inf):
                broken = mean.clone()
                broken[2] = bad
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    bethe_inverse(graph, broken, covariance)
                broken = covariance.clone()
                broken[0, 1] = broken[1, 0] = bad
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    bethe_inverse(graph, mean, broken)
            with self.assertRaisesRegex(TypeError, "mean must be a torch.Tensor, got list"):
                bethe_inverse(graph, mean.tolist(), covariance)
            with self.assertRaisesRegex(TypeError, "covariance must be a torch.Tensor, got ndarray"):
                bethe_inverse(graph, mean, covariance.numpy())


class TestFitBethe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exact samples of the tree model, by enumeration
        cls.model = tree_model()
        configurations, probabilities = enumerate_model(cls.model)
        generator = torch.Generator().manual_seed(0)
        rows = torch.multinomial(probabilities, 40000, replacement=True, generator=generator)
        cls.spins = configurations[rows]

    def test_is_the_inverse_of_the_moments_of_the_data(self):
        spins = self.spins
        mean = spins.mean(0)
        covariance = spins.T @ spins / spins.shape[0] - torch.outer(mean, mean)
        fit = fit_bethe(self.model, spins)
        self.assertEqual(fit.smoothing, 1 / 40001)  # one further row of independent spins
        expected = bethe_inverse(self.model, mean, covariance, smoothing=1 / 40001)
        torch.testing.assert_close(fit.linear, expected.linear, rtol=0, atol=1e-12)
        torch.testing.assert_close(fit.quadratic, expected.quadratic, rtol=0, atol=1e-12)

        with self.subTest("Single-precision spins give the same estimate"):
            again = fit_bethe(self.model, spins.float())
            torch.testing.assert_close(again.quadratic, fit.quadratic, rtol=0, atol=1e-12)

        with self.subTest("Integer spins are refused, not converted"):
            for cast in (spins.long(), spins.to(torch.int8)):
                with self.assertRaisesRegex(ValueError, "floating dtype"):
                    fit_bethe(self.model, cast)

        with self.subTest("The biases of the graph module are ignored"):
            bare = fit_bethe(GraphIndex(NODES, TREE), spins)
            torch.testing.assert_close(bare.quadratic, fit.quadratic, rtol=0, atol=0)

        with self.subTest("The sums behind the moments are the shared ones, over ten chunks"):
            # 40000 rows, 4096 at a time: whole numbers in float64, the bits of one product
            with mock.patch.object(
                functional, "column_sums_and_gram", wraps=functional.column_sums_and_gram
            ) as shared:
                again = fit_bethe(self.model, spins)
            self.assertEqual(1, shared.call_count)
            total, gram = functional.column_sums_and_gram(spins)
            self.assertTrue(torch.equal(total, spins.sum(0)))
            self.assertTrue(torch.equal(gram, spins.T @ spins))
            self.assertTrue(torch.equal(again.quadratic, fit.quadratic))

    def test_recovers_the_planted_tree(self):
        # 40000 samples: the errors are sampling noise, a few times 1 / sqrt(40000)
        fit = fit_bethe(self.model, self.spins)
        self.assertLess(float((fit.linear - TREE_LINEAR).abs().max()), 0.04)
        self.assertLess(float((fit.quadratic - TREE_QUADRATIC).abs().max()), 0.04)
        with self.subTest("On the complete graph the planted edges stand out"):
            complete = GraphIndex(NODES, COMPLETE)
            everywhere = fit_bethe(complete, self.spins).quadratic
            planted = complete.quadratic_from_matrix(self.model.quadratic_matrix(TREE_QUADRATIC)) != 0
            self.assertLess(float(everywhere[~planted].abs().max()), 0.04)
            self.assertGreater(float(everywhere[planted].abs().min()), 0.25)

    def test_smoothing_is_chosen_on_held_out_data(self):
        # The biases of a fit go into every function of the package that takes biases: here the
        # negative log-pseudolikelihood of held-out data, which a heavy smoothing worsens
        train, held_out = self.spins[:30000], self.spins[30000:]
        scores = []
        for smoothing in (None, 0.5):
            fit = fit_bethe(self.model, train, smoothing=smoothing)
            scores.append(float(negative_log_pseudolikelihood(
                self.model, held_out, linear=fit.linear, quadratic=fit.quadratic
            )))
        self.assertLess(scores[0], scores[1])

    def test_the_setters_of_a_model_take_the_estimate(self):
        # The fit is a function of a graph and data: it returns the estimate and leaves a model
        # that was passed as the graph as it is. The setters of the model write the estimate
        # in, cast to the dtype of the model
        model = GRBM(NODES, TREE)
        before = model.quadratic.detach().clone()
        fit = fit_bethe(model, self.spins, smoothing=0.01)
        self.assertEqual(fit.smoothing, 0.01)
        torch.testing.assert_close(model.quadratic.detach(), before, rtol=0, atol=0)
        model.set_linear(fit.linear)
        model.set_quadratic(fit.quadratic)
        self.assertEqual(model.linear.dtype, torch.float32)
        torch.testing.assert_close(model.linear, fit.linear.float())
        torch.testing.assert_close(model.quadratic, fit.quadratic.float())
        self.assertTrue(model.linear.requires_grad and model.quadratic.requires_grad)
        with self.subTest("A model with hidden units cannot be fitted: its data lack columns"):
            # the fit takes one column per node, and the data hold the visible ones only
            hidden = GRBM(NODES, TREE, hidden_nodes=[5])
            with self.assertRaisesRegex(ValueError, r"shape \(\.\.\., M, 6\)"):
                fit_bethe(hidden, self.spins[:, :5])

    def test_validation(self):
        graph = GraphIndex(NODES, TREE)
        with self.assertRaisesRegex(ValueError, r"shape \(\.\.\., M, 6\)"):
            fit_bethe(graph, self.spins[:, :5])
        with self.assertRaisesRegex(ValueError, "fits a single model"):
            fit_bethe(graph, self.spins.reshape(4, 10000, 6))
        with self.assertRaisesRegex(ValueError, r"only -1 and \+1"):
            fit_bethe(graph, 0.5 * self.spins)
        with self.subTest("Spins that break the convention of the package raise a named error"):
            with self.assertRaisesRegex(ValueError, "these are bits"):
                fit_bethe(graph, (self.spins + 1) / 2)
            with self.assertRaisesRegex(ValueError, "floating dtype"):
                fit_bethe(graph, self.spins > 0)
            with self.assertRaisesRegex(ValueError, "At least one sample"):
                fit_bethe(graph, self.spins[:0])
            with self.assertRaisesRegex(TypeError, "must be a torch.Tensor, got list"):
                fit_bethe(graph, self.spins[:8].tolist())
        constant = self.spins.clone()
        constant[:, 3] = 1.0
        with self.assertRaisesRegex(ValueError, r"spins of nodes \[3\] are constant"):
            fit_bethe(graph, constant)
        # fewer rows than nodes, none of whose spins is constant
        few = -torch.ones(5, 6)
        few[torch.arange(5), torch.arange(5)] = 1.0
        few[:2, 5] = 1.0
        with self.assertRaisesRegex(ValueError, "no inverse"):
            fit_bethe(graph, few)
        with self.assertRaisesRegex(ValueError, "smoothing must lie in"):
            fit_bethe(graph, self.spins, smoothing=1.5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda(self):
        # The estimate is computed on the device of the graph, wherever the spins are
        graph = GraphIndex(NODES, TREE).cuda()
        fit = fit_bethe(graph, self.spins)
        self.assertEqual((fit.linear.device.type, fit.capped.device.type), ("cuda", "cuda"))
        on_cpu = fit_bethe(GraphIndex(NODES, TREE), self.spins)
        torch.testing.assert_close(fit.quadratic.cpu(), on_cpu.quadratic, rtol=1e-10, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
