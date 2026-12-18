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
import unittest.mock

import torch

from dwave.plugins.torch import functional as F

# The triangle a, b, c with the dangling node d, in the column order (d, b, a, c): four
# spins, the edges ab, ac, ad, bc as pairs of column indices
EDGE_I = torch.tensor([1, 2, 0, 1])
EDGE_J = torch.tensor([2, 3, 2, 3])
LINEAR = torch.tensor([1.0, -2.0, 3.0, 0.0], dtype=torch.float64)  # h_d, h_b, h_a, h_c
QUADRATIC = torch.tensor([1.0, 2.0, 3.0, -4.0], dtype=torch.float64)  # J_ab, J_ac, J_ad, J_bc
MATRIX = torch.zeros(4, 4, dtype=torch.float64)
MATRIX[EDGE_I, EDGE_J] = QUADRATIC
MATRIX[EDGE_J, EDGE_I] = QUADRATIC
# Four configurations (s_d, s_b, s_a, s_c) and their energies sum_i h_i s_i + sum_ij J_ij s_i s_j;
# the third, for example, has energy (1 + 2 + 3 + 0) + (-1 - 2 + 3 - 4) = 6 - 4 = 2
SPINS = torch.tensor([[1.0, 1.0, 1.0, 1.0],
                      [-1.0, -1.0, -1.0, -1.0],
                      [1.0, -1.0, 1.0, -1.0],
                      [1.0, 1.0, -1.0, -1.0]], dtype=torch.float64)
ENERGIES = torch.tensor([4.0, 0.0, 2.0, -2.0], dtype=torch.float64)
# The effective fields h_k + sum_l J_kl s_l of the third configuration:
# for d 1 + 3, for b -2 + 1 + 4, for a 3 - 1 - 2 + 3 and for c 0 + 2 + 4
FIELDS_THIRD = torch.tensor([4.0, 3.0, 3.0, 6.0], dtype=torch.float64)


def all_spins(n: int) -> torch.Tensor:
    """Every configuration of ``n`` spins, one per row."""
    return torch.tensor(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=torch.float64)


class TestLogTwoCosh(unittest.TestCase):
    def test_values(self):
        x = torch.linspace(-5, 5, 41, dtype=torch.float64)
        torch.testing.assert_close(F.log_two_cosh(x), torch.log(2 * torch.cosh(x)))
        self.assertAlmostEqual(math.log(2.0), float(F.log_two_cosh(torch.zeros((), dtype=torch.float64))))

    def test_large_arguments_do_not_overflow(self):
        x = torch.tensor([-1e4, 800.0, 1e30], dtype=torch.float64)
        torch.testing.assert_close(F.log_two_cosh(x), x.abs())
        self.assertTrue(bool(F.log_two_cosh(torch.tensor([200.0])).isfinite().all()))  # float32


class TestEnergy(unittest.TestCase):
    def test_hand_worked_values(self):
        torch.testing.assert_close(F.energy(SPINS, LINEAR, MATRIX), ENERGIES)
        torch.testing.assert_close(F.energy(SPINS[2], LINEAR, MATRIX), ENERGIES[2])

    def test_is_the_sum_over_nodes_and_edges(self):
        generator = torch.Generator().manual_seed(0)
        spins = all_spins(4)
        linear = torch.randn(4, dtype=torch.float64, generator=generator)
        quadratic = torch.randn(4, dtype=torch.float64, generator=generator)
        matrix = torch.zeros(4, 4, dtype=torch.float64)
        matrix[EDGE_I, EDGE_J] = quadratic
        matrix[EDGE_J, EDGE_I] = quadratic
        expected = spins @ linear + (spins[:, EDGE_I] * spins[:, EDGE_J]) @ quadratic
        torch.testing.assert_close(F.energy(spins, linear, matrix), expected)

    def test_without_couplings(self):
        torch.testing.assert_close(F.energy(SPINS, LINEAR), SPINS @ LINEAR)

    def test_a_batch_of_models(self):
        # A second model with the biases negated and the couplings doubled
        linear = torch.stack([LINEAR, -LINEAR]).unsqueeze(-2)  # (2, 1, 4)
        matrix = torch.stack([MATRIX, 2 * MATRIX])  # (2, 4, 4)
        spins = SPINS.expand(2, 4, 4)
        second = -(SPINS @ LINEAR) + 2 * (ENERGIES - SPINS @ LINEAR)
        torch.testing.assert_close(F.energy(spins, linear, matrix), torch.stack([ENERGIES, second]))

    def test_sum_dtype(self):
        value = F.energy(SPINS.float(), LINEAR.float(), MATRIX.float(), dtype=torch.float64)
        self.assertEqual(torch.float64, value.dtype)
        torch.testing.assert_close(value, ENERGIES)
        self.assertEqual(torch.float32, F.energy(SPINS.float(), LINEAR.float(), MATRIX.float()).dtype)

    def test_gradients_reach_the_biases(self):
        linear = LINEAR.clone().requires_grad_()
        matrix = MATRIX.clone().requires_grad_()
        F.energy(SPINS[2], linear, matrix).backward()
        torch.testing.assert_close(linear.grad, SPINS[2])
        # every edge sits at two positions of the matrix, each with half of its gradient
        torch.testing.assert_close(matrix.grad, 0.5 * torch.outer(SPINS[2], SPINS[2]))


class TestEffectiveField(unittest.TestCase):
    def test_hand_worked_values(self):
        torch.testing.assert_close(F.effective_field(SPINS[2], LINEAR, MATRIX), FIELDS_THIRD)
        idx = torch.tensor([3, 0])
        torch.testing.assert_close(
            F.effective_field(SPINS, LINEAR, MATRIX, idx)[2], FIELDS_THIRD[idx]
        )

    def test_is_the_derivative_of_the_energy(self):
        spins = SPINS.clone().requires_grad_()
        F.energy(spins, LINEAR, MATRIX).sum().backward()
        torch.testing.assert_close(F.effective_field(SPINS, LINEAR, MATRIX), spins.grad)

    def test_flipping_a_spin_releases_twice_its_spin_times_its_field(self):
        spins = all_spins(4)
        fields = F.effective_field(spins, LINEAR, MATRIX)
        for k in range(4):
            flipped = spins.clone()
            flipped[:, k] *= -1
            released = F.energy(spins, LINEAR, MATRIX) - F.energy(flipped, LINEAR, MATRIX)
            torch.testing.assert_close(released, 2 * spins[:, k] * fields[:, k])

    def test_excitation_energies(self):
        spins = all_spins(4)
        fields = F.effective_field(spins, LINEAR, MATRIX)
        released = F.excitation_energies(spins, fields)
        for k in range(4):
            flipped = spins.clone()
            flipped[:, k] *= -1
            expected = F.energy(spins, LINEAR, MATRIX) - F.energy(flipped, LINEAR, MATRIX)
            torch.testing.assert_close(released[:, k], expected)
        # The conditional probability of a spin's value given the others, by enumeration
        weights = torch.exp(-F.energy(spins, LINEAR, MATRIX))
        for k in range(4):
            flipped = spins.clone()
            flipped[:, k] *= -1
            flipped_weights = torch.exp(-F.energy(flipped, LINEAR, MATRIX))
            torch.testing.assert_close(
                torch.sigmoid(-released[:, k]), weights / (weights + flipped_weights)
            )

    def test_a_zero_entry_contributes_nothing(self):
        partial = SPINS[2].clone()
        partial[1] = 0.0  # s_b unknown: a's field loses J_ab s_b = -1, c's loses J_bc s_b = 4
        expected = FIELDS_THIRD + torch.tensor([0.0, 0.0, 1.0, -4.0], dtype=torch.float64)
        torch.testing.assert_close(F.effective_field(partial, LINEAR, MATRIX), expected)

    def test_scatters_over_the_edges_give_the_same_fields(self):
        scattered = F.scattered_effective_field(SPINS, LINEAR, QUADRATIC, EDGE_I, EDGE_J)
        torch.testing.assert_close(scattered, F.effective_field(SPINS, LINEAR, MATRIX))
        idx = torch.tensor([2, 1])
        torch.testing.assert_close(
            F.scattered_effective_field(SPINS, LINEAR, QUADRATIC, EDGE_I, EDGE_J, idx),
            F.effective_field(SPINS, LINEAR, MATRIX, idx),
        )
        with self.subTest("A batch of models"):
            linear = torch.stack([LINEAR, -LINEAR]).unsqueeze(-2)
            quadratic = torch.stack([QUADRATIC, 2 * QUADRATIC]).unsqueeze(-2)
            matrix = torch.stack([MATRIX, 2 * MATRIX])
            spins = SPINS.expand(2, 4, 4)
            torch.testing.assert_close(
                F.scattered_effective_field(spins, linear, quadratic, EDGE_I, EDGE_J),
                F.effective_field(spins, linear, matrix),
            )


class TestSufficientStatistics(unittest.TestCase):
    def test_energy_is_their_inner_product_with_the_biases(self):
        statistics = F.sufficient_statistics(SPINS, EDGE_I, EDGE_J)
        self.assertEqual((4, 8), tuple(statistics.shape))
        torch.testing.assert_close(statistics @ torch.cat([LINEAR, QUADRATIC]), ENERGIES)
        torch.testing.assert_close(statistics[:, :4], SPINS)
        # the products along ab, ac, ad, bc of the third configuration (d, b, a, c) = (+, -, +, -)
        torch.testing.assert_close(
            statistics[2, 4:], torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=torch.float64)
        )


class TestColumnSumsAndGram(unittest.TestCase):
    @staticmethod
    def random_spins(rows: int, n: int, seed: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        return 2.0 * torch.randint(0, 2, (rows, n), generator=generator) - 1  # float32

    def test_hand_worked_values(self):
        # The columns d, b, a, c of the four configurations sum to 2, 0, 0, -2. Two columns
        # agree in three rows and differ in one where their entry of the Gram matrix is 2, and
        # agree in two rows where it is 0: d with b and a, b with c, a with c; d with c, b with a
        sums, gram = F.column_sums_and_gram(SPINS)
        self.assertEqual((torch.float64, torch.float64), (sums.dtype, gram.dtype))
        self.assertEqual([2.0, 0.0, 0.0, -2.0], sums.tolist())
        self.assertEqual(
            [[4.0, 2.0, 2.0, 0.0],
             [2.0, 4.0, 0.0, 2.0],
             [2.0, 0.0, 4.0, 2.0],
             [0.0, 2.0, 2.0, 4.0]],
            gram.tolist(),
        )
        # The products along the edges ab, ac, ad, bc are entries of the Gram matrix
        self.assertEqual([0.0, 2.0, 2.0, 2.0], gram[EDGE_I, EDGE_J].tolist())

    def test_sums_of_spins_do_not_depend_on_the_chunks_or_on_the_dtype(self):
        # Sums of -1 and +1 are whole numbers, exact in float64: the same bits whatever the
        # chunks and whatever floating dtype the spins come in
        spins = self.random_spins(1000, 7, seed=1)
        expected = (spins.double().sum(0), spins.double().T @ spins.double())
        for chunk in (1, 3, 999, 1000, 4096):
            for cast in (torch.float32, torch.float64, torch.float16):
                with self.subTest(chunk=chunk, dtype=cast):
                    sums, gram = F.column_sums_and_gram(spins.to(cast), chunk=chunk)
                    self.assertEqual((torch.float64, torch.float64), (sums.dtype, gram.dtype))
                    self.assertTrue(torch.equal(sums, expected[0]))
                    self.assertTrue(torch.equal(gram, expected[1]))
        with self.subTest("The default chunk of 4096 rows, crossed twice"):
            spins = self.random_spins(9001, 5, seed=2)
            sums, gram = F.column_sums_and_gram(spins)
            self.assertTrue(torch.equal(sums, spins.double().sum(0)))
            self.assertTrue(torch.equal(gram, spins.double().T @ spins.double()))

    def test_dtype_and_device_of_the_result(self):
        spins = self.random_spins(50, 4, seed=3)
        sums, gram = F.column_sums_and_gram(spins, dtype=torch.float32, device=torch.device("cpu"))
        self.assertEqual((torch.float32, torch.float32), (sums.dtype, gram.dtype))
        self.assertEqual((spins.device, spins.device), (sums.device, gram.device))
        self.assertEqual(((4,), (4, 4)), (tuple(sums.shape), tuple(gram.shape)))
        self.assertTrue(torch.equal(gram, spins.T @ spins))  # whole numbers below 2 ** 24
        with self.subTest("No row"):
            sums, gram = F.column_sums_and_gram(spins[:0])
            self.assertTrue(torch.equal(sums, torch.zeros(4, dtype=torch.float64)))
            self.assertTrue(torch.equal(gram, torch.zeros(4, 4, dtype=torch.float64)))

    def test_the_spins_are_left_as_they_are(self):
        spins = self.random_spins(20, 3, seed=4)
        before = spins.clone()
        for chunk in (7, 20):
            F.column_sums_and_gram(spins, chunk=chunk, dtype=torch.float32)
            self.assertTrue(torch.equal(spins, before))

    def test_soft_spins_and_gradients(self):
        # Values between -1 and +1 are summed by the same formulas, and gradients reach them,
        # through one chunk and through several
        generator = torch.Generator().manual_seed(5)
        soft = (2 * torch.rand(9, 6, dtype=torch.float64, generator=generator) - 1).requires_grad_()
        expected = soft.sum(0).sum() + (soft.T @ soft).square().sum()
        expected_gradient, = torch.autograd.grad(expected, soft)
        for chunk in (9, 4, 1):
            with self.subTest(chunk=chunk):
                sums, gram = F.column_sums_and_gram(soft, chunk=chunk)
                torch.testing.assert_close(sums, soft.sum(0))
                torch.testing.assert_close(gram, soft.T @ soft)
                gradient, = torch.autograd.grad(sums.sum() + gram.square().sum(), soft)
                torch.testing.assert_close(gradient, expected_gradient)


class TestMoments(unittest.TestCase):
    @staticmethod
    def random_graph(n: int, num_edges: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The endpoints of ``num_edges`` random pairs of ``n`` spins."""
        generator = torch.Generator().manual_seed(seed)
        pairs = torch.randint(0, n, (2, num_edges), generator=generator)
        return pairs[0], pairs[1]

    @staticmethod
    def random_spins(*shape: int, seed: int) -> torch.Tensor:
        generator = torch.Generator().manual_seed(seed)
        return 2.0 * torch.randint(0, 2, shape, generator=generator) - 1

    def test_hand_worked_values(self):
        # The spins d, b, a, c of the four configurations sum to 2, 0, 0, -2, and their
        # products along ab, ac, ad, bc to 0, 2, 2, 2
        expected = torch.tensor([0.5, 0.0, 0.0, -0.5, 0.0, 0.5, 0.5, 0.5], dtype=torch.float64)
        moments = F.moments(SPINS, EDGE_I, EDGE_J)
        self.assertEqual(torch.float64, moments.dtype)
        torch.testing.assert_close(moments, expected)
        # The mean energy is their inner product with the biases
        self.assertAlmostEqual(
            float(ENERGIES.mean()), float(moments @ torch.cat([LINEAR, QUADRATIC])), places=12
        )

    def test_is_the_mean_of_the_sufficient_statistics_on_both_routes(self):
        # 300 spins take the sums over the edges with 100 edges and the Gram matrix with 5000;
        # up to 256 spins always take the Gram matrix. Sums of -1 and +1 are exact, so the two
        # sides differ by the rounding of one division at most
        for n, num_edges in ((300, 100), (300, 5000), (40, 30), (2000, 10)):
            with self.subTest(n=n, num_edges=num_edges):
                edge_i, edge_j = self.random_graph(n, num_edges, seed=n + num_edges)
                spins = self.random_spins(50, n, seed=1)
                expected = F.sufficient_statistics(spins, edge_i, edge_j).mean(0)
                moments = F.moments(spins, edge_i, edge_j)
                self.assertEqual((n + num_edges,), tuple(moments.shape))
                torch.testing.assert_close(moments, expected, rtol=0, atol=1e-7)

    def test_the_two_routes_agree(self):
        # The same spins and edges by the Gram matrix and by the sums over the edges: the route
        # is chosen by the number of spins, so 240 further spins without an edge change it
        edge_i, edge_j = self.random_graph(60, 500, seed=3)
        spins = self.random_spins(37, 300, seed=4)
        dense = F.moments(spins[:, :60], edge_i, edge_j)  # 60 spins: the Gram matrix
        sparse = F.moments(spins, edge_i, edge_j)  # 300 spins, 300 ** 2 > 100 * 500: the edges
        self.assertTrue(torch.equal(sparse[300:], dense[60:]))
        self.assertTrue(torch.equal(sparse[:60], dense[:60]))

    def test_the_gram_route_is_the_shared_sums_in_one_chunk(self):
        # The Gram matrix comes from column_sums_and_gram, with all the rows as one chunk in the
        # dtype of the spins: one matrix product, and the bits of spins.T @ spins
        edge_i, edge_j = self.random_graph(60, 500, seed=3)
        generator = torch.Generator().manual_seed(12)
        soft = 2 * torch.rand(37, 300, generator=generator) - 1  # float32, not whole numbers
        with unittest.mock.patch.object(
            F, "column_sums_and_gram", wraps=F.column_sums_and_gram
        ) as shared:
            dense = F.moments(soft[:, :60], edge_i, edge_j)
            self.assertEqual(1, shared.call_count)
            self.assertEqual(dict(chunk=37, dtype=torch.float32), shared.call_args.kwargs)
            F.moments(soft, edge_i, edge_j)  # the sums over the edges need no Gram matrix
            self.assertEqual(1, shared.call_count)
        rows = soft[:, :60]
        expected = torch.cat([rows.sum(0), (rows.T @ rows)[edge_i, edge_j]]) / 37
        self.assertTrue(torch.equal(dense, expected))

    def test_sums_over_the_edges_in_chunks(self):
        edge_i, edge_j = self.random_graph(400, 300, seed=5)
        spins = self.random_spins(23, 400, seed=6)
        whole = F.moments(spins, edge_i, edge_j)
        torch.testing.assert_close(
            whole, F.sufficient_statistics(spins, edge_i, edge_j).mean(0), rtol=0, atol=1e-7
        )
        for chunk in (64, 1, 23 * 300):  # two edges at a time, one edge, all edges at once
            with unittest.mock.patch.object(F, "_MOMENTS_CHUNK", chunk):
                self.assertTrue(torch.equal(F.moments(spins, edge_i, edge_j), whole), chunk)

    def test_all_leading_dimensions_are_averaged_over(self):
        edge_i, edge_j = self.random_graph(300, 100, seed=7)
        spins = self.random_spins(3, 2, 7, 300, seed=8)
        self.assertTrue(torch.equal(
            F.moments(spins, edge_i, edge_j), F.moments(spins.reshape(42, 300), edge_i, edge_j)
        ))
        single = F.moments(SPINS[2], EDGE_I, EDGE_J)  # one configuration: its own statistics
        torch.testing.assert_close(single, F.sufficient_statistics(SPINS[2], EDGE_I, EDGE_J))

    def test_relaxed_spins_and_gradients(self):
        # Values between -1 and +1 are averaged by the same formulas, and gradients reach them
        for n, num_edges in ((300, 100), (300, 5000)):
            with self.subTest(n=n, num_edges=num_edges):
                edge_i, edge_j = self.random_graph(n, num_edges, seed=9)
                generator = torch.Generator().manual_seed(10)
                relaxed = (2 * torch.rand(9, n, dtype=torch.float64, generator=generator) - 1)
                relaxed.requires_grad_()
                moments = F.moments(relaxed, edge_i, edge_j)
                expected = F.sufficient_statistics(relaxed, edge_i, edge_j).mean(0)
                torch.testing.assert_close(moments, expected)
                gradient, = torch.autograd.grad(moments.sum(), relaxed)
                expected_gradient, = torch.autograd.grad(expected.sum(), relaxed)
                torch.testing.assert_close(gradient, expected_gradient)

    def test_without_edges(self):
        empty = torch.empty(0, dtype=torch.long)
        for n in (5, 400):  # the Gram matrix, and the sums over no edge
            spins = self.random_spins(11, n, seed=n)
            torch.testing.assert_close(F.moments(spins, empty, empty), spins.mean(0))


class TestFreeEnergy(unittest.TestCase):
    def test_is_the_sum_over_the_summed_out_spins(self):
        # Kept spins b and a (coupled by J_ab); summed out d (coupled to a) and c (coupled to a
        # and b). No edge joins d and c, so the sum over them is closed. In the column order
        # (d, b, a, c): kept = [1, 2], summed = [0, 3].
        kept, summed = torch.tensor([1, 2]), torch.tensor([0, 3])
        configurations = all_spins(4)
        for beta in (1.0, 0.3, 2.5):
            weights = torch.exp(-beta * F.energy(configurations, LINEAR, MATRIX))
            for v in all_spins(2):
                rows = (configurations[:, kept] == v).all(-1)
                kept_energy = F.energy(v, LINEAR[kept], MATRIX[kept.unsqueeze(-1), kept])
                fields = LINEAR[summed] + v @ MATRIX[kept.unsqueeze(-1), summed]
                free = F.free_energy(kept_energy, fields, beta)
                self.assertAlmostEqual(float(weights[rows].sum().log()), -float(free), places=10)

    def test_without_summed_out_spins_it_is_the_scaled_energy(self):
        fields = torch.zeros(4, 0, dtype=torch.float64)
        torch.testing.assert_close(F.free_energy(ENERGIES, fields, 0.5), 0.5 * ENERGIES)

    def test_inverse_temperatures_broadcast(self):
        fields = SPINS @ MATRIX[:, :2]  # any fields of shape (4, 2)
        betas = torch.tensor([[0.5], [2.0]], dtype=torch.float64)
        both = F.free_energy(ENERGIES, fields, betas)
        self.assertEqual((2, 4), tuple(both.shape))
        torch.testing.assert_close(both[0], F.free_energy(ENERGIES, fields, 0.5))
        torch.testing.assert_close(both[1], F.free_energy(ENERGIES, fields, 2.0))


class TestDrawSpins(unittest.TestCase):
    def test_spins_follow_their_fields(self):
        generator = torch.Generator().manual_seed(1)
        fields = torch.tensor([-1.5, -0.2, 0.0, 0.4, 2.0])
        for beta in (1.0, 0.5):
            draws = F.draw_spins(fields.expand(200_000, 5), beta, generator=generator)
            self.assertEqual(torch.float32, draws.dtype)
            self.assertTrue(bool((draws.abs() == 1).all()))
            probability = torch.sigmoid(-2.0 * beta * fields)
            frequency = (draws == 1).float().mean(0)
            # four standard errors of a frequency of 200,000 draws
            tolerance = 4 * torch.sqrt(probability * (1 - probability) / 200_000)
            self.assertTrue(bool(((frequency - probability).abs() <= tolerance).all()))

    def test_inverse_temperatures_broadcast_and_the_generator_decides_the_draws(self):
        fields = torch.full((3, 1000, 2), 0.3)
        betas = torch.tensor([0.0, 1.0, 50.0]).view(3, 1, 1)
        first = F.draw_spins(fields, betas, generator=torch.Generator().manual_seed(7))
        again = F.draw_spins(fields, betas, generator=torch.Generator().manual_seed(7))
        self.assertTrue(torch.equal(first, again))
        self.assertLess(abs(float(first[0].mean())), 0.1)  # fair coins at inverse temperature 0
        self.assertEqual(-1.0, float(first[2].mean()))  # the field wins at a high one


# ---------------------------------------------------------------- one block-Gibbs sweep ----------
# The sweep is tested exactly. Its transition probabilities between all 16 configurations of the
# four spins are read off the probabilities it draws with, and compared with those that follow
# from the energies of the configurations alone.

# Biases small enough that no transition is rare: 0.3 times those above
SWEEP_LINEAR, SWEEP_QUADRATIC, SWEEP_MATRIX = 0.3 * LINEAR, 0.3 * QUADRATIC, 0.3 * MATRIX
# Blocks in the column order (d, b, a, c): a is coupled to the three others and is a block of its
# own; no edge joins d and b; c is coupled to b
BLOCKS = [torch.tensor([2]), torch.tensor([0, 1]), torch.tensor([3])]


def log_weights(beta: float, tilt: torch.Tensor | None = None, linear=SWEEP_LINEAR,
                quadratic=SWEEP_QUADRATIC) -> torch.Tensor:
    """Logarithms of the unnormalized probabilities exp(-beta E(s) - t . s) of all configurations,
    with the energy as the sum over nodes and edges."""
    spins = all_spins(4)
    energies = spins @ linear + (spins[:, EDGE_I] * spins[:, EDGE_J]) @ quadratic
    return -beta * energies - (0.0 if tilt is None else spins @ tilt)


def exact_sweep(blocks, log_weight: torch.Tensor, fixed: torch.Tensor | None = None) -> torch.Tensor:
    """Transition probabilities of one sweep between all configurations, of shape ``(16, 16)``.

    Drawing a block anew moves a configuration to every configuration that agrees with it outside
    the block's spins that are not held, with probability proportional to the weight of that
    configuration. A sweep is the product of these transitions in the order of the blocks.
    Nothing here uses an effective field, or that the spins of a block are independent.
    """
    spins = all_spins(4)
    sweep = torch.eye(16, dtype=torch.float64)
    for block in blocks:
        drawn = [k for k in block.tolist() if fixed is None or not bool(fixed[k])]
        others = [k for k in range(4) if k not in drawn]
        agree = (spins[:, None, others] == spins[None, :, others]).all(-1)
        move = agree * torch.exp(log_weight)
        sweep = sweep @ (move / move.sum(-1, keepdim=True))
    return sweep


def sweep_probabilities(blocks, linear, quadratic_matrix, beta=1.0, *, tilt=None, fixed=None,
                        leading: tuple[int, ...] = ()) -> torch.Tensor:
    """Transition probabilities of ``F.block_gibbs_sweep_`` between all configurations, of shape
    ``(*leading, 16, 16)``, without sampling error.

    Every pair of a first and a last configuration is one row of spins that starts at the first.
    ``torch.bernoulli`` is replaced by the draws that lead to the last, and the probabilities that
    the sweep hands it for these draws are multiplied. A row that ends elsewhere, because a spin
    was held, has probability zero.
    """
    spins = all_spins(4)
    first, last = spins.repeat_interleave(16, 0), spins.repeat(16, 1)
    probability = torch.ones(*leading, 256, dtype=torch.float64)
    order = iter(blocks)

    def forced(probabilities, *, generator=None):
        nonlocal probability
        block = next(order)
        up = last[:, block] > 0
        factor = torch.where(up, probabilities, 1 - probabilities)
        if fixed is not None:  # the draw of a held spin is discarded
            factor = torch.where(fixed[..., block], torch.ones_like(factor), factor)
        probability = probability * factor.prod(-1)
        return up.expand_as(probabilities).to(probabilities.dtype)

    chains = first.expand(*leading, 256, 4).clone()
    with unittest.mock.patch("torch.bernoulli", side_effect=forced):
        out = F.block_gibbs_sweep_(chains, blocks, linear, quadratic_matrix, beta, tilt=tilt, fixed=fixed)
    reached = (out == last).all(-1)
    return torch.where(reached, probability, torch.zeros_like(probability)).reshape(*leading, 16, 16)


class TestBlockGibbsSweep(unittest.TestCase):
    def assert_sweep(self, got: torch.Tensor, expected: torch.Tensor, log_weight: torch.Tensor) -> None:
        """The transition probabilities are the exact ones, each row sums to one, and the
        distribution of the weights is stationary."""
        torch.testing.assert_close(got, expected, rtol=0, atol=1e-12)
        torch.testing.assert_close(got.sum(-1), torch.ones(16, dtype=torch.float64))
        distribution = torch.softmax(log_weight, 0)
        torch.testing.assert_close(distribution @ got, distribution, rtol=0, atol=1e-12)

    def test_transition_probabilities(self):
        for beta in (0.0, 1.0, 2.5):
            got = sweep_probabilities(BLOCKS, SWEEP_LINEAR, SWEEP_MATRIX, beta)
            self.assert_sweep(got, exact_sweep(BLOCKS, log_weights(beta)), log_weights(beta))
        with self.subTest("At inverse temperature 0 every sweep draws uniform spins"):
            got = sweep_probabilities(BLOCKS, SWEEP_LINEAR, SWEEP_MATRIX, 0.0)
            torch.testing.assert_close(got, torch.full((16, 16), 1 / 16, dtype=torch.float64))
        with self.subTest("The blocks are drawn in the order given"):
            backwards = BLOCKS[::-1]
            got = sweep_probabilities(backwards, SWEEP_LINEAR, SWEEP_MATRIX, 1.0)
            self.assert_sweep(got, exact_sweep(backwards, log_weights(1.0)), log_weights(1.0))
            forwards = exact_sweep(BLOCKS, log_weights(1.0))
            self.assertGreater(float((got - forwards).abs().max()), 0.01)
        with self.subTest("Blocks that are not blocks are not a Gibbs sweep"):
            # b and c are coupled: drawn together as if independent, they miss the distribution
            coupled = [torch.tensor([2]), torch.tensor([0]), torch.tensor([1, 3])]
            got = sweep_probabilities(coupled, SWEEP_LINEAR, SWEEP_MATRIX, 1.0)
            distribution = torch.softmax(log_weights(1.0), 0)
            self.assertGreater(float((distribution @ got - distribution).abs().max()), 0.01)

    def test_tilt_is_a_field_that_the_inverse_temperature_does_not_multiply(self):
        tilt = torch.tensor([0.4, -0.7, 0.2, 1.1], dtype=torch.float64)
        for beta in (0.0, 0.6, 1.0):
            got = sweep_probabilities(BLOCKS, SWEEP_LINEAR, SWEEP_MATRIX, beta, tilt=tilt)
            weights = log_weights(beta, tilt)
            self.assert_sweep(got, exact_sweep(BLOCKS, weights), weights)
        with self.subTest("At inverse temperature 0 the tilt alone decides"):
            # independent spins that are +1 with probability sigmoid(-2 t), whatever the start
            got = sweep_probabilities(BLOCKS, SWEEP_LINEAR, SWEEP_MATRIX, 0.0, tilt=tilt)
            up = torch.sigmoid(-2 * tilt)
            independent = torch.where(all_spins(4) > 0, up, 1 - up).prod(-1)
            torch.testing.assert_close(got, independent.expand(16, 16), rtol=0, atol=1e-12)

    def test_a_ladder_of_inverse_temperatures(self):
        # Three rungs on the path from independent spins with the linear biases `base` to the
        # model: the inverse temperatures lead the spins as a dimension, the tilts follow them
        betas = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
        base = torch.tensor([0.4, -0.7, 0.2, 1.1], dtype=torch.float64)
        tilt = (1 - betas).view(3, 1, 1) * base
        got = sweep_probabilities(
            BLOCKS, SWEEP_LINEAR, SWEEP_MATRIX, betas.view(3, 1, 1), tilt=tilt, leading=(3,)
        )
        self.assertEqual((3, 16, 16), tuple(got.shape))
        for rung, beta in enumerate(betas.tolist()):
            weights = log_weights(beta, (1 - beta) * base)
            self.assert_sweep(got[rung], exact_sweep(BLOCKS, weights), weights)
        with self.subTest("Without a tilt"):
            got = sweep_probabilities(BLOCKS, SWEEP_LINEAR, SWEEP_MATRIX, betas.view(3, 1, 1), leading=(3,))
            for rung, beta in enumerate(betas.tolist()):
                self.assert_sweep(got[rung], exact_sweep(BLOCKS, log_weights(beta)), log_weights(beta))

    def test_fixed_spins_are_held(self):
        tilt = torch.tensor([0.4, -0.7, 0.2, 1.1], dtype=torch.float64)
        weights = log_weights(0.8, tilt)
        for held in ([1, 3], [2], [], [0, 1, 2, 3]):
            fixed = torch.zeros(4, dtype=torch.bool)
            fixed[held] = True
            got = sweep_probabilities(BLOCKS, SWEEP_LINEAR, SWEEP_MATRIX, 0.8, tilt=tilt, fixed=fixed)
            self.assert_sweep(got, exact_sweep(BLOCKS, weights, fixed), weights)
        with self.subTest("Every spin held: nothing moves"):  # the last of the four cases
            torch.testing.assert_close(got, torch.eye(16, dtype=torch.float64))
        with self.subTest("Rows that hold different spins"):
            generator = torch.Generator().manual_seed(0)
            spins = all_spins(4).repeat(50, 1)
            fixed = torch.rand(800, 4, generator=generator) < 0.5
            out = F.block_gibbs_sweep_(
                spins.clone(), BLOCKS, SWEEP_LINEAR, SWEEP_MATRIX, fixed=fixed, generator=generator
            )
            self.assertTrue(torch.equal(out[fixed], spins[fixed]))
            self.assertTrue(bool((out[~fixed] != spins[~fixed]).any()))

    def test_a_batch_of_models(self):
        # A second model with the linear biases negated and the couplings halved
        linear = torch.stack([SWEEP_LINEAR, -SWEEP_LINEAR]).unsqueeze(-2)  # (2, 1, 4)
        matrix = torch.stack([SWEEP_MATRIX, 0.5 * SWEEP_MATRIX])  # (2, 4, 4)
        got = sweep_probabilities(BLOCKS, linear, matrix, 0.7, leading=(2,))
        second = log_weights(0.7, linear=-SWEEP_LINEAR, quadratic=0.5 * SWEEP_QUADRATIC)
        self.assert_sweep(got[0], exact_sweep(BLOCKS, log_weights(0.7)), log_weights(0.7))
        self.assert_sweep(got[1], exact_sweep(BLOCKS, second), second)

    def test_without_couplings(self):
        # Every spin is drawn from its linear bias and its tilt alone, in blocks of any kind
        blocks = [torch.tensor([0, 1, 2]), torch.tensor([3])]
        tilt = torch.tensor([0.4, -0.7, 0.2, 1.1], dtype=torch.float64)
        got = sweep_probabilities(blocks, SWEEP_LINEAR, None, 0.6, tilt=tilt)
        up = torch.sigmoid(-2 * (0.6 * SWEEP_LINEAR + tilt))
        independent = torch.where(all_spins(4) > 0, up, 1 - up).prod(-1)
        torch.testing.assert_close(got, independent.expand(16, 16), rtol=0, atol=1e-12)
        with self.subTest("Every chain draws for itself"):
            chains = torch.ones(2000, 4, dtype=torch.float64)
            F.block_gibbs_sweep_(chains, blocks, torch.zeros(4, dtype=torch.float64),
                                 generator=torch.Generator().manual_seed(0))
            self.assertLess(float(chains.mean(0).abs().max()), 0.1)  # fair coins, 2000 of each

    def test_in_place_with_a_generator(self):
        spins = torch.ones(500, 4)
        linear, matrix = SWEEP_LINEAR.float(), SWEEP_MATRIX.float()
        out = F.block_gibbs_sweep_(spins, BLOCKS, linear, matrix, generator=torch.Generator().manual_seed(3))
        self.assertIs(out, spins)
        self.assertEqual(torch.float32, spins.dtype)
        self.assertTrue(bool((spins.abs() == 1).all()))
        self.assertFalse(bool((spins == 1).all()))
        again = F.block_gibbs_sweep_(
            torch.ones(500, 4), BLOCKS, linear, matrix, generator=torch.Generator().manual_seed(3)
        )
        self.assertTrue(torch.equal(spins, again))
        with self.subTest("A spin that no block holds keeps its value"):
            partial = F.block_gibbs_sweep_(torch.ones(500, 4), BLOCKS[:2], linear, matrix)
            self.assertTrue(bool((partial[:, 3] == 1).all()))
        with self.subTest("Biases that require gradients are sampled without building a graph"):
            biases = linear.clone().requires_grad_()
            out = F.block_gibbs_sweep_(torch.ones(5, 4), BLOCKS, biases, matrix)
            self.assertFalse(out.requires_grad)


if __name__ == "__main__":
    unittest.main()
