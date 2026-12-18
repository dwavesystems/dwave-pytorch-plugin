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
"""Tests of the kernel-score evaluation: the counting estimator against its per-entry reference
and closed-form block variances, the result record and its duplicate rates against counts by
hand, the scores and the captured share against enumeration and each standard error against its
spread over reruns, the evaluator against ``blocked_scores``, the calibration rule, the
differentiable loss against the estimator, the selection-bias measurement, and the dtype and
device contract. Assertions are structural, exact, or statistical with bounds wide enough not
to flake; the random fixtures are seeded."""

import dataclasses
import importlib.util
import inspect
import math
import unittest
import warnings
from unittest import mock

import numpy as np
import torch

import dwave.plugins.torch.evaluation as evaluation
from dwave.plugins.torch.evaluation import (
    UNIFORM,
    Calibration,
    Evaluator,
    Scores,
    blocked_scores,
    calibrate,
    captured_share,
    distance_counts,
    unchecked_blocked_scores,
)
from dwave.plugins.torch.kernels import kernel_profiles, uniform_kernel_mean
from dwave.plugins.torch.nn.functional import maximum_mean_discrepancy_loss
from tests.helper_functions import enumerate_walsh

N = 24
# block_size=32 gives B=32 blocks at the 1024-row reference fixtures (and the minimum 8 at the
# 256-row calibration splits): the noise-level bounds below are ratios of degenerate
# U-statistics to their standard errors, heavier-tailed than a t-statistic on 31 degrees of
# freedom, and 7 standard errors keep 25 of them per test from flaking
BS = 32
NOISE = 7.0  # bound on |score / standard error| for an entry whose population value is zero
GENERATOR = torch.Generator().manual_seed(2026)
CENTER = torch.randint(0, 2, (N,), dtype=torch.float64, generator=GENERATOR) * 2 - 1
# The tensors of a result record, compared field by field where two results must agree
TENSOR_FIELDS = (
    "scores",
    "standard_errors",
    "blocks",
    "uniform_blocks",
    "sample_duplicates",
    "cross_duplicates",
)


def mixture(m: int, eps: float = 0.1) -> torch.Tensor:
    """Two-cluster spin mixture (zero means, strong pairwise structure) as float64 spins.

    Float64 is the dtype every fixture is built in: the package computes in the dtype it is
    given, and float64 is where the exact-arithmetic assertions below hold.
    """
    s = torch.randint(0, 2, (m, 1), dtype=torch.float64, generator=GENERATOR) * 2 - 1
    flips = torch.where(torch.rand(m, N, generator=GENERATOR) < eps, -1.0, 1.0)
    return s * CENTER * flips


def indep(m: int) -> torch.Tensor:
    """Independent fair bits (matches the mixture's zero means, no interactions)."""
    return torch.randint(0, 2, (m, N), dtype=torch.float64, generator=GENERATOR) * 2 - 1


def mixture_with_means(m: int, p_plus: float, eps: float = 0.1) -> torch.Tensor:
    """The mixture with unequal cluster weights: even orders exact, odd-order structure imposed."""
    s = torch.where(torch.rand(m, 1, dtype=torch.float64, generator=GENERATOR) < p_plus, 1.0, -1.0)
    flips = torch.where(torch.rand(m, N, generator=GENERATOR) < eps, -1.0, 1.0).to(torch.float64)
    return s.to(torch.float64) * CENTER * flips


def assert_same_result(test: unittest.TestCase, first: Scores, second: Scores) -> None:
    """Two result records hold bitwise the same numbers (NaN, the mark of no rows, equals NaN)."""
    for field in TENSOR_FIELDS:
        torch.testing.assert_close(
            getattr(first, field), getattr(second, field), rtol=0, atol=0, equal_nan=True,
            msg=lambda text, field=field: f"{field}: {text}",
        )
    test.assertEqual(first.reference_duplicates, second.reference_duplicates)
    test.assertEqual((first.num_blocks, first.block_size), (second.num_blocks, second.block_size))


class SeededTestCase(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)


class TestUniformArm(unittest.TestCase):
    """The analytic uniform distribution and the alpha row against direct enumeration at
    n = 8."""

    n = 8

    @classmethod
    def setUpClass(cls):
        cls.states, cls.orders, cls.chi = enumerate_walsh(cls.n)
        cls.table = kernel_profiles(cls.n).numpy()
        neg = ((1 - cls.states) // 2).sum(axis=1)
        lam_by_subset = np.stack([(cls.chi @ row[neg]) / (1 << cls.n) for row in cls.table])
        cls.lam = np.array(
            [[ls[cls.orders == j][0] for j in range(cls.n + 1)] for ls in lam_by_subset]
        )

    def test_uniform_arm_is_unbiased_by_enumeration(self):
        # the analytic uniform distribution: its per-block score is the within-block reference
        # U-statistic minus the closed-form uniform kernel mean, unbiased for the exact
        # MMD^2(P, U) = sum_{S != 0} lambda_|S| W_P[S]^2; at entry k that is the mean squared
        # order-k coefficient of P, the Fourier weight the module reports as uniform_score.
        # Monte Carlo, 400 blocks of 64.
        rng = np.random.default_rng(0)
        p = rng.dirichlet(np.full(1 << self.n, 0.3))
        wp = self.chi @ p
        num_blocks, r = 400, 64
        draws = torch.as_tensor(
            self.states[rng.choice(1 << self.n, size=num_blocks * r, p=p)], dtype=torch.float64
        )
        result = blocked_scores(draws, {"u": UNIFORM}, num_blocks, kernel_profiles(self.n))
        for j in range(self.n + 1):
            est = result.blocks[0, j].numpy()
            mean = float(est.mean())
            standard_error = float(est.std(ddof=1) / math.sqrt(num_blocks))
            # the record's score and standard error are this mean and this standard error
            self.assertAlmostEqual(float(result.scores[0, j]), mean, places=14)
            self.assertAlmostEqual(float(result.standard_errors[0, j]), standard_error, places=14)
            exact = float((self.lam[j][self.orders] * wp**2)[1:].sum())  # S != empty set
            self.assertLess(
                abs(mean - exact), 5 * standard_error,
                f"entry {j}: {mean} vs {exact} +- {standard_error}",
            )
            if j >= 1:
                self.assertAlmostEqual(exact, float(np.mean(wp[self.orders == j] ** 2)), places=12)

    def test_alpha_row_of_an_evaluator_by_enumeration(self):
        # holding kernel weights swaps the alpha row in at profile 0 of the evaluator's table:
        # its value at distance 0 is the weights' sum and its spectrum alpha_k / C(n, k)
        n = self.n
        neg = ((1 - self.states) // 2).sum(axis=1)
        binom = np.array([math.comb(n, k) for k in range(1, n + 1)], dtype=float)
        alpha = torch.tensor([0.4, 0.0, 0.16, 0.02, 0.07, 0.002, 0.03, 0.01], dtype=torch.float64)
        spins = torch.as_tensor(
            self.states[torch.randint(0, 1 << n, (512,), generator=GENERATOR).numpy()],
            dtype=torch.float64,
        )
        ev_ = Evaluator(spins, block_size=64, alpha=alpha)
        self.assertEqual(ev_.profile_names[0], "alpha")
        row = ev_.profiles[0].numpy()
        self.assertAlmostEqual(float(row[0]), float(alpha.sum()), places=12)
        by_subset = (self.chi @ row[neg]) / (1 << n)
        lam = np.array([by_subset[self.orders == j][0] for j in range(n + 1)])
        self.assertAlmostEqual(float(lam[0]), 0.0, places=12)
        np.testing.assert_allclose(lam[1:], alpha.numpy() / binom, rtol=1e-10, atol=1e-14)
        self.assertAlmostEqual(float(uniform_kernel_mean(ev_.profiles[0])), 0.0, places=12)


class TestEstimator(SeededTestCase):
    def test_counted_scores_match_the_per_entry_reference(self):
        # blocked_scores reduces each block pair to its distance counts and reads every kernel
        # off them with one dot product; the per-entry table lookup is the ground truth here,
        # sample by sample (two matrices of spins and the analytic uniform distribution)
        x = mixture(256)
        ys = {"gen": mixture(256, 0.16), "u": UNIFORM, "indep": indep(256)}
        num_blocks, r = 8, 32
        table = kernel_profiles(N)
        fast = blocked_scores(x, ys, num_blocks, table)
        self.assertEqual(tuple(fast.blocks.shape), (3, N + 1, num_blocks))
        xn, tn = x.numpy(), table.numpy()

        def ham(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return (N - a.astype(np.int32) @ b.astype(np.int32).T) >> 1

        def offdiag(fk: np.ndarray) -> float:
            return float((fk.sum() - np.trace(fk)) / (r * (r - 1)))

        for b in range(num_blocks):
            xb = xn[b * r : (b + 1) * r]
            dxx = ham(xb, xb)
            for i, (name, y) in enumerate(ys.items()):
                for j, prof in enumerate(tn):
                    if isinstance(y, torch.Tensor):
                        yb = y.numpy()[b * r : (b + 1) * r]
                        ref = offdiag(prof[dxx]) + offdiag(prof[ham(yb, yb)])
                        ref -= 2.0 * float(prof[ham(xb, yb)].mean())
                    else:
                        ref = offdiag(prof[dxx]) - float(uniform_kernel_mean(table[j]))
                    self.assertAlmostEqual(
                        float(fast.blocks[i, j, b]), ref, places=12, msg=f"{name} {j} {b}"
                    )
                    if name == "u":  # the same number under every result of these blocks
                        self.assertAlmostEqual(float(fast.uniform_blocks[j, b]), ref, places=12)

    def test_scores_record(self):
        # one record for every scoring call: M samples, K kernels and B blocks, with the mean
        # and the standard error over blocks beside the block estimates
        x, y = mixture(256), mixture(256, 0.16)
        table = kernel_profiles(N)[:5]
        result = blocked_scores(x, {"model": y, "uniform": UNIFORM}, 8, table)
        self.assertIsInstance(result, Scores)
        self.assertEqual(result.names, ("model", "uniform"))
        self.assertEqual(result.kernel_names, tuple(f"kernel {j}" for j in range(5)))
        self.assertEqual((result.num_blocks, result.block_size), (8, 32))
        shapes = {"scores": (2, 5), "standard_errors": (2, 5), "blocks": (2, 5, 8),
                  "uniform_blocks": (5, 8), "sample_duplicates": (2,), "cross_duplicates": (2,)}
        self.assertEqual(set(shapes), set(TENSOR_FIELDS))
        for name, shape in shapes.items():
            field = getattr(result, name)
            self.assertEqual((tuple(field.shape), field.dtype), (shape, torch.float64), name)
            self.assertFalse(field.requires_grad, name)
        self.assertIsInstance(result.reference_duplicates, float)
        self.assertEqual(
            [field.name for field in dataclasses.fields(Scores)],
            ["names", "kernel_names", "scores", "standard_errors", "blocks", "uniform_blocks",
             "num_blocks", "block_size", "reference_duplicates", "sample_duplicates",
             "cross_duplicates"],
        )
        blocks = result.blocks.numpy()
        np.testing.assert_allclose(result.scores.numpy(), blocks.mean(axis=2), rtol=1e-14)
        np.testing.assert_allclose(
            result.standard_errors.numpy(), blocks.std(axis=2, ddof=1) / math.sqrt(8), rtol=1e-12
        )
        # the reference against the uniform distribution on the same blocks is the row of UNIFORM
        self.assertTrue(torch.equal(result.blocks[1], result.uniform_blocks))
        # one block has no spread: its standard error is NaN, and no warning is raised
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            single = blocked_scores(x, {"model": y}, 1, table)
        self.assertTrue(bool(single.standard_errors.isnan().all()))
        self.assertTrue(torch.equal(single.scores, single.blocks[..., 0]))
        # frozen, and not a tuple: it does not unpack into scores and standard errors, as the
        # pair that earlier versions returned did
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.scores = result.standard_errors
        with self.assertRaisesRegex(TypeError, "unpack"):
            scores, standard_errors = result

    def test_duplicate_rates_against_counts_by_hand(self):
        # the three fractions of equal rows: within the reference's blocks, within the sample's
        # blocks and across the paired blocks. Two blocks of four rows of six spins, built from
        # nine distinct rows a to i, so that every count is known:
        #   reference  [a a b c | d e f g]   2 ordered pairs of equal rows, of 2 * 4 * 3
        #   sample     [a b b b | d d h i]   6 + 2 ordered pairs, of 2 * 4 * 3
        #   across     block 0: a meets a twice, b meets b three times; block 1: d meets d twice
        #              2 + 3 + 2 pairs, of 2 * 4 * 4
        states, _, _ = enumerate_walsh(6)
        a, b, c, d, e, f, g, h, i = torch.as_tensor(states[:9], dtype=torch.float64)
        x = torch.stack([a, a, b, c, d, e, f, g])
        y = torch.stack([a, b, b, b, d, d, h, i])
        result = blocked_scores(x, {"y": y, "u": UNIFORM}, 2, kernel_profiles(6))
        self.assertEqual(result.reference_duplicates, 2 / 24)
        self.assertEqual(float(result.sample_duplicates[0]), 8 / 24)
        self.assertEqual(float(result.cross_duplicates[0]), 7 / 32)
        # the uniform distribution has no rows, hence no rate
        self.assertTrue(bool(result.sample_duplicates[1].isnan()))
        self.assertTrue(bool(result.cross_duplicates[1].isnan()))
        # what the rates are for: two samples of the reference's own law that break a condition
        # of the estimate. A chain that repeats its row with probability one half holds many
        # more pairs of equal rows than the reference; a copy of the reference, row for row,
        # meets itself across the blocks. A sound sample shows neither.
        x = mixture(1024)
        fresh = mixture(2048)
        keep = torch.rand(1024, generator=GENERATOR) < 0.5
        index = torch.cummax(torch.where(keep, 0, torch.arange(1024)), dim=0).values
        chain = fresh[:1024][index]
        ev_ = Evaluator(x, BS)
        tells = ev_.blocked({"sound": fresh[1024:], "chain": chain, "copy": x.clone()})
        within, across = tells.sample_duplicates, tells.cross_duplicates
        own = tells.reference_duplicates
        self.assertGreater(own, 0.0)
        self.assertLess(float(within[0]), 2 * own)
        self.assertLess(float(across[0]), 2 * own)
        self.assertGreater(float(within[1]), 5 * own)  # the chain: rows that repeat
        self.assertLess(float(across[1]), 2 * own)
        self.assertEqual(float(within[2]), own)  # the copy: the reference's own pairs within,
        self.assertGreater(float(across[2]), 5 * own)  # and every row meets itself across

    def test_distance_counts(self):
        # the reference's part of every score, against a count by hand of every pair of rows
        x, y = mixture(96), indep(96)
        counts = distance_counts(x, 3)
        self.assertEqual((tuple(counts.shape), counts.dtype), ((3, N + 1), torch.float64))
        rows = x.numpy()
        for b in range(3):
            block = rows[b * 32 : (b + 1) * 32]
            expected = np.zeros(N + 1)
            for i in range(32):
                for j in range(32):
                    if i != j:
                        expected[int((block[i] != block[j]).sum())] += 1
            np.testing.assert_array_equal(counts[b].numpy(), expected)
        self.assertTrue(bool((counts.sum(dim=1) == 32 * 31).all()))
        # handed back as counts=, they give bitwise the scores of a call that counts again
        table = kernel_profiles(N)
        models = {"y": y, "u": UNIFORM}
        fresh = blocked_scores(x, models, 3, table)
        assert_same_result(self, blocked_scores(x, models, 3, table, counts=counts), fresh)
        # counts that cannot be those of x are refused: another shape, dtype or number of pairs
        wrong = {"blocks": counts[:2], "width": counts[:, :-1], "dtype": counts.float(),
                 "pairs": counts + 1}
        for label, bad in wrong.items():
            with self.assertRaisesRegex(ValueError, "counts must", msg=label):
                blocked_scores(x, models, 3, table, counts=bad)
        with self.assertRaisesRegex(TypeError, "counts must be a torch.Tensor, got list"):
            blocked_scores(x, models, 3, table, counts=counts.tolist())
        # the function checks its own input like blocked_scores
        with self.assertRaisesRegex(ValueError, "num_blocks must be an integer"):
            distance_counts(x, 2.5)
        with self.assertRaisesRegex(ValueError, "divisible"):
            distance_counts(x, 5)
        with self.assertRaisesRegex(ValueError, "at least 2 rows"):
            distance_counts(x, 96)
        with self.assertRaisesRegex(ValueError, "reference must hold only -1 and \\+1"):
            distance_counts(0.5 * x, 3)
        with self.assertRaisesRegex(ValueError, "reference must be float32 or float64"):
            distance_counts(x.half(), 3)
        with self.assertRaisesRegex(TypeError, "reference must be a torch.Tensor, got ndarray"):
            distance_counts(x.numpy(), 3)

    def test_validation_of_counts(self):
        # a number of blocks, a block size: a whole number of at least the minimum. A float or
        # a tensor that holds a whole number is accepted; a fraction is refused, never
        # truncated. Each module keeps this check to itself, so it is tested through the
        # public calls that take a count. The spins are drawn from the global generator, which
        # every test seeds: the shared one stays as the other tests expect it
        x, table = torch.where(torch.rand(96, N) < 0.5, -1.0, 1.0).double(), kernel_profiles(N)
        for whole in (3, np.int64(3), 3.0, torch.tensor(3)):
            self.assertEqual(tuple(distance_counts(x, whole).shape), (3, N + 1), repr(whole))
            got = blocked_scores(x, {"u": UNIFORM}, whole, table).num_blocks
            self.assertEqual((got, type(got)), (3, int), repr(whole))
        for bad in (0, -1, 2.5, "3", None, math.nan, math.inf, torch.ones(2)):
            for call in (
                lambda: distance_counts(x, bad),
                lambda: blocked_scores(x, {"u": UNIFORM}, bad, table),
            ):
                with self.assertRaisesRegex(
                    ValueError, "num_blocks must be an integer >= 1", msg=repr(bad)
                ):
                    call()
        big = torch.where(torch.rand(256, N) < 0.5, -1.0, 1.0).double()
        for whole in (32, np.int64(32), 32.0, torch.tensor(32)):
            got = Evaluator(big, whole).block_size
            self.assertEqual((got, type(got)), (32, int), repr(whole))
        for bad in (1, 0, 32.5, "32", None, math.nan, math.inf, torch.ones(2)):
            for call in (
                lambda: Evaluator(big, bad),
                lambda: calibrate(train=big, val=big, block_size=bad, test_blocks=8),
            ):
                with self.assertRaisesRegex(
                    ValueError, "block_size must be an integer >= 2", msg=repr(bad)
                ):
                    call()
        with self.assertRaisesRegex(ValueError, "test_blocks must be an integer >= 1, got 0"):
            calibrate(train=big, val=big, block_size=32, test_blocks=0)

    def test_block_variance_under_uniform_matches_closed_form(self):
        # the per-block variance of the blocked estimator under P = Q = uniform is known
        # exactly: two within-sample terms of variance 2/(r (r - 1)) each and a cross term of
        # variance 4/r^2, all in units of the kernel's uniform-reference variance 1/C(n, k);
        # the UNIFORM arm keeps only its one within-sample term, 2/(r (r - 1)). Monte Carlo
        # over 512 blocks; the sample variance's own noise is ~6%, tolerance 25%.
        n, r, num_blocks = 10, 16, 512
        x = torch.randint(0, 2, (r * num_blocks, n), dtype=torch.float64) * 2 - 1
        y = torch.randint(0, 2, (r * num_blocks, n), dtype=torch.float64) * 2 - 1
        result = blocked_scores(x, {"y": y, "u": UNIFORM}, num_blocks, kernel_profiles(n)[1:5])
        two_sample = 4 / (r * (r - 1)) + 4 / r**2
        one_within = 2 / (r * (r - 1))
        for i, k in enumerate(range(1, 5)):
            arr = result.blocks[:, i].numpy()  # (2, B): the sample, then the uniform arm
            var_pair = float(arr[0].var(ddof=1)) * math.comb(n, k)
            var_uniform = float(arr[1].var(ddof=1)) * math.comb(n, k)
            self.assertLess(abs(var_pair / two_sample - 1.0), 0.25, f"k={k}")
            self.assertLess(abs(var_uniform / one_within - 1.0), 0.25, f"k={k}")
            for row in (0, 1):  # both arms estimate the population value 0 without bias
                self.assertLess(
                    abs(float(result.scores[row, i])), 5 * float(result.standard_errors[row, i]),
                    f"k={k} row={row}",
                )

    def test_point_mass_scores_exactly(self):
        # every block of a point mass has all distances 0, so the uniform arm reads exactly
        # f(0) - lambda_0 in every block: 1 for an order (unit diagonal, zero uniform mean),
        # 1 - lambda_0 for gaussian, with zero block spread
        n = 16
        x = torch.ones((64, n), dtype=torch.float64)
        table = kernel_profiles(n)
        result = blocked_scores(x, {"u": UNIFORM}, 8, table)
        got = result.blocks[0]
        np.testing.assert_allclose(got[1:].numpy(), 1.0, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            got[0].numpy(), 1.0 - float(uniform_kernel_mean(table[0])), rtol=1e-12
        )
        self.assertEqual(result.reference_duplicates, 1.0)  # every pair of rows is a pair of equals

    def test_uniform_marker_mixes_with_samples_and_custom_tables(self):
        x, y = indep(256), indep(256)
        custom = torch.exp(-torch.arange(N + 1, dtype=torch.float64) / 3.0)[None, :]
        got = blocked_scores(x, {"u": UNIFORM, "y": y}, 16, custom)
        self.assertEqual(got.names, ("u", "y"))
        self.assertEqual(got.kernel_names, ("kernel 0",))
        self.assertEqual(tuple(got.blocks.shape), (2, 1, 16))
        self.assertEqual(repr(UNIFORM), "UNIFORM")
        for row in (0, 1):  # for uniform data both arms estimate 0 within noise
            est = got.blocks[row, 0].numpy()
            self.assertLess(abs(est.mean()), 5 * est.std(ddof=1) / math.sqrt(16) + 1e-12)

    def test_profile_table_validated(self):
        x = torch.ones((8, 4), dtype=torch.float64)
        y = torch.randint(0, 2, (8, 4), dtype=torch.float64) * 2 - 1
        for label, bad in {
            "1-D": torch.ones(5),
            "short": torch.ones((2, 4)),
            "long": torch.ones((1, 6)),
            "empty": torch.ones((0, 5)),
            "scalar": torch.tensor(1.0),
        }.items():
            with self.assertRaisesRegex(ValueError, "profiles", msg=label):
                blocked_scores(x, {"m": y}, 2, bad)

    def test_block_count_validated(self):
        x, y = indep(64), indep(64)
        table = kernel_profiles(N)[:1]
        for bad in (0, -4):
            with self.assertRaisesRegex(ValueError, "num_blocks", msg=repr(bad)):
                blocked_scores(x, {"m": y}, bad, table)
        with self.assertRaisesRegex(ValueError, "divisible"):
            blocked_scores(x, {"m": y}, 7, table)
        with self.assertRaisesRegex(ValueError, "at least 2 rows"):
            blocked_scores(x, {"m": y}, 64, table)
        got = blocked_scores(x, {"m": y}, np.int64(8), table)
        self.assertEqual(got.num_blocks, 8)
        self.assertEqual(got.block_size, 8)
        # a fraction is refused, not truncated: 2.5 divides 10 rows in floating point, and
        # truncated to 2 it would score two blocks of five rows without a word
        for bad in (2.5, "2", None):
            with self.assertRaisesRegex(ValueError, "num_blocks must be an integer", msg=repr(bad)):
                blocked_scores(x[:10], {"m": y[:10]}, bad, table)
        self.assertEqual(blocked_scores(x[:10], {"m": y[:10]}, 2.0, table).num_blocks, 2)

    def test_spin_validation_everywhere(self):
        table = kernel_profiles(N)[:1]
        good = indep(64)
        # shape: an empty dimension or no rows, a sample of another shape than the reference,
        # no sample at all
        for bad in (torch.ones((0, N)), torch.ones((64, 0))):
            with self.assertRaisesRegex(ValueError, "non-empty"):
                blocked_scores(bad, {"m": bad}, 1, table)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            Evaluator(torch.ones((32, 0)), block_size=4)
        with self.assertRaisesRegex(ValueError, "shape"):
            blocked_scores(good, {"m": good[:32]}, 8, table)
        with self.assertRaisesRegex(ValueError, "at least one sample"):
            blocked_scores(good, {}, 8, table)
        # values: zeros, bits, a bad entry hiding past the first rows, NaN; the shared checker
        # of the package names the argument and says what it found
        only = "reference must hold only -1 and \\+1"
        with self.assertRaisesRegex(ValueError, only + "; 1536 of 1536"):
            blocked_scores(torch.zeros((64, N), dtype=torch.float64), {"m": good}, 8, table)
        with self.assertRaisesRegex(ValueError, only + ".*these are bits"):
            blocked_scores((good + 1) / 2, {"m": good}, 8, table)
        bad_tail = good.clone()
        bad_tail[40, 3] = 0
        with self.assertRaisesRegex(ValueError, "m must hold only -1 and \\+1; 1 of 1536"):
            blocked_scores(good, {"m": bad_tail}, 8, table)
        nan = good.clone()
        nan[5, 5] = float("nan")
        with self.assertRaisesRegex(ValueError, only + "; 1 of 1536"):
            blocked_scores(nan, {"m": good}, 8, table)
        # dtype: integers and booleans are refused rather than cast (an int8 Gram wraps silently
        # on the CPU, 200 agreements read -56, and integer matmul is not implemented on CUDA)
        for bad in (
            good.to(torch.int8),
            torch.ones((64, N), dtype=torch.bool),
            torch.where(good > 0, 1, 255).to(torch.uint8),
        ):
            floating = "must have a floating dtype"
            with self.assertRaisesRegex(ValueError, "reference " + floating, msg=bad.dtype):
                blocked_scores(bad, {"m": good}, 8, table)
            with self.assertRaisesRegex(ValueError, "m " + floating, msg=bad.dtype):
                blocked_scores(good, {"m": bad}, 8, table)
        # type: an array, a list or None in the place of a tensor, and a tensor in the place of
        # the mapping, raise TypeError and name the argument
        with self.assertRaisesRegex(TypeError, "reference must be a torch.Tensor, got ndarray"):
            blocked_scores(good.numpy(), {"m": good}, 8, table)
        for bad in (good.tolist(), None):
            with self.assertRaisesRegex(TypeError, "m must be a torch.Tensor", msg=type(bad)):
                blocked_scores(good, {"m": bad}, 8, table)
        with self.assertRaisesRegex(TypeError, "profiles must be a torch.Tensor, got list"):
            blocked_scores(good, {"m": good}, 8, table.tolist())
        for bad in (good, [("m", good)]):
            with self.assertRaisesRegex(TypeError, "samples must be a mapping", msg=type(bad)):
                blocked_scores(good, bad, 8, table)
        # width: a sample with another number of columns is named by the shared checker
        with self.assertRaisesRegex(ValueError, "m must have one column for each of the 24"):
            blocked_scores(good, {"m": good[:, :-1]}, 8, table)
        # a float32 copy with autograd history scores identically to its plain copy against a
        # float32 table, and no score carries a gradient
        good32 = good.to(torch.float32)
        table32 = kernel_profiles(N, dtype=torch.float32)[:1]
        scores = blocked_scores(good32.clone().requires_grad_(), {"m": good32}, 8, table32).blocks
        plain = blocked_scores(good32, {"m": good32}, 8, table32).blocks
        self.assertTrue(torch.equal(scores, plain))
        self.assertFalse(scores.requires_grad)
        self.assertEqual(scores.dtype, torch.float32)
        # nothing is cast: a table or a sample in another dtype than the reference raises an
        # error that names it and says how to convert it, where the matrix product used to fail
        # inside torch
        with self.assertRaisesRegex(
            ValueError, "profiles must have the dtype and the device of reference"
        ):
            blocked_scores(good32, {"m": good32}, 8, table)
        with self.assertRaisesRegex(ValueError, "sample 'm' must have the dtype and the device"):
            blocked_scores(good, {"m": good32}, 8, table)

    def test_validation_of_spin_matrices(self):
        # every public call checks its spins with the package's shared checker (type, floating
        # dtype, dimensions, values) and adds the two conditions of this subpackage: float32 or
        # float64, and not empty. The check is private to each module, so it is exercised here
        # through distance_counts, the public call that takes one matrix of spins and names it
        # `reference`
        good = indep(8)
        for dtype in (torch.float32, torch.float64):
            counts = distance_counts(good.to(dtype), 1)
            self.assertEqual((tuple(counts.shape), counts.dtype), ((1, N + 1), dtype))
        self.assertFalse(distance_counts(good.clone().requires_grad_(), 1).requires_grad)
        for dtype in (torch.float16, torch.bfloat16):
            refused = f"reference must be float32 or float64, got {dtype}.*torch.histc"
            with self.assertRaisesRegex(ValueError, refused):
                distance_counts(good.to(dtype), 1)
        refused = {
            "reference must have a floating dtype": [
                good.to(dtype) for dtype in (torch.int8, torch.int64, torch.bool, torch.complex64)
            ],
            "these are bits": [(good + 1) / 2],
            "reference must hold only -1 and \\+1; 192 of 192": [0.999 * good],
            "reference must have 2 dimensions": [good[0], good[None]],
            "reference must be a non-empty": [good[:0], good[:, :0]],
        }
        for message, tensors in refused.items():
            for bad in tensors:
                with self.assertRaisesRegex(ValueError, message, msg=(bad.dtype, bad.shape)):
                    distance_counts(bad, 1)
        for bad in (good.numpy(), good.tolist()):
            with self.assertRaisesRegex(TypeError, "reference must be a torch.Tensor"):
                distance_counts(bad, 1)
        # the evaluator and the calibration apply the same conditions under their own argument
        # names, before a sample is cast: a half-precision matrix and an empty one. These
        # spins come from the global generator, so that the shared one stays as it was
        spins = torch.where(torch.rand(256, N) < 0.5, -1.0, 1.0).double()
        evaluator = Evaluator(spins, BS)
        sizes = {"block_size": BS, "test_blocks": 8}
        calls = {
            "reference": lambda bad: Evaluator(bad, BS),
            "spins": lambda bad: evaluator.score(bad),
            "m": lambda bad: evaluator.blocked({"m": bad}),
            "train": lambda bad: calibrate(train=bad, val=spins, **sizes),
            "val": lambda bad: calibrate(train=spins, val=bad, **sizes),
        }
        for name, call in calls.items():
            with self.assertRaisesRegex(ValueError, f"{name} must be float32 or float64"):
                call(spins.half())
            # a reference without rows holds no block: the evaluator says that first
            empty = "too few blocks: reference has 0 rows" if name == "reference" else "non-empty"
            with self.assertRaisesRegex(ValueError, empty, msg=name):
                call(spins[:0])
        with self.assertRaisesRegex(ValueError, "reference must be a non-empty"):
            Evaluator(spins[:, :0], BS)

    def test_half_precision_is_refused(self):
        # torch.histc misplaces half-precision distances: a float16 reference passed the old
        # checks and scored a uniform sample at about -0.6 at the headline at 400 spins, where
        # float64 gives 0.001. Every entry now refuses float16 and says why. In float32, which
        # the message tells the caller to cast to, the same scores match their closed forms:
        # against the uniform distribution the law below has the order-2 weight 0.36^2, which is
        # also what a uniform sample scores against it at order 2
        dim, rows, block_size = 400, 1024, 32
        pattern = torch.where(torch.rand(dim) < 0.5, -1.0, 1.0)
        sign = torch.where(torch.rand(rows, 1) < 0.7, 1.0, -1.0)
        flips = torch.where(torch.rand(rows, dim) < 0.2, -1.0, 1.0)
        x = sign * flips * pattern  # float32
        uniform = torch.where(torch.rand(rows, dim) < 0.5, 1.0, -1.0)
        with self.assertRaisesRegex(ValueError, "reference must be float32 or float64.*float16"):
            Evaluator(x.half(), block_size=block_size)
        ev_ = Evaluator(x, block_size=block_size)
        table = kernel_profiles(dim, dtype=torch.float32)
        sizes = {"block_size": block_size, "test_blocks": 32}
        for call in (
            lambda: ev_.score(uniform.half()),
            lambda: ev_.blocked({"u": uniform.half()}),
            lambda: calibrate(train=x.half(), val=x, **sizes),
            lambda: calibrate(train=x, val=x.half(), **sizes),
            lambda: blocked_scores(x.half(), {"u": uniform.half()}, 32, table.half()),
            lambda: blocked_scores(x, {"u": uniform.half()}, 32, table),
            lambda: distance_counts(x.half(), 32),
        ):
            with self.assertRaisesRegex(ValueError, "float32 or float64, got torch.float16"):
                call()
        result = ev_.score(uniform)
        self.assertEqual(result.scores.dtype, torch.float32)
        score, error = float(result.scores[0, 2]), float(result.standard_errors[0, 2])
        own = result.uniform_blocks[2]  # the data's own score at order 2, block by block
        data, data_error = float(own.mean()), float(own.std() / math.sqrt(result.num_blocks))
        self.assertLess(abs(score - 0.36**2), 5 * error)
        self.assertLess(abs(data - 0.36**2), 5 * data_error)
        self.assertGreater(score / error, 20.0)  # resolved, so the check has teeth

    def test_exact_counting_guard(self):
        # the Gram and the counts are exact integers only while they fit the dtype's mantissa:
        # float32 counts to 2^24, so a block of more than 4096 rows is refused in float32 (before
        # any Gram is formed) and counted in float64, which counts to 2^53. A block of equal
        # rows puts every pair at distance 0, so the exact count is known
        equal = torch.ones((4097, 4))
        with self.assertRaisesRegex(ValueError, "counts exactly"):
            distance_counts(equal, 1)
        counts = distance_counts(equal.double(), 1)
        self.assertEqual(float(counts[0, 0]), 4097.0 * 4096.0)  # odd before the diagonal left
        self.assertEqual(float(counts[0, 1:].abs().max()), 0.0)
        counts = distance_counts(equal[:4096], 1)  # float32 at its ceiling still counts exactly
        self.assertEqual(float(counts[0, 0]), 4096.0 * 4095.0)
        x32 = torch.ones((2 * 4097, 4), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "counts exactly"):
            blocked_scores(x32, {"m": x32}, 2, kernel_profiles(4, dtype=torch.float32))
        with self.assertRaisesRegex(ValueError, "counts exactly"):
            Evaluator(x32.repeat(4, 1), block_size=4097)
        # the dim + 1 bins are held to a quarter of the same limit: torch.histc scales d + 1/2
        # twice, and past that bound the rounding can cross into a neighboring bin (float32
        # distances were misplaced at 6,000,001 spins, which the guard used to pass)
        wide = torch.ones((2, 6_000_001))
        with self.assertRaisesRegex(ValueError, "counts exactly"):
            distance_counts(wide, 1)
        with self.assertRaisesRegex(ValueError, "counts exactly"):
            distance_counts(wide[:, : 2**22], 1)
        # inside the bound the float32 counts are the exact ones, here at the largest distances
        # of 4,000,000 spins, where the rounding is largest. Four rows: all +1; the first three
        # spins flipped; all -1; all -1 but the first five. Their six distances are known
        dim = 4_000_000
        rows = wide[:, :dim].repeat(2, 1)
        rows[1, :3] = -1.0
        rows[2] = -1.0
        rows[3] = -1.0
        rows[3, :5] = 1.0
        expected = torch.zeros(dim + 1)
        for distance in (3, dim, dim - 5, dim - 3, dim - 2, 5):
            expected[distance] = 2.0  # each pair of rows in its two orders
        self.assertTrue(torch.equal(distance_counts(rows, 1)[0], expected))

    def test_degenerate_zero_spread(self):
        # constant rows make every block identical, so every standard error is exactly 0, and
        # the estimates are exact too: the reference against its negation flips every odd-order
        # coefficient end to end (Delta W = +-2), so the mean squared coefficient error is
        # exactly 4 at odd k; a copy scores exactly 0
        x = torch.ones((1024, 16), dtype=torch.float64)
        ev_ = Evaluator(x, block_size=64)
        flipped = ev_.score(-x)
        self.assertEqual(float(flipped.scores[0, 1]), 4.0)
        self.assertEqual(float(flipped.standard_errors[0, 1]), 0.0)
        same = ev_.score(x.clone())
        self.assertEqual(float(same.scores[0, 1]), 0.0)
        self.assertEqual(float(same.standard_errors[0, 1]), 0.0)
        # ... and so are the fractions of equal rows: every pair within a sample, every pair
        # across the reference and its copy, no pair across the reference and its flip
        for result in (flipped, same):
            self.assertEqual(result.reference_duplicates, 1.0)
            self.assertEqual(float(result.sample_duplicates[0]), 1.0)
        self.assertEqual(float(flipped.cross_duplicates[0]), 0.0)
        self.assertEqual(float(same.cross_duplicates[0]), 1.0)
        # the score-side contract is depth-free: a deep explicit order reads exactly 4
        n = 4800
        deep = torch.ones((4, n), dtype=torch.float64)
        prof = kernel_profiles(n)[165][None, :]
        got = blocked_scores(deep, {"neg": -deep}, 2, prof)
        np.testing.assert_array_equal(got.blocks.numpy(), 4.0)

    def test_unchecked_twin(self):
        # unchecked_blocked_scores is blocked_scores without its checks: for arguments that
        # pass them the two records are equal bit for bit, with and without counts, and the
        # twin reads no entry to check it. The spins come from the global generator, which
        # every test seeds: the shared one stays as the other tests expect it
        reference, sample = (
            torch.where(torch.rand(256, N) < p, -1.0, 1.0).double() for p in (0.5, 0.3)
        )
        samples, table = {"m": sample, "u": UNIFORM}, kernel_profiles(N)
        checked = blocked_scores(reference, samples, 8, table)
        assert_same_result(self, unchecked_blocked_scores(reference, samples, 8, table), checked)
        self.assertEqual(checked.names, ("m", "u"))
        counts = distance_counts(reference, 8)
        twin = unchecked_blocked_scores(reference, samples, 8, table, counts=counts)
        assert_same_result(self, twin, checked)
        self.assertEqual((twin.names, twin.kernel_names), (checked.names, checked.kernel_names))
        # what the checked function refuses, the twin computes without a word: zeros are no
        # spins, and their score means nothing
        zeros = torch.zeros_like(sample)
        with self.assertRaisesRegex(ValueError, "m must hold only -1 and \\+1"):
            blocked_scores(reference, {"m": zeros}, 8, table)
        self.assertIsInstance(unchecked_blocked_scores(reference, {"m": zeros}, 8, table), Scores)
        # neither function looks at an entry of the reference or of a sample more than once
        estimator = evaluation.estimator
        with mock.patch.object(estimator, "validate_spins", wraps=estimator.validate_spins) as spy:
            unchecked_blocked_scores(reference, samples, 8, table)
            self.assertEqual(spy.call_count, 0)
            blocked_scores(reference, samples, 8, table)
            self.assertEqual(spy.call_count, 2)  # the reference, and the one sample of spins

    def test_deterministic_in_its_inputs(self):
        # no randomness anywhere in a score: rows are consumed in order, so two calls on the
        # same arrays agree bitwise, and the same reference rows give every candidate the same
        # reference values, whichever evaluator holds them
        x, g = mixture(512), mixture(512)
        ev_ = Evaluator(x, BS)
        other = Evaluator(x.clone(), BS)
        assert_same_result(self, ev_.score(g), ev_.score(g))
        assert_same_result(self, ev_.score(g), other.score(g))
        # the shared arm, whatever the candidate
        assert_same_result(self, ev_.uniform_score(), other.uniform_score())
        assert_same_result(self, ev_.uniform_score(), ev_.blocked({"u": UNIFORM}))
        self.assertTrue(torch.equal(ev_.uniform_score().blocks[0], ev_.score(g).uniform_blocks))


class TestCapturedShare(SeededTestCase):
    """``captured_share`` on ten spins, where every exact value comes from enumeration: the
    score and the share against their exact values, and the standard error of each against
    its spread over reruns."""

    n, block_size, num_blocks, reruns = 10, 64, 16, 200

    @classmethod
    def setUpClass(cls):
        generator = torch.Generator().manual_seed(7)
        states, orders, chi = enumerate_walsh(cls.n)
        cls.states = torch.as_tensor(states, dtype=torch.float64)  # (1024, 10)
        cls.orders = torch.as_tensor(orders)
        cls.chi = torch.as_tensor(chi)  # (subsets, states)
        # the data: a law with fields and pairwise couplings, by enumeration
        fields = 0.4 * torch.randn(cls.n, dtype=torch.float64, generator=generator)
        couplings = torch.randn(cls.n, cls.n, dtype=torch.float64, generator=generator).triu(1)
        energy = cls.states @ fields + torch.einsum(
            "si,ij,sj->s", cls.states, couplings / math.sqrt(cls.n), cls.states
        )
        cls.data_law = torch.softmax(energy, dim=0)
        means = cls.states.T @ cls.data_law
        cls.laws = {
            # independent spins at the data's means: a share strictly between 0 and 1
            "independent": torch.prod((1 + cls.states * means) / 2, dim=1),
            # the uniform distribution: a share of exactly 0
            "uniform": torch.full((1 << cls.n,), 1.0 / (1 << cls.n), dtype=torch.float64),
            # the data's own law: a score of exactly 0 and a share of exactly 1
            "data": cls.data_law,
        }

    def setUp(self):
        super().setUp()
        self.generator = torch.Generator().manual_seed(11)  # per test: any order, same draws

    def exact_scores(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        """The squared MMD of two laws under the Gaussian kernel and the ten order kernels."""
        difference = first - second
        squared = (self.chi @ difference) ** 2
        per_order = [squared[self.orders == k].mean() for k in range(1, self.n + 1)]
        distances = ((self.n - self.states @ self.states.T) / 2).long()
        gaussian = difference @ kernel_profiles(self.n)[0][distances] @ difference
        return torch.stack([gaussian, *per_order])

    def draw(self, law: torch.Tensor) -> torch.Tensor:
        rows = self.block_size * self.num_blocks
        index = torch.multinomial(law, rows, replacement=True, generator=self.generator)
        return self.states[index]

    def test_formula_and_edge_cases(self):
        x, y = self.draw(self.data_law), self.draw(self.laws["independent"])
        result = Evaluator(x, self.block_size).blocked({"model": y, "exact uniform": UNIFORM})
        share, standard_error = captured_share(result)
        self.assertEqual((tuple(share.shape), tuple(standard_error.shape)), ((2, 11), (2, 11)))
        # by hand, in numpy: 1 - s / d, and the standard error over blocks of the linearized
        # ratio (s_b - (s / d) d_b) / d
        s_blocks, d_blocks = result.blocks[0].numpy(), result.uniform_blocks.numpy()
        s, d = s_blocks.mean(axis=1), d_blocks.mean(axis=1)
        np.testing.assert_allclose(share[0].numpy(), 1 - s / d, rtol=1e-12)
        residual = (s_blocks - (s / d)[:, None] * d_blocks) / d[:, None]
        by_hand = residual.std(axis=1, ddof=1) / math.sqrt(self.num_blocks)
        np.testing.assert_allclose(standard_error[0].numpy(), by_hand, rtol=1e-10)
        # ... which is the first-order variance of a ratio of two means on the same blocks
        ratio = s / d
        covariance = np.array([np.cov(a, b)[0, 1] for a, b in zip(s_blocks, d_blocks)])
        variance = s_blocks.var(axis=1, ddof=1) + ratio**2 * d_blocks.var(axis=1, ddof=1)
        variance = (variance - 2 * ratio * covariance) / (self.num_blocks * d**2)
        np.testing.assert_allclose(standard_error[0, :5].numpy() ** 2, variance[:5], rtol=1e-8)
        # the analytic uniform distribution captures nothing, with a standard error of zero
        self.assertEqual(float(share[1].abs().max()), 0.0)
        self.assertEqual(float(standard_error[1].abs().max()), 0.0)
        # a result of one block has a share and no standard error; a pair of tensors is not a
        # result
        single = blocked_scores(x, {"model": y}, 1, kernel_profiles(self.n))
        share, standard_error = captured_share(single)
        self.assertTrue(bool(share.isfinite().all()) and bool(standard_error.isnan().all()))
        with self.assertRaisesRegex(TypeError, "result must be a Scores record, got tuple"):
            captured_share((result.scores, result.standard_errors))

    def assert_error_is_the_spread(self, values, errors, exact, label):
        """Over the reruns, the mean of ``values`` meets ``exact`` within five of its Monte
        Carlo standard errors, and their spread is what the median reported standard error
        says."""
        spread = values.std(dim=0)
        bias = (values.mean(dim=0) - exact).abs()
        self.assertTrue(bool((bias < 5 * spread / math.sqrt(self.reruns)).all()), (label, bias))
        ratio = spread / errors.median(dim=0).values
        self.assertTrue(bool(((ratio > 0.75) & (ratio < 1.35)).all()), (label, ratio))

    def test_scores_shares_and_errors_against_reruns(self):
        # the exact score is MMD^2(P, Q) and the exact share 1 - MMD^2(P, Q) / MMD^2(P, U), both
        # by enumeration. Over independent reruns of the data and of the sample, the mean score
        # and the mean share meet them, and the spread of each is what its reported standard
        # error says: the ratio of the two was 0.89 to 1.18 for the score and 0.90 to 1.21 for
        # the share, over three seeds. The standard error of the score alone on the scale of
        # the share, standard_errors / d, is not the standard error of the share: for a
        # uniform sample, whose score shares most of its noise with the data's own, it was 1.7
        # to 3.2 times the spread. Entries 0 to 3 (the headline and orders 1 to 3) are those
        # where the data's own score is far from zero.
        data_weight = self.exact_scores(self.data_law, self.laws["uniform"])
        entries = slice(0, 4)
        for name, law in self.laws.items():
            exact_score = self.exact_scores(self.data_law, law)
            exact_share = 1 - exact_score / data_weight
            scores, score_errors, shares, share_errors, of_score_alone = [], [], [], [], []
            for _ in range(self.reruns):
                evaluator = Evaluator(self.draw(self.data_law), self.block_size)
                result = evaluator.score(self.draw(law))
                share, standard_error = captured_share(result)
                scores.append(result.scores[0])
                score_errors.append(result.standard_errors[0])
                shares.append(share[0])
                share_errors.append(standard_error[0])
                of_score_alone.append(result.standard_errors[0] / result.uniform_blocks.mean(dim=1))
            scores, score_errors, shares, share_errors, of_score_alone = (
                torch.stack(values)[:, entries]
                for values in (scores, score_errors, shares, share_errors, of_score_alone)
            )
            self.assert_error_is_the_spread(
                scores, score_errors, exact_score[entries], f"score of {name}"
            )
            self.assert_error_is_the_spread(
                shares, share_errors, exact_share[entries], f"share of {name}"
            )
            if name == "uniform":
                alone = shares.std(dim=0) / of_score_alone.median(dim=0).values
                self.assertTrue(bool((alone < 0.75).all()), alone)


class TestEvaluator(SeededTestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = mixture(1024)
        cls.train = mixture(2048)
        cls.val = mixture(256)
        cls.gen_same = mixture(1024)
        cls.gen_indep = indep(1024)
        cls.evaluator = Evaluator(cls.x, block_size=BS)

    def test_structure_and_index_convention(self):
        ev_ = self.evaluator
        self.assertEqual((ev_.dim, ev_.block_size, ev_.num_blocks), (N, BS, 32))
        self.assertIsNone(ev_.alpha)
        self.assertEqual(len(ev_.profile_names), N + 1)
        self.assertEqual(ev_.profile_names[:3], ("gaussian", "order 1", "order 2"))
        self.assertIs(ev_.reference, self.x)  # held as passed, not copied
        # score: the record of one sample, named "sample", with one entry per profile ([0]
        # gaussian, [k] order k) under the evaluator's names. Its numbers are bitwise those of
        # the module-level blocked_scores on the same rows: one battery, one code path
        result = ev_.score(self.gen_same)
        self.assertIsInstance(result, Scores)
        self.assertEqual(result.names, ("sample",))
        self.assertEqual(result.kernel_names, ev_.profile_names)
        for values in (result.scores, result.standard_errors):
            self.assertEqual((tuple(values.shape), values.dtype), ((1, N + 1), torch.float64))
        self.assertEqual(tuple(result.blocks.shape), (1, N + 1, 32))
        direct = blocked_scores(self.x, {"xgen": self.gen_same}, 32, kernel_profiles(N))
        assert_same_result(self, result, direct)
        self.assertEqual(direct.kernel_names[:2], ("kernel 0", "kernel 1"))
        self.assertTrue(torch.equal(ev_.profiles, kernel_profiles(N)))
        self.assertIs(ev_.profiles, ev_.profiles)  # the evaluator's own table, not a copy
        # the reference against the analytic uniform distribution: one record named "uniform",
        # over every block, whose numbers every other result carries as its uniform_blocks
        data = ev_.uniform_score()
        self.assertEqual((data.names, data.num_blocks), (("uniform",), 32))
        direct_u = blocked_scores(self.x, {"u": UNIFORM}, 32, kernel_profiles(N))
        assert_same_result(self, data, direct_u)
        self.assertTrue(torch.equal(data.blocks[0], data.uniform_blocks))
        self.assertTrue(torch.equal(data.uniform_blocks, result.uniform_blocks))
        self.assertTrue(bool(data.sample_duplicates.isnan().all()))
        self.assertEqual(data.reference_duplicates, result.reference_duplicates)
        # another reference is another evaluator, at its own shape and block count
        sample = mixture(2048)
        on_train = Evaluator(self.train, BS).score(sample)
        direct_t = blocked_scores(self.train, {"xgen": sample}, 64, kernel_profiles(N))
        self.assertTrue(torch.equal(on_train.scores, direct_t.scores))
        self.assertEqual(tuple(Evaluator(self.val, BS).uniform_score().scores.shape), (1, N + 1))

    def test_clean_break(self):
        # the pair of scores and standard errors, BlockedScores, the method calibrate and the
        # plotting module are gone: one record, one calibration function, figures in
        # examples/evaluation.py
        self.assertFalse(hasattr(evaluation, "BlockedScores"))
        self.assertFalse(hasattr(Evaluator, "calibrate"))
        self.assertIsNone(importlib.util.find_spec("dwave.plugins.torch.evaluation.visualize"))
        with self.assertRaisesRegex(TypeError, "unpack"):
            scores, standard_errors = self.evaluator.uniform_score()
        # the public names of the subpackage: the two checks that earlier versions exported
        # (validate_spin_matrix, validate_count) are private to each module now
        public = {name for name in vars(evaluation) if not name.startswith("_")}
        self.assertEqual(
            public - {"estimator", "evaluator"},
            {"Calibration", "Evaluator", "Scores", "UNIFORM", "Uniform", "blocked_scores",
             "calibrate", "captured_share", "distance_counts", "unchecked_blocked_scores"},
        )
        # one vocabulary: spins, samples, reference, and standard errors written out
        names = {
            blocked_scores: ["reference", "samples", "num_blocks", "profiles", "counts"],
            distance_counts: ["reference", "num_blocks"],
            Evaluator.score: ["self", "spins"],
            Evaluator.blocked: ["self", "samples"],
        }
        for function, expected in names.items():
            self.assertEqual(list(inspect.signature(function).parameters), expected)
        fields = [field.name for field in dataclasses.fields(Calibration)]
        self.assertIn("standard_error", fields)
        self.assertNotIn("se", fields)
        ev_, sample = self.evaluator, self.gen_same
        by_keyword = ev_.blocked(samples={"sample": sample})
        assert_same_result(self, ev_.score(spins=sample), by_keyword)
        table = kernel_profiles(N)
        assert_same_result(
            self,
            blocked_scores(reference=self.x, samples={"m": sample}, num_blocks=32, profiles=table),
            by_keyword,
        )
        for call in (
            lambda: ev_.score(xquery=sample),
            lambda: ev_.blocked(xqueries={"m": sample}),
            lambda: blocked_scores(x=self.x, xqueries={"m": sample}, num_blocks=32, profiles=table),
        ):
            with self.assertRaises(TypeError):
                call()
        self.assertFalse(hasattr(by_keyword, "errors"))

    def test_spins_are_checked_once(self):
        # the entries of the reference are checked once, at construction, and those of a
        # sample once per scoring call: a second pass over 784 spins by 16,384 rows cost 26 ms
        # of a call that otherwise takes a fraction of a millisecond
        estimator, evaluator = evaluation.estimator, evaluation.evaluator
        with (
            mock.patch.object(estimator, "validate_spins", wraps=estimator.validate_spins) as low,
            mock.patch.object(evaluator, "validate_spins", wraps=evaluator.validate_spins) as high,
        ):
            ev_ = Evaluator(self.x, BS)
            self.assertEqual((low.call_count, high.call_count), (1, 0))  # the reference
            ev_.uniform_score()
            ev_.blocked({"exact uniform": UNIFORM})
            self.assertEqual((low.call_count, high.call_count), (1, 0))  # no row is read again
            ev_.score(self.gen_same)
            self.assertEqual((low.call_count, high.call_count), (1, 1))  # the sample, once
            ev_.blocked({"a": self.gen_same, "b": self.gen_indep.float(), "u": UNIFORM})
            self.assertEqual((low.call_count, high.call_count), (1, 3))  # two more samples
            ev_.alpha = torch.ones(N, dtype=torch.float64)
            ev_.uniform_score()
            self.assertEqual((low.call_count, high.call_count), (1, 3))
        # ... and the numbers are those of the checked function on the same rows
        direct = blocked_scores(self.x, {"xgen": self.gen_same}, 32, kernel_profiles(N))
        assert_same_result(self, self.evaluator.score(self.gen_same), direct)

    def test_uniform_score_is_kept_per_table(self):
        # the data's own score depends on the reference and on the table in force alone, so
        # the evaluator computes it once per table. What it hands out is a copy: an edit of
        # one result cannot reach the next, and new weights bring a new record
        ev_ = Evaluator(self.x, BS)
        direct = blocked_scores(self.x, {"uniform": UNIFORM}, 32, kernel_profiles(N))
        first = ev_.uniform_score()
        assert_same_result(self, first, direct)
        for name in TENSOR_FIELDS:
            getattr(first, name).fill_(7.0)
        assert_same_result(self, ev_.uniform_score(), direct)
        ev_.alpha = torch.rand(N, dtype=torch.float64) + 0.1
        held = ev_.uniform_score()
        self.assertEqual((held.names, held.kernel_names[0]), (("uniform",), "alpha"))
        assert_same_result(self, held, ev_.blocked({"u": UNIFORM}))
        self.assertFalse(torch.equal(held.scores[0, :1], direct.scores[0, :1]))
        self.assertTrue(torch.equal(held.scores[0, 1:], direct.scores[0, 1:]))
        ev_.alpha = None
        back = ev_.uniform_score()
        assert_same_result(self, back, direct)
        self.assertEqual(back.kernel_names[0], "gaussian")

    def test_samples_are_cast_and_may_be_shorter_than_the_reference(self):
        ev_ = self.evaluator
        full = ev_.score(self.gen_same)
        # a sample of fewer rows is scored against the leading blocks of the reference, bitwise
        # the module-level estimate on those rows, with a standard error over its own blocks
        short = ev_.score(self.gen_same[:512])
        direct = blocked_scores(
            self.x[:512], {"xgen": self.gen_same[:512]}, 16, kernel_profiles(N)
        )
        assert_same_result(self, short, direct)
        self.assertEqual(short.num_blocks, 16)
        # the data's own score in the record is taken on those same leading blocks, so a
        # captured share never divides a score on 16 blocks by one on 32
        torch.testing.assert_close(
            short.uniform_blocks, full.uniform_blocks[:, :16], rtol=1e-13, atol=1e-15
        )
        # the analytic uniform distribution meets the same leading blocks as the samples
        # beside it
        both = ev_.blocked({"u": UNIFORM, "short": self.gen_same[:512]})
        self.assertEqual((both.num_blocks, tuple(both.blocks.shape)), (16, (2, N + 1, 16)))
        direct_u = blocked_scores(
            self.x[:512], {"u": UNIFORM, "short": self.gen_same[:512]}, 16, kernel_profiles(N)
        )
        assert_same_result(self, both, direct_u)
        # spins are exact in float32 and in float64, so a sample in the other of the two is cast
        # to the reference's dtype: single-precision spins score bitwise as their
        # double-precision copies
        cast = ev_.score(self.gen_same.float())
        self.assertEqual(cast.scores.dtype, torch.float64)
        assert_same_result(self, cast, full)
        # ...and the scores stay in the reference's dtype, here single precision
        single = Evaluator(self.x.float(), BS).score(self.gen_same).scores
        self.assertEqual(single.dtype, torch.float32)
        torch.testing.assert_close(single.double(), full.scores, rtol=1e-4, atol=1e-5)

    def test_samples_are_validated_before_they_are_cast(self):
        # a sample is checked as passed and only then cast to the reference's dtype. The float64
        # values 1 - 1e-9 are not spins, yet they round to 1.0 in float32: checked after the
        # cast, they scored against a float32 reference as if they were spins
        single = Evaluator(self.x.float(), BS)
        almost = self.gen_same * (1 - 1e-9)  # float64
        self.assertTrue(bool((almost.float().abs() == 1).all()))  # spins once cast
        for evaluator in (single, self.evaluator):
            with self.assertRaisesRegex(ValueError, "spins must hold only -1 and \\+1; 24576 of"):
                evaluator.score(almost)
            with self.assertRaisesRegex(ValueError, "m must hold only -1 and \\+1"):
                evaluator.blocked({"m": almost})
        # the calibration computes in the dtype of train and casts val, after the same check
        sizes = {"block_size": BS, "test_blocks": 32}
        with self.assertRaisesRegex(ValueError, "val must hold only -1 and \\+1"):
            calibrate(train=self.train.float(), val=self.val * (1 - 1e-9), **sizes)
        with self.assertRaisesRegex(ValueError, "train must hold only -1 and \\+1"):
            calibrate(train=self.train * (1 - 1e-9), val=self.val, **sizes)
        # a floating dtype is required, not converted: integer and boolean spins are refused
        # where they used to be cast, like every other call of the package that takes spins
        for dtype in (torch.int8, torch.int64, torch.bool):
            with self.assertRaisesRegex(ValueError, "spins must have a floating dtype", msg=dtype):
                self.evaluator.score(self.gen_same.to(dtype))
            with self.assertRaisesRegex(ValueError, "train must have a floating dtype", msg=dtype):
                calibrate(train=self.train.to(dtype), val=self.val, **sizes)

    def test_same_distribution_measures_zero(self):
        result = self.evaluator.score(self.gen_same)
        self.assertLess(float((result.scores / result.standard_errors).abs().max()), NOISE)

    def test_interaction_mismatch_measured_band_blind(self):
        # means match by construction AND the balanced mixture has zero odd-order structure,
        # so this mismatch is purely even-order: the odd orders are structurally blind to it,
        # while every entry that can see an even interaction order measures it
        result = self.evaluator.score(self.gen_indep)
        snr = (result.scores / result.standard_errors)[0]
        for k in (1, 3):
            self.assertLess(abs(float(snr[k])), NOISE, k)
        for j in (0, 2, 4):
            self.assertGreater(float(snr[j]), 6.0, j)

    def test_uniform_score_is_the_data_spectrum(self):
        # the reference against the analytic uniform distribution: the mixture's Fourier weight is
        # (1 - 2 eps)^(2k) at even k and exactly 0 at odd k; independent fair bits ARE the
        # uniform distribution, so their score estimates the same population values within noise
        own = self.evaluator.uniform_score()
        data, data_error = own.scores[0], own.standard_errors[0]
        gamma2 = (1.0 - 2.0 * 0.1) ** 2
        snr = data / data_error
        for k in (2, 4):
            self.assertLess(abs(float(data[k]) - gamma2**k), 5 * float(data_error[k]), k)
            self.assertGreater(float(snr[k]), 10.0, k)
        for k in (1, 3):
            self.assertLess(abs(float(snr[k])), NOISE, k)
        result = self.evaluator.score(self.gen_indep)
        spread = torch.hypot(result.standard_errors[0], data_error)
        self.assertTrue(bool(((result.scores[0] - data).abs() < 5 * spread).all()))
        # ... so fair bits capture none of the data's structure where the data have some
        share, standard_error = captured_share(result)
        for k in (0, 2, 4):
            self.assertLess(abs(float(share[0, k])), 5 * float(standard_error[0, k]), k)

    def test_errors(self):
        ev_ = self.evaluator
        with self.assertRaisesRegex(ValueError, "whole number of blocks"):
            ev_.score(self.gen_same[:1000])
        with self.assertRaisesRegex(ValueError, "too few blocks: sample 'spins'"):
            ev_.score(self.gen_same[:128])
        with self.assertRaisesRegex(ValueError, "more than the 1024 of the reference"):
            ev_.score(mixture(2048))
        with self.assertRaisesRegex(ValueError, "spins must have one column for each of the 24"):
            ev_.score(self.gen_same[:, :-1])  # fewer columns
        with self.assertRaisesRegex(ValueError, "spins must hold only -1 and \\+1"):
            ev_.score(torch.zeros((1024, N), dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "spins must hold only -1 and \\+1"):
            ev_.score(0.5 * self.gen_same)  # soft spins are not cast into spins
        with self.assertRaisesRegex(ValueError, "these are bits"):
            ev_.score((self.gen_same + 1) / 2)
        with self.assertRaisesRegex(ValueError, "spins must have 2 dimensions"):
            ev_.score(self.gen_same[0])
        with self.assertRaisesRegex(ValueError, "at least one sample"):
            ev_.blocked({})
        with self.assertRaisesRegex(ValueError, "same number of rows"):  # paired block by block
            ev_.blocked({"long": self.gen_same, "short": self.gen_same[:512]})
        # an array, a list or None in the place of a sample, and a sample in the place of the
        # mapping of `blocked`, raise TypeError instead of failing on a missing attribute
        for bad in (self.gen_same.numpy(), self.gen_same.tolist()):
            with self.assertRaisesRegex(TypeError, "spins must be a torch.Tensor", msg=type(bad)):
                ev_.score(bad)
        with self.assertRaisesRegex(TypeError, "m must be a torch.Tensor, got NoneType"):
            ev_.blocked({"m": None})
        for bad in (self.gen_same, [("m", self.gen_same)]):
            with self.assertRaisesRegex(TypeError, "samples must be a mapping", msg=type(bad)):
                ev_.blocked(bad)
        with self.assertRaisesRegex(TypeError, "reference must be a torch.Tensor, got ndarray"):
            Evaluator(self.x.numpy(), BS)
        with self.assertRaisesRegex(ValueError, "whole number of blocks"):
            Evaluator(self.x[:1000], BS)
        with self.assertRaisesRegex(ValueError, "too few blocks: reference"):
            Evaluator(self.x[:128], BS)
        # below 2; a fraction, which is refused and not truncated to 32; not a number at all
        for bad in (0, 1, 32.5, "32", None, math.nan, math.inf):
            with self.assertRaisesRegex(ValueError, "block_size must be an integer", msg=repr(bad)):
                Evaluator(self.x, bad)
        for whole in (np.int64(BS), float(BS)):
            self.assertEqual(Evaluator(self.x, whole).block_size, BS)
        with self.assertRaisesRegex(ValueError, "reference must hold only -1 and \\+1"):
            Evaluator(torch.zeros((1024, N), dtype=torch.float64), BS)
        # the reference sets the dtype the scores are computed in, so it is not cast
        with self.assertRaisesRegex(ValueError, "reference must have a floating dtype.*int8"):
            Evaluator(self.x.to(torch.int8), BS)
        with self.assertRaisesRegex(ValueError, "too few blocks: reference has 0 rows"):
            Evaluator(self.x[:0], BS)
        # a reference shorter than one block: the advice names the rows to supply, where the
        # message used to say "trim it to 0 rows"
        with self.assertRaisesRegex(ValueError, "too few blocks: reference has 100 rows") as short:
            Evaluator(self.x[:100], 256)
        self.assertIn("supply >= 2048 rows", str(short.exception))
        self.assertNotIn("trim", str(short.exception))
        with self.assertRaisesRegex(ValueError, "trim it to 992 rows"):
            Evaluator(self.x[:1000], BS)

    def test_block_size_is_required(self):
        # block_size has no default. The old default of 4096 suited no reference below 32,768
        # rows, and on this one of 1024 rows its error advised to trim the reference to 0 rows
        with self.assertRaisesRegex(TypeError, "block_size"):
            Evaluator(self.x)
        with self.assertRaisesRegex(TypeError, "block_size"):
            Evaluator(self.x, alpha=torch.ones(N, dtype=torch.float64))
        self.assertEqual(Evaluator(self.x, BS).num_blocks, 32)
        self.assertEqual(Evaluator(self.x, block_size=BS).num_blocks, 32)

    def test_alpha_row_is_profile_zero(self):
        # holding kernel weights swaps row 0 of the battery from gaussian to the alpha kernel
        # (alpha @ the order rows) in the table, in every score, and in the reference; its
        # per-block scores are, by linearity, the same combination of the order rows' per-block
        # scores, and agree with scoring the row directly; the order rows are untouched
        alpha = torch.rand(N, dtype=torch.float64) + 0.05
        ev_ = Evaluator(self.x, BS, alpha=alpha)
        self.assertTrue(torch.equal(ev_.alpha, alpha))  # as given: nothing is normalized
        given = alpha.clone()
        alpha.zero_()  # ...in a copy, so the caller's tensor cannot change the row afterwards
        self.assertTrue(torch.equal(ev_.alpha, given))
        alpha = given
        # reading returns a copy as well: the alpha row is formed at the assignment, so an edit
        # of what was read can change neither the weights nor a score
        unedited = ev_.score(self.gen_indep).scores
        ev_.alpha.mul_(2.0)
        self.assertTrue(torch.equal(ev_.alpha, given))
        self.assertTrue(torch.equal(ev_.score(self.gen_indep).scores, unedited))
        self.assertEqual(ev_.profile_names[0], "alpha")
        profiles = ev_.profiles
        self.assertIs(ev_.profiles, profiles)  # the table in force is held, not rebuilt
        self.assertEqual(tuple(profiles.shape), (N + 1, N + 1))
        self.assertTrue(torch.equal(profiles[1:], kernel_profiles(N)[1:]))
        torch.testing.assert_close(profiles[0], ev_.alpha @ profiles[1:], rtol=0, atol=0)
        # the value at distance 0 is the weights' sum, not 1
        self.assertAlmostEqual(float(profiles[0, 0]), float(alpha.sum()), places=12)
        result = ev_.score(self.gen_indep)
        self.assertEqual(result.kernel_names[0], "alpha")
        blocks = result.blocks[0]  # (N + 1, 32)
        combined = torch.einsum("k,kb->b", ev_.alpha, blocks[1:])
        torch.testing.assert_close(blocks[0], combined, rtol=1e-12, atol=1e-14)
        direct = blocked_scores(self.x, {"xgen": self.gen_indep}, 32, profiles[:1]).blocks[0, 0]
        torch.testing.assert_close(blocks[0], direct, rtol=1e-12, atol=1e-13)
        scores = result.scores[0]
        self.assertAlmostEqual(float(scores[0]), float((ev_.alpha * scores[1:]).sum()), places=12)
        plain = self.evaluator.score(self.gen_indep)
        self.assertEqual(plain.kernel_names[0], "gaussian")
        self.assertTrue(torch.equal(result.scores[0, 1:], plain.scores[0, 1:]))
        self.assertTrue(torch.equal(result.standard_errors[0, 1:], plain.standard_errors[0, 1:]))
        data = ev_.uniform_score().scores[0]
        self.assertAlmostEqual(float(data[0]), float((ev_.alpha * data[1:]).sum()), places=12)
        self.assertTrue(torch.equal(data[1:], self.evaluator.uniform_score().scores[0, 1:]))
        # the weights are a property: None returns row 0 to gaussian, re-setting holds the new
        # weights as given (unit weights make row 0 the sum of the order rows, not their mean)
        ev_.alpha = None
        self.assertEqual(ev_.profile_names[0], "gaussian")
        self.assertTrue(torch.equal(ev_.score(self.gen_indep).scores, plain.scores))
        self.assertTrue(torch.equal(ev_.profiles, kernel_profiles(N)))
        ev_.alpha = torch.ones(N, dtype=torch.float64)
        self.assertTrue(torch.equal(ev_.alpha, torch.ones(N, dtype=torch.float64)))
        flat = ev_.uniform_score().scores[0]
        self.assertAlmostEqual(float(flat[0]), float(flat[1:].sum()), places=12)
        # all the weight on one order: the alpha row is that order row, at the weight's scale
        one = torch.zeros(N, dtype=torch.float64)
        one[1] = 3.0
        ev_.alpha = one
        one_scores = ev_.score(self.gen_indep).scores[0]
        torch.testing.assert_close(one_scores[0], 3.0 * one_scores[2], rtol=1e-12, atol=0)
        torch.testing.assert_close(ev_.profiles[0], 3.0 * ev_.profiles[2], rtol=1e-15, atol=0)

    def test_alpha_validation(self):
        ev_ = Evaluator(self.x, BS)
        for label, bad in {
            "2-D": torch.ones((2, N)),
            "empty": torch.ones(0),
            "scalar": torch.tensor(1.0),
            "short": torch.ones(N - 1),
        }.items():
            with self.assertRaisesRegex(ValueError, "alpha", msg=label):
                ev_.alpha = bad
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            ev_.alpha = -torch.ones(N)
        with self.assertRaisesRegex(ValueError, "positive"):
            ev_.alpha = torch.zeros(N)
        for value in (math.nan, math.inf):
            with self.assertRaisesRegex(ValueError, "finite", msg=repr(value)):
                ev_.alpha = torch.full((N,), value)
        self.assertIsNone(ev_.alpha)  # a rejected assignment leaves the weights unchanged
        self.assertEqual(ev_.score(self.gen_same).kernel_names[0], "gaussian")
        with self.assertRaisesRegex(ValueError, "alpha"):
            Evaluator(self.x, BS, alpha=torch.ones(3))
        # array-likes are not converted: alpha must be a tensor
        with self.assertRaisesRegex(ValueError, "alpha must be a 1-D tensor"):
            ev_.alpha = [1.0] * N
        ev_.alpha = torch.ones(N, dtype=torch.float64)
        self.assertEqual(ev_.alpha.dtype, torch.float64)
        # weights that were saved in another dtype are held in the reference's, so the alpha row
        # forms whatever they were saved as
        ev_.alpha = torch.ones(N)
        self.assertEqual(ev_.alpha.dtype, torch.float64)
        torch.testing.assert_close(ev_.profiles[0], ev_.profiles[1:].sum(0))

    def test_blocked_scores_many_models_against_the_reference(self):
        # several models at once, the reference's counts kept from construction: bitwise the
        # module-level blocked_scores on the same rows, under the evaluator's kernel names
        ys = {"same": self.gen_same, "u": UNIFORM, "indep": self.gen_indep}
        got = self.evaluator.blocked(ys)
        self.assertEqual(got.names, ("same", "u", "indep"))
        self.assertEqual(got.kernel_names, self.evaluator.profile_names)
        self.assertEqual((got.num_blocks, got.block_size), (32, BS))
        assert_same_result(self, got, blocked_scores(self.x, ys, 32, kernel_profiles(N)))
        # every sample of one call meets the reference alone: its numbers do not depend on
        # the samples beside it
        self.assertTrue(torch.equal(got.blocks[2], self.evaluator.score(self.gen_indep).blocks[0]))
        on_val = Evaluator(self.val, BS).blocked({"u": UNIFORM, "m": mixture(256)})
        self.assertEqual((tuple(on_val.blocks.shape), on_val.num_blocks), ((2, N + 1, 8), 8))

    def test_high_dimension_stays_finite(self):
        # a uniform sample at 1202 spins with flat kernel weights at row 0: every entry finite
        # where the middle orders' estimates and errors underflow toward zero
        n = 1202
        uniform = torch.randint(0, 2, (1024, n), dtype=torch.float64) * 2 - 1
        alpha = torch.ones(n, dtype=torch.float64)
        ev_ = Evaluator(uniform, block_size=128, alpha=alpha)
        data = ev_.uniform_score()
        self.assertEqual(tuple(data.scores.shape), (1, n + 1))
        self.assertTrue(bool(torch.isfinite(data.scores).all()))
        self.assertTrue(bool(torch.isfinite(data.standard_errors).all()))
        self.assertTrue(bool(torch.isfinite(ev_.profiles[0]).all()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_device_round_trip(self):
        # the computation runs where the reference lives: tables and results are on its device,
        # samples are moved there, and CPU and CUDA agree to float tolerance
        x, g, cal = mixture(512), mixture(512, 0.16), mixture(256)
        on_cpu = Evaluator(x, block_size=BS)
        on_gpu = Evaluator(x.cuda(), block_size=BS)
        self.assertEqual(on_gpu.reference.device.type, "cuda")
        self.assertEqual(on_gpu.profiles.device.type, "cuda")
        a = on_cpu.score(g)
        for sample in (g.cuda(), g):  # a CPU sample is moved to the CUDA reference
            b = on_gpu.score(sample)
            for field in TENSOR_FIELDS:
                self.assertEqual(getattr(b, field).device.type, "cuda", field)
            torch.testing.assert_close(b.scores.cpu(), a.scores, rtol=1e-11, atol=1e-13)
        torch.testing.assert_close(
            on_gpu.uniform_score().scores.cpu(), on_cpu.uniform_score().scores,
            rtol=1e-11, atol=1e-13,
        )
        self.assertEqual(on_cpu.score(g.cuda()).scores.device.type, "cpu")
        # the calibration computes where train lives and moves val there; weights fitted
        # elsewhere are held on the reference's device
        weights = calibrate(train=mixture(512).cuda(), val=cal, block_size=BS, test_blocks=16).alpha
        self.assertEqual(weights.device.type, "cuda")
        on_cpu.alpha = weights
        self.assertEqual(on_cpu.alpha.device.type, "cpu")
        on_gpu.alpha = weights.cpu()
        self.assertEqual(on_gpu.alpha.device.type, "cuda")


class TestCalibrate(SeededTestCase):
    """``calibrate``: the two-level alpha row on the zero-mean mixture.

    The mixture's spectrum is exact (``f_k = 0.64^k`` at even orders, ``0`` at odd orders), so
    the measurable set and the two weight levels have a closed form to be checked against; every
    statistical assertion has a tolerance that covers the sampling noise of the fixtures.
    """

    @classmethod
    def setUpClass(cls):
        cls.train = mixture(2048)
        cls.val = mixture(256)
        cls.x = mixture(1024)
        cls.evaluator = Evaluator(cls.x, block_size=BS)

    def calibrate(self, **kwargs) -> Calibration:
        """The class's calibration splits, calibrated for the class's evaluator."""
        sizes = {"block_size": BS, "test_blocks": self.evaluator.num_blocks}
        return calibrate(train=self.train, val=self.val, **(sizes | kwargs))

    def test_rule_reproduced_by_hand_from_the_report(self):
        # the returned record is the rule's own input: the gate and the two weight levels
        # recompute from its pooled fourier weights, standard errors and floor exactly
        cal = self.calibrate()
        self.assertIsInstance(cal, Calibration)
        self.assertEqual(cal.num_blocks, 64 + 8)  # train and val blocks, pooled
        self.assertEqual((cal.ratio, cal.test_blocks, cal.floor), (10.0, 32, 1e-3))
        for field in (cal.alpha, cal.fourier_weight, cal.standard_error, cal.noise, cal.shares):
            self.assertEqual((tuple(field.shape), field.dtype), ((N,), torch.float64))
        self.assertEqual((tuple(cal.measurable.shape), cal.measurable.dtype), ((N,), torch.bool))
        # pooled fourier weights: the two splits' own scores against the uniform distribution,
        # block by block, as evaluators that hold them report them, concatenated
        on_train, on_val = Evaluator(self.train, BS), Evaluator(self.val, BS)
        arms = torch.cat(
            [on.uniform_score().uniform_blocks[1:] for on in (on_train, on_val)], dim=1
        )
        self.assertTrue(torch.equal(cal.fourier_weight, arms.mean(dim=1)))
        self.assertTrue(torch.equal(cal.standard_error, arms.std(dim=1) / math.sqrt(72)))
        # the floor: the first val-sized rows of train against the val blocks, per order, scaled
        # to the reference's block count
        per_block = on_val.score(self.train[: self.val.shape[0]]).blocks[0, 1:]
        self.assertTrue(torch.equal(cal.noise, per_block.std(dim=1) / math.sqrt(32)))
        resolved = cal.fourier_weight - 3.0 * cal.standard_error > 0
        gate = resolved & (cal.noise > 0) & (cal.fourier_weight >= 10.0 * cal.noise)
        self.assertTrue(torch.equal(cal.measurable, gate))
        m = int(gate.sum())
        self.assertTrue(0 < m < N)
        high, low = (1 - 1e-3) / m, 1e-3 / (N - m)
        levels = torch.tensor([low, high], dtype=torch.float64)
        expected = levels[gate.to(torch.long)]
        torch.testing.assert_close(cal.alpha, expected, rtol=0, atol=1e-15)
        self.assertEqual(cal.effective_floor, 1e-3)
        # the calibrated row sums to 1 (the rule's property; the setter normalizes nothing),
        # is positive, and the shares of the calibration baseline sum to 1
        self.assertAlmostEqual(float(cal.alpha.sum()), 1.0, places=12)
        self.assertGreater(float(cal.alpha.min()), 0.0)
        self.assertAlmostEqual(float(cal.shares.sum()), 1.0, places=12)
        torch.testing.assert_close(
            cal.shares,
            cal.alpha * cal.fourier_weight / (cal.alpha @ cal.fourier_weight),
            rtol=1e-12,
            atol=0,
        )

    def test_calibrate_changes_nothing(self):
        # a function of two splits of the data and two numbers: it holds no evaluator, changes
        # none, and leaves the two splits as they were. The caller assigns the weights, and
        # only then is profile 0 the alpha row, in a tensor of the evaluator's own
        ev_ = Evaluator(self.x, block_size=BS)
        before = ev_.score(self.train[:1024])
        train, val = self.train.clone(), self.val.clone()
        cal = calibrate(train=train, val=val, block_size=ev_.block_size, test_blocks=ev_.num_blocks)
        self.assertTrue(torch.equal(train, self.train) and torch.equal(val, self.val))
        self.assertIsNone(ev_.alpha)
        self.assertEqual(ev_.profile_names[0], "gaussian")
        assert_same_result(self, ev_.score(self.train[:1024]), before)
        ev_.alpha = cal.alpha
        self.assertEqual(ev_.profile_names[0], "alpha")
        self.assertTrue(torch.equal(ev_.alpha, cal.alpha))
        self.assertIsNot(ev_.alpha, cal.alpha)  # mutating the record cannot change the kernel
        after = ev_.score(self.train[:1024])
        self.assertEqual(after.kernel_names[0], "alpha")
        self.assertTrue(torch.equal(after.scores[0, 1:], before.scores[0, 1:]))
        self.assertFalse(torch.equal(after.scores[0, :1], before.scores[0, :1]))
        # every argument goes by keyword, since two tensors of spins meet
        with self.assertRaises(TypeError):
            calibrate(self.train, self.val, block_size=BS, test_blocks=32)
        with self.assertRaisesRegex(TypeError, "test_blocks"):
            calibrate(train=self.train, val=self.val, block_size=BS)
        with self.assertRaisesRegex(TypeError, "block_size"):
            calibrate(train=self.train, val=self.val, test_blocks=32)

    def test_mixture_gate_follows_the_exact_spectrum(self):
        # f_k = 0.64^k at even orders and 0 at odd orders: the low even orders carry structure
        # well above the floor and are measurable, every odd order carries none and is not
        cal = self.calibrate()
        self.assertTrue(bool(cal.measurable[1]) and bool(cal.measurable[3]))  # orders 2 and 4
        self.assertFalse(bool(cal.measurable[0::2].any()))  # orders 1, 3, 5, ...
        m = int(cal.measurable.sum())
        on = cal.alpha[cal.measurable]
        torch.testing.assert_close(on, on[:1].expand_as(on), rtol=0, atol=1e-15)  # one level
        self.assertAlmostEqual(float(on[0]), (1 - cal.floor) / m, places=15)
        off = cal.alpha[~cal.measurable]
        torch.testing.assert_close(off, off[:1].expand_as(off), rtol=0, atol=1e-15)
        self.assertAlmostEqual(float(off[0]), cal.floor / (N - m), places=15)
        self.assertGreater(float(on[0]), float(off[0]))

    def test_forgiving_bound_and_the_two_readings(self):
        # a model that imposes odd-order structure on the mixture (cluster weights 0.65/0.35,
        # every even-order coefficient exact) pays at most 4 * floor at the unmeasurable orders
        # (exactly, per block, since every per-order score lies in [-4, 4]) and in practice at
        # most the floor, since an unmeasurable order's score is about the structure imposed
        # there, itself at most 1; its headline sits near the noise level, while fair bits (no
        # pairwise structure) read the full baseline
        cal = self.calibrate()
        ev_ = Evaluator(self.x, block_size=BS, alpha=cal.alpha)
        spurious = mixture_with_means(1024, p_plus=0.65)
        result = ev_.blocked({"spurious": spurious, "fair": indep(1024)})
        per_order = result.blocks[:, 1:]  # (2, N, B)
        rejected = ~cal.measurable
        cost = torch.einsum("k,kb->b", cal.alpha[rejected], per_order[0, rejected])
        self.assertLessEqual(float(cost.max()), 4 * cal.effective_floor + 1e-12)
        self.assertLessEqual(float(cost.mean()), cal.effective_floor)
        share, _ = captured_share(result)  # of the alpha row's baseline, both models
        self.assertGreater(float(share[0, 0]), 0.95)  # spurious means: forgiven
        self.assertAlmostEqual(float(share[1, 0]), 0.0, delta=0.1)  # fair bits: nothing captured

    def test_a_real_sample_reads_at_the_floor(self):
        # real data of the reference's size against the reference: the headline is within a
        # few standard errors of zero; the measurable orders are exactly those where that
        # floor is far below the data's weight, so a sample that misses them reads the baseline
        cal = self.calibrate()
        ev_ = Evaluator(self.x, block_size=BS, alpha=cal.alpha)
        result = ev_.score(self.train[: self.x.shape[0]])
        score = float(result.scores[0, 0])
        standard_error = float(result.standard_errors[0, 0])
        self.assertLess(abs(score), 6.0 * standard_error)
        self.assertGreater(float(ev_.uniform_score().scores[0, 0]), 10.0 * standard_error)
        self.assertTrue(
            bool((cal.fourier_weight[cal.measurable] >= 10 * cal.noise[cal.measurable]).all())
        )

    def test_weights_depend_on_the_calibration_samples_alone(self):
        # no reference enters: the same samples and the same two numbers give bitwise the same
        # weights at every call (the rule is deterministic)
        first = self.calibrate()
        self.assertTrue(torch.equal(self.calibrate().alpha, first.alpha))
        # the block count of the reference enters through the noise floor alone: told another
        # count, the rule scales the floor and may keep other orders
        shorter = self.calibrate(test_blocks=8)
        self.assertFalse(torch.equal(shorter.noise, first.noise))
        torch.testing.assert_close(shorter.noise, first.noise * 2.0, rtol=1e-12, atol=0)
        self.assertTrue(torch.equal(shorter.fourier_weight, first.fourier_weight))
        # the computation runs in the dtype of train: val is cast there, like every sample scored
        cast = calibrate(train=self.train, val=self.val.float(), block_size=BS, test_blocks=32)
        self.assertTrue(torch.equal(cast.alpha, first.alpha))
        single = calibrate(train=self.train.float(), val=self.val, block_size=BS, test_blocks=32)
        self.assertEqual(single.alpha.dtype, torch.float32)
        self.assertTrue(torch.equal(single.measurable, first.measurable))

    def test_ratio_and_test_blocks_dials(self):
        # a stricter ratio keeps no more orders; the floor scales as 1 / sqrt(test_blocks), so
        # a test split four times as long halves it and can only widen the measurable set
        counts = [int(self.calibrate(ratio=r).measurable.sum()) for r in (1.0, 10.0, 100.0)]
        self.assertEqual(counts, sorted(counts, reverse=True))
        base = self.calibrate(test_blocks=32)
        longer = self.calibrate(test_blocks=128)
        torch.testing.assert_close(longer.noise * 2.0, base.noise, rtol=1e-12, atol=0)
        self.assertGreaterEqual(int(longer.measurable.sum()), int(base.measurable.sum()))
        with self.assertWarnsRegex(RuntimeWarning, "no order is measurable"):
            flat = self.calibrate(ratio=1e12)
        torch.testing.assert_close(
            flat.alpha, torch.full((N,), 1.0 / N, dtype=torch.float64), rtol=0, atol=1e-15
        )
        self.assertEqual(flat.effective_floor, 1.0)

    def test_eps_sets_the_floor(self):
        cal = self.calibrate(eps=0.1)
        self.assertEqual((cal.floor, cal.effective_floor), (0.1, 0.1))
        self.assertAlmostEqual(float(cal.alpha[~cal.measurable].sum()), 0.1, places=12)
        self.assertAlmostEqual(float(cal.alpha[cal.measurable].sum()), 0.9, places=12)
        self.assertGreaterEqual(float(cal.alpha.min()), 0.1 / N)
        # eps moves no gate
        self.assertTrue(torch.equal(cal.measurable, self.calibrate().measurable))

    def test_validation(self):
        for kwargs in (
            {"ratio": -0.5},
            {"ratio": 0.0},
            {"ratio": math.nan},
            {"ratio": math.inf},
            {"eps": 0.0},
            {"eps": 1.0},
            {"eps": -1.0},
            {"test_blocks": 0},
            {"block_size": 1},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                self.calibrate(**kwargs)
        # a fraction of a block is refused: truncated to 2, it would set the noise floor
        with self.assertRaisesRegex(ValueError, "test_blocks must be an integer >= 1, got 2.7"):
            self.calibrate(test_blocks=2.7)
        with self.assertRaisesRegex(ValueError, "block_size must be an integer >= 2, got 32.5"):
            self.calibrate(block_size=32.5)
        whole = self.calibrate(test_blocks=64.0).test_blocks
        self.assertEqual((whole, type(whole)), (64, int))
        sizes = {"block_size": BS, "test_blocks": 32}
        with self.assertRaisesRegex(ValueError, "train has 256 rows but val has 512"):
            calibrate(train=mixture(256), val=mixture(512), **sizes)
        # the calibration splits are blocked like a reference
        with self.assertRaisesRegex(ValueError, "too few blocks: val"):
            calibrate(train=self.train, val=self.val[:64], **sizes)
        with self.assertRaisesRegex(ValueError, "train has 2000 rows, not a whole number"):
            calibrate(train=self.train[:2000], val=self.val, **sizes)
        with self.assertRaisesRegex(ValueError, "val must have one column for each of the 24"):
            calibrate(train=self.train, val=self.val[:, :-1], **sizes)
        with self.assertRaisesRegex(ValueError, "train must hold only -1 and \\+1"):
            calibrate(train=torch.zeros((2048, N), dtype=torch.float64), val=self.val, **sizes)
        with self.assertRaisesRegex(TypeError, "val must be a torch.Tensor, got ndarray"):
            calibrate(train=self.train, val=self.val.numpy(), **sizes)
        # weights of another length than an evaluator's spins are refused when they are assigned
        narrow = calibrate(train=self.train[:, :8], val=self.val[:, :8], **sizes)
        with self.assertRaisesRegex(ValueError, "alpha must hold one weight per order 1..24"):
            self.evaluator.alpha = narrow.alpha
        self.assertIsNone(self.evaluator.alpha)

    def test_nothing_resolved_falls_back_to_flat_with_a_warning(self):
        # every block a full enumeration of {-1, +1}^6: the within-block score of every order
        # kernel against uniform is exactly -1 / (2^6 - 1) in every block, so nothing clears the
        # resolution gate, the standard errors vanish, and the rule must fall back to flat
        # weights, with a warning, since flat weights here are a default, not evidence
        n = 6
        states = torch.tensor(
            [[1.0 if (i >> b) & 1 else -1.0 for b in range(n)] for i in range(1 << n)],
            dtype=torch.float64,
        )

        def enumerations(blocks: int) -> torch.Tensor:
            return torch.cat([states[torch.randperm(1 << n)] for _ in range(blocks)])

        with self.assertWarnsRegex(RuntimeWarning, "no order is measurable"):
            cal = calibrate(
                train=enumerations(8), val=enumerations(8), block_size=1 << n, test_blocks=8
            )
        self.assertFalse(bool(cal.measurable.any()))
        torch.testing.assert_close(
            cal.fourier_weight, torch.full((n,), -1.0 / 63, dtype=torch.float64), rtol=0, atol=1e-14
        )
        self.assertEqual(float(cal.standard_error.max()), 0.0)
        torch.testing.assert_close(
            cal.alpha, torch.full((n,), 1.0 / n, dtype=torch.float64), rtol=0, atol=1e-15
        )
        self.assertEqual(cal.effective_floor, 1.0)
        self.assertTrue(bool(torch.isnan(cal.shares).all()))  # no positive baseline to share


class TestLoss(SeededTestCase):
    """The differentiable loss with an evaluator's kernel weights: the evaluator's counting
    estimator at hard spins. (``tests/test_functional.py`` tests the loss on its own.)"""

    @classmethod
    def setUpClass(cls):
        cls.x = mixture(1024)
        cls.train = mixture(2048)
        cls.evaluator = Evaluator(cls.x, block_size=BS)

    def test_hard_spins_reproduce_the_counting_estimator(self):
        # single block: the plain U-statistic over all pairs; block_size: the blocked paired
        # estimator; both equal blocked_scores on the same rows to rounding, profile by profile,
        # and a batch scored against a reference of its own size by an evaluator
        ev_ = self.evaluator
        y, xb = mixture(256), self.train[:256]
        loss = maximum_mean_discrepancy_loss(y, xb)
        self.assertEqual((tuple(loss.shape), loss.dtype), ((N + 1,), torch.float64))
        single = blocked_scores(xb, {"y": y}, 1, ev_.profiles).scores[0]
        torch.testing.assert_close(loss, single, rtol=0, atol=1e-8)
        blocked = maximum_mean_discrepancy_loss(y, xb, block_size=32)
        eight = blocked_scores(xb, {"y": y}, 8, ev_.profiles).scores[0]
        torch.testing.assert_close(blocked, eight, rtol=0, atol=1e-8)
        torch.testing.assert_close(blocked, Evaluator(xb, BS).score(y).scores[0], rtol=0, atol=1e-8)
        self.assertFalse(loss.requires_grad)  # no autograd history in, none out
        loss32 = maximum_mean_discrepancy_loss(y.float(), xb.float(), block_size=32)
        self.assertEqual(loss32.dtype, torch.float32)
        torch.testing.assert_close(loss32.double(), blocked, rtol=1e-4, atol=1e-5)

    def test_alpha_row_is_profile_zero_of_the_loss(self):
        # with the kernel weights an evaluator holds, loss[0] is alpha @ loss[1:] and equals
        # the evaluator's estimate of the alpha row; without them, loss[0] is the Gaussian
        # kernel's U-statistic computed straight from the Grams
        ev_ = Evaluator(self.x, BS)
        y, xb = mixture(256), self.train[:256]
        loss = maximum_mean_discrepancy_loss(y, xb, block_size=64)
        sigma = math.sqrt(N)

        def gaussian_mean(a: torch.Tensor, b: torch.Tensor, within: bool) -> torch.Tensor:
            kernel = torch.exp(-((N - a @ b.T) / 2) / sigma)
            if within:
                kernel = kernel - torch.diag(torch.diagonal(kernel))
                return kernel.sum() / (a.shape[0] * (a.shape[0] - 1))
            return kernel.mean()

        direct = torch.stack(
            [
                gaussian_mean(xb[b], xb[b], True)
                + gaussian_mean(y[b], y[b], True)
                - 2 * gaussian_mean(xb[b], y[b], False)
                for b in (slice(i * 64, (i + 1) * 64) for i in range(4))
            ]
        ).mean()
        torch.testing.assert_close(loss[0], direct, rtol=1e-10, atol=1e-12)
        ev_.alpha = torch.rand(N, dtype=torch.float64) + 0.1
        loss_a = maximum_mean_discrepancy_loss(y, xb, alpha=ev_.alpha, block_size=64)
        torch.testing.assert_close(loss_a[0], ev_.alpha @ loss_a[1:], rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(loss_a[1:], loss[1:], rtol=0, atol=0)  # orders untouched
        row = blocked_scores(xb, {"y": y}, 4, ev_.profiles).scores[0, 0]
        torch.testing.assert_close(loss_a[0], row, rtol=0, atol=1e-9)

    def test_calibrated_weights_train_a_soft_batch(self):
        # the weights a calibration fits are the alpha of the loss: a tanh output in (-1, 1)
        # gets a finite per-profile loss with finite gradients under the calibrated headline
        calibration = calibrate(
            train=self.train, val=mixture(256), block_size=BS, test_blocks=32
        )
        soft = torch.tanh(torch.randn(64, N, dtype=torch.float64)).requires_grad_()
        loss = maximum_mean_discrepancy_loss(
            soft, self.train[:64], alpha=calibration.alpha, block_size=32
        )
        self.assertEqual((tuple(loss.shape), loss.dtype), ((N + 1,), torch.float64))
        self.assertTrue(loss.requires_grad)
        self.assertTrue(bool(torch.isfinite(loss).all()))
        loss[0].backward()
        self.assertEqual(tuple(soft.grad.shape), (64, N))
        self.assertTrue(bool(torch.isfinite(soft.grad).all()))
        self.assertGreater(float(soft.grad.abs().max()), 0.0)


class TestBatteryIndependence(SeededTestCase):
    def test_battery_chosen_from_the_scored_rows_biases_the_gap(self):
        # each arm's estimate is unbiased only for a battery fixed without looking at the rows
        # it scores: under IID uniform sampling with Q = P, picking the order on which one arm
        # ("base") looks best reads that arm low on the chosen entry and biases the paired
        # gap upward (a mean standardized gap near +0.7 noise units at B = 8 blocks), while
        # the same rule run on a disjoint calibration split and a fixed order both stay at
        # zero within noise. Monte Carlo.
        n, num_blocks, r, trials = 16, 8, 16, 600
        m = num_blocks * r
        table = kernel_profiles(n)[1:7]  # orders 1..6

        def uniform(rows: int) -> torch.Tensor:
            return torch.randint(0, 2, (rows, n), dtype=torch.float64) * 2 - 1

        z: dict[str, list[float]] = {"scored": [], "calibration": [], "fixed": []}
        for _ in range(trials):
            scored = blocked_scores(
                uniform(m), {"gen": uniform(m), "base": uniform(m)}, num_blocks, table
            )
            cal = blocked_scores(uniform(m), {"cal": uniform(m)}, num_blocks, table)
            by_base = int(scored.scores[1].argmin())
            by_cal = int(cal.scores[0].argmin())
            for rule, j in (("scored", by_base), ("calibration", by_cal), ("fixed", 0)):
                d = scored.blocks[0, j] - scored.blocks[1, j]  # generated minus base
                z[rule].append(float(d.mean() / (d.std() / math.sqrt(num_blocks))))
        mean = {rule: float(np.mean(v)) for rule, v in z.items()}
        se = {rule: float(np.std(v, ddof=1) / math.sqrt(trials)) for rule, v in z.items()}
        self.assertLess(abs(mean["fixed"]), 4 * se["fixed"], (mean, se))
        self.assertLess(abs(mean["calibration"]), 4 * se["calibration"], (mean, se))
        self.assertGreater(mean["scored"], 0.5, (mean, se))
        self.assertGreater(mean["scored"], 8 * se["scored"], (mean, se))


if __name__ == "__main__":
    unittest.main()
