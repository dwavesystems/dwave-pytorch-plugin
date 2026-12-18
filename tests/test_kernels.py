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
"""Tests of the Hamming-isotropic kernel battery: the profile tables against exact integer and
rational arithmetic, the spectra against direct enumeration and against the eigendecomposition
of the kernel matrix, the differentiable sums against the tables and against finite differences,
and the unbiased estimate of the squared MMD against its evaluation pair by pair."""

import math
import unittest
from decimal import Decimal, getcontext
from fractions import Fraction
from typing import Any

import numpy as np
import torch

import dwave.plugins.torch.kernels as kernels
from dwave.plugins.torch.kernels import (
    KravchukSums,
    kernel_means,
    kernel_profiles,
    kernel_spectrum,
    squared_mmd,
    squared_mmd_leave_one_out,
    unbiased_mmd,
    uniform_kernel_mean,
    validate_alpha,
)
from tests.helper_functions import enumerate_walsh


def exact_integer_rows(n: int, k_max: int) -> list[list[int]]:
    """K_k(d) for k = 0..k_max as exact integers (the raw three-term recurrence)."""
    rows = [[1] * (n + 1), [n - 2 * d for d in range(n + 1)]]
    for k in range(1, k_max):
        prev, cur = rows[k - 1], rows[k]
        rows.append(
            [((n - 2 * d) * cur[d] - (n - k + 1) * prev[d]) // (k + 1) for d in range(n + 1)]
        )
    return rows[: k_max + 1]


def exact_normalized_rows(n: int) -> np.ndarray:
    """Every R_k(d) = K_k(d) / C(n, k) from the exact integer rows, converted to float last."""
    rows = exact_integer_rows(n, n)
    return np.array([[v / math.comb(n, k) for v in row] for k, row in enumerate(rows)], dtype=float)


def exact_eigenvalue(table: Any, j: int, n: int, rows: list[list[int]]) -> Fraction:
    """Exact Walsh eigenvalue of a binary64 profile table at order j.

    lambda_j = 2^-n sum_d f(d) K_d(j), with K_d(j) = K_j(d) C(n, d) / C(n, j).
    """
    acc = sum(Fraction(float(table[d])) * rows[j][d] * math.comb(n, d) for d in range(n + 1))
    return Fraction(acc) / math.comb(n, j) / 2**n


class TestProfiles(unittest.TestCase):
    def test_table_layout_and_index_convention(self):
        # (n + 1, n + 1) float64: row 0 gaussian, row k the order-k profile, column d the value
        # at Hamming distance d; every order row has unit diagonal
        n = 8
        table = kernel_profiles(n)
        self.assertEqual(tuple(table.shape), (n + 1, n + 1))
        self.assertEqual(table.dtype, torch.float64)
        d = torch.arange(n + 1, dtype=torch.float64)
        torch.testing.assert_close(table[0], torch.exp(-d / math.sqrt(n)), rtol=1e-15, atol=0)
        np.testing.assert_array_equal(table[1:, 0].numpy(), 1.0)
        torch.testing.assert_close(kernel_profiles(np.int64(n)), table, rtol=0, atol=0)
        # dtype and device are allocation parameters: a float32 table is swept in float32
        table32 = kernel_profiles(n, dtype=torch.float32)
        self.assertEqual(table32.dtype, torch.float32)
        torch.testing.assert_close(table32.double(), table, rtol=0, atol=1e-6)
        for bad in (0, -1):
            with self.assertRaisesRegex(ValueError, "^dim must be", msg=repr(bad)):
                kernel_profiles(bad)
        # an integer table would hold the profiles truncated toward zero
        with self.assertRaisesRegex(ValueError, "dtype must be a floating dtype, got torch.int64"):
            kernel_profiles(n, dtype=torch.long)

    def test_uniform_distance_law_matches_exact_binomials(self):
        # the Binomial(dim, 1/2) law of the distance to a uniform draw, C(dim, d) / 2^dim, which
        # weights the profile in `uniform_kernel_mean`: the mean of the profile that is 1 at one
        # distance and 0 elsewhere is the probability of that distance. Every probability to
        # ~1e-12 relative, and finite where the binomial itself is past the float ceiling
        # (C(4800, 2400) ~ 1e1443)
        for dim in (1, 2, 8, 200):
            got = uniform_kernel_mean(torch.eye(dim + 1, dtype=torch.float64)).numpy()
            exact = np.array([float(Fraction(math.comb(dim, d), 2**dim)) for d in range(dim + 1)])
            np.testing.assert_allclose(got, exact, rtol=1e-12, err_msg=f"dim={dim}")
        central = torch.zeros(4801, dtype=torch.float64)
        central[2400] = 1.0
        exact = float(Fraction(math.comb(4800, 2400), 2**4800))
        self.assertAlmostEqual(float(uniform_kernel_mean(central)) / exact, 1.0, delta=1e-9)
        # the law sums to one, to the few 1e-12 relative that the lgamma route keeps at dim = 4800
        total = uniform_kernel_mean(torch.ones(4801, dtype=torch.float64))
        self.assertAlmostEqual(float(total), 1.0, delta=1e-10)

    def test_gaussian_bandwidth_is_sqrt_n(self):
        # the Gaussian kernel exp(-d_H / sigma) at sigma = sqrt(n): on spins d_H = ||x - y||^2 / 4,
        # so this is the Gaussian radial-basis-function kernel in Euclidean metric
        for n in (2, 16, 100):
            d = np.arange(n + 1, dtype=np.float64)
            np.testing.assert_allclose(
                kernel_profiles(n)[0].numpy(), np.exp(-d / math.sqrt(n)), rtol=1e-15
            )

    def test_all_degrees_all_distances_match_exact_integers(self):
        # the forward sweep run past n/2 returns rounding noise divided by a vanishing C(n, k)
        # (R_100(1) ~ 7e10 instead of -1 at n = 100); every degree at every distance matches the
        # exact big-integer values to ~1e-13 and stays inside [-1, 1]; the boundary rows have
        # elementary closed forms
        for n in (7, 8, 50, 100, 200):
            got = kernel_profiles(n).numpy()
            exact = exact_normalized_rows(n)
            np.testing.assert_allclose(got[1:], exact[1:], atol=2e-13, rtol=0, err_msg=f"n={n}")
            self.assertLessEqual(float(np.abs(got[1:]).max()), 1.0 + 1e-12)
            d = np.arange(n + 1)
            np.testing.assert_array_equal(got[n], (-1.0) ** d)  # R_n(d) = (-1)^d exactly
            np.testing.assert_allclose(got[n - 1], (-1.0) ** d * (n - 2 * d) / n, atol=1e-15)

    def test_deep_projections_no_float_ceiling(self):
        # the normalized recurrence keeps every order representable at any (n, k): these
        # degrees overflow the raw-row route (C(4800, 165) > 1.8e308)
        n = 4800
        rows = kernel_profiles(n)
        for k in (165, 300):
            prof = rows[k]
            self.assertEqual(float(prof[0]), 1.0)  # unit diagonal, exact
            self.assertLessEqual(float(prof.abs().max()), 1.0 + 1e-12)
            # exact big-integer cross-check at d = 1: K_k(1) = C(n-1, k) - C(n-1, k-1),
            # so R_k(1) = (n - 2k)/n
            exact = Fraction(math.comb(n - 1, k) - math.comb(n - 1, k - 1), math.comb(n, k))
            self.assertAlmostEqual(float(prof[1]), float(exact), places=12)

    def test_deep_degrees_near_n_at_large_n(self):
        # the reflection R_{n-k}(d) = (-1)^d R_k(d) serves the upper half at any n: the top
        # rows are exact, and a reflected row equals its swept partner to the sign
        n = 4800
        d = np.arange(n + 1)
        rows = kernel_profiles(n).numpy()
        np.testing.assert_array_equal(rows[4800], (-1.0) ** d)
        np.testing.assert_allclose(rows[4799], (-1.0) ** d * (n - 2 * d) / n, atol=1e-15)
        np.testing.assert_array_equal(rows[4635], (-1.0) ** d * rows[165])
        central = rows[2400]
        self.assertLessEqual(float(np.abs(central).max()), 1.0 + 1e-12)
        self.assertEqual(float(central[0]), 1.0)
        self.assertLess(float(np.abs(central[1::2]).max()), 1e-13)  # K_{n/2}(odd d) = 0
        k = 2400  # a central-row spot check against the exact integer at d = 2
        exact = (math.comb(n - 2, k) - 2 * math.comb(n - 2, k - 1) + math.comb(n - 2, k - 2)) / (
            math.comb(n, k)
        )
        self.assertAlmostEqual(float(central[2]), exact, places=13)

    def test_full_table_rows_are_reflections(self):
        n = 200
        table = kernel_profiles(n)
        self.assertEqual(table.numel() * table.element_size(), (n + 1) ** 2 * 8)
        d = torch.arange(n + 1, dtype=torch.float64)
        self.assertTrue(torch.equal(table[199], (-1.0) ** d * table[1]))
        self.assertLess(float(table[100][1::2].abs().max()), 1e-13)  # K_{n/2}(odd d) = 0

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_device(self):
        n = 16
        cpu, gpu = kernel_profiles(n), kernel_profiles(n, device="cuda")
        self.assertEqual(gpu.device.type, "cuda")
        torch.testing.assert_close(gpu.cpu(), cpu, rtol=1e-14, atol=1e-14)
        d = torch.rand(5, 7, dtype=torch.float64, device="cuda") * n
        self.assertEqual(kernel_means(d, n).device.type, "cuda")


class TestSpectra(unittest.TestCase):
    """Spectral identities against direct enumeration (n = 8: all 256 configurations and
    subsets)."""

    n = 8

    @classmethod
    def setUpClass(cls):
        n = cls.n
        cls.configurations, cls.orders, cls.chi = enumerate_walsh(n)
        integers = cls.configurations.astype(np.int32)
        cls.dh = (n - integers @ integers.T) >> 1
        cls.table = kernel_profiles(n).numpy()  # (9, 9): row 0 gaussian, row k order k
        # order spectra by direct enumeration, the machinery-free oracle:
        # lambda_S = 2^-n sum_u f(#neg(u)) chi_S(u), one value per subset
        cls.neg = ((1 - cls.configurations) // 2).sum(axis=1)
        cls.lam_by_subset = np.stack([(cls.chi @ row[cls.neg]) / (1 << n) for row in cls.table])
        cls.lam = np.array(
            [[ls[cls.orders == j][0] for j in range(n + 1)] for ls in cls.lam_by_subset]
        )  # (9, 9): row j = kernel entry, column = interaction order

    def spectrum(self, profile: np.ndarray) -> np.ndarray:
        """The Walsh spectrum of a profile by enumeration, checked to be isotropic."""
        by_subset = (self.chi @ profile[self.neg]) / (1 << self.n)
        for order in range(self.n + 1):
            self.assertLess(float(np.ptp(by_subset[self.orders == order])), 1e-12)  # isotropic
        return np.array([by_subset[self.orders == j][0] for j in range(self.n + 1)])

    def test_spectra_by_enumeration_are_isotropic_and_rebuild(self):
        # lambda_S depends only on |S| (Hamming isotropy), and the kernel rebuilds from its
        # order spectrum: kappa(x, y) = sum_S lambda_{|S|} chi_S(x) chi_S(y)
        for j, row in enumerate(self.table):
            ls = self.lam_by_subset[j]
            for order in range(self.n + 1):
                self.assertLess(float(np.ptp(ls[self.orders == order])), 1e-10, j)
            rebuilt = self.chi.T @ (self.lam[j][self.orders][:, None] * self.chi)
            np.testing.assert_allclose(rebuilt, row[self.dh], atol=1e-8, err_msg=str(j))

    def test_gaussian_spectrum_is_geometric(self):
        # the closed form the spectra plot draws: lambda_j proportional to rho^j with
        # rho = tanh(1/(2 sqrt(n)))
        rho = math.tanh(1.0 / (2.0 * math.sqrt(self.n)))
        lam = self.lam[0]
        np.testing.assert_allclose(lam[2:] / lam[1:-1], rho, rtol=1e-9)

    def test_order_rows_are_explicit_kravchuk_sums_and_single_bands(self):
        n = self.n
        for k in range(1, n + 1):
            norm = math.comb(n, k)
            exact = np.array(
                [
                    sum(
                        (-1) ** i * math.comb(d, i) * math.comb(n - d, k - i)
                        for i in range(max(0, k - (n - d)), min(k, d) + 1)
                    )
                    for d in range(n + 1)
                ],
                dtype=float,
            )
            np.testing.assert_allclose(self.table[k] * norm, exact, rtol=1e-10)
            expected = np.zeros(n + 1)
            expected[k] = 1.0 / norm
            np.testing.assert_allclose(self.lam[k], expected, atol=1e-10)

    def test_propriety_dictionary(self):
        # proper <=> conditionally positive semi-definite (order >= 1 eigenvalues >= 0):
        # every entry; strictly proper <=> characteristic (all > 0): of the fixed rows gaussian
        # only, each order-k entry being deliberately blind off its band; gaussian's order-0
        # eigenvalue is positive too (universal)
        self.assertGreaterEqual(float(self.lam[:, 1:].min()), -1e-12)
        self.assertGreater(float(self.lam[0, 1:].min()), 0.0)  # characteristic
        self.assertGreater(float(self.lam[0].min()), 0.0)  # universal
        for k in range(1, self.n + 1):
            off_band = np.delete(self.lam[k], k)
            self.assertAlmostEqual(float(np.abs(off_band).max()), 0.0, places=12, msg=f"k={k}")

    def test_alpha_row_spectrum_by_enumeration(self):
        # the alpha row, sum_k alpha_k R_k, has Walsh eigenvalue alpha_k / C(n, k) at order k and
        # zero at order 0: proper for any nonnegative weights (a zero weight switches its order
        # off, blind there like the order row) and characteristic (strictly proper) exactly when
        # every weight is positive; its value at distance 0 is the weights' sum
        n = self.n
        binom = np.array([math.comb(n, k) for k in range(1, n + 1)], dtype=float)
        alpha = torch.tensor([0.4, 0.0, 0.16, 0.02, 0.07, 0.002, 0.03, 0.01], dtype=torch.float64)
        row = (alpha @ kernel_profiles(n)[1:]).numpy()
        self.assertAlmostEqual(float(row[0]), float(alpha.sum()), places=12)
        lam = self.spectrum(row)
        self.assertAlmostEqual(float(lam[0]), 0.0, places=12)  # no order-0 component
        np.testing.assert_allclose(lam[1:], alpha.numpy() / binom, rtol=1e-10, atol=1e-14)
        self.assertAlmostEqual(float(lam[2]), 0.0, places=14)  # order 2 switched off
        self.assertGreater(float(lam[1:][alpha.numpy() > 0].min()), 0.0)
        self.assertAlmostEqual(float(uniform_kernel_mean(torch.as_tensor(row))), 0.0, places=12)
        flat = (torch.ones(n, dtype=torch.float64) @ kernel_profiles(n)[1:]).numpy()
        lam_flat = self.spectrum(flat)
        np.testing.assert_allclose(lam_flat[1:], 1.0 / binom, rtol=1e-10, atol=1e-14)
        self.assertGreater(float(lam_flat[1:].min()), 0.0)

    def test_uniform_kernel_mean_is_the_order0_eigenvalue(self):
        got = uniform_kernel_mean(kernel_profiles(self.n))
        self.assertEqual(tuple(got.shape), (self.n + 1,))
        np.testing.assert_allclose(got.numpy(), self.lam[:, 0], atol=1e-14)
        single = uniform_kernel_mean(kernel_profiles(self.n)[0])
        self.assertEqual(single.ndim, 0)
        self.assertAlmostEqual(float(single), float(self.lam[0, 0]), places=14)
        self.assertAlmostEqual(
            float(single), ((1 + math.exp(-1 / math.sqrt(self.n))) / 2) ** self.n, places=14
        )
        for bad in (torch.ones((5, 1, 2)), torch.ones(1), torch.tensor(1.0)):
            with self.assertRaisesRegex(ValueError, "profiles"):
                uniform_kernel_mean(bad)
        # a table that is not a tensor is refused by name, as by `kernel_spectrum`
        for bad, kind in (([1.0, 0.5, 0.25], "list"), (kernel_profiles(self.n).numpy(), "ndarray")):
            with self.assertRaisesRegex(TypeError, f"profiles must be a torch.Tensor, got {kind}"):
                uniform_kernel_mean(bad)
        # in an integer dtype the distance law would be truncated to zeros, and the mean with it
        with self.assertRaisesRegex(ValueError, "profiles must have a floating dtype, got torch.int64"):
            uniform_kernel_mean(torch.ones(3, self.n + 1, dtype=torch.long))

    def test_kernel_spectrum_is_the_eigendecomposition_of_the_kernel_matrix(self):
        # The matrix of a kernel over all 2^n configurations has the eigenvalue 2^n lambda_j
        # once for each of the C(n, j) parities of order j, and the parities are its
        # eigenvectors. A profile drawn at random has no structure that could hide an error
        n, count = self.n, 1 << self.n
        generator = torch.Generator().manual_seed(0)
        profile = torch.randn(n + 1, dtype=torch.float64, generator=generator)
        spectrum = kernel_spectrum(profile)
        self.assertEqual((n + 1,), tuple(spectrum.shape))
        matrix = profile[torch.as_tensor(self.dh, dtype=torch.long)]  # (2^n, 2^n)
        with self.subTest("Eigenvalues, with their multiplicities"):
            multiplicities = torch.tensor([math.comb(n, j) for j in range(n + 1)])
            expected = torch.repeat_interleave(count * spectrum, multiplicities).sort().values
            torch.testing.assert_close(torch.linalg.eigvalsh(matrix), expected, rtol=0, atol=1e-10)
        with self.subTest("Eigenvectors: every parity, with the eigenvalue of its order"):
            chi = torch.as_tensor(self.chi)  # (2^n, 2^n): row S is the parity of the subset S
            orders = torch.as_tensor(self.orders)
            expected = count * spectrum[orders, None] * chi
            torch.testing.assert_close(chi @ matrix, expected, rtol=0, atol=1e-10)

    def test_kernel_spectrum_of_the_battery(self):
        n = self.n
        table = kernel_profiles(n)
        spectrum = kernel_spectrum(table)
        self.assertEqual((n + 1, n + 1), tuple(spectrum.shape))  # row: kernel, column: order
        np.testing.assert_allclose(spectrum.numpy(), self.lam, atol=1e-14)  # by enumeration
        torch.testing.assert_close(spectrum[:, 0], uniform_kernel_mean(table), rtol=0, atol=1e-15)
        with self.subTest("Closed forms at a dimension that cannot be enumerated"):
            dim = 48
            table = kernel_profiles(dim)
            spectrum = kernel_spectrum(table)
            binomials = torch.tensor([math.comb(dim, k) for k in range(dim + 1)], dtype=torch.float64)
            # an order-k kernel is a single band: 1 / C(dim, k) at order k and nothing elsewhere
            torch.testing.assert_close(spectrum[1:], torch.diag(1 / binomials)[1:], rtol=0, atol=1e-13)
            # the Gaussian kernel decays geometrically, until rounding takes over
            a = math.exp(-1 / math.sqrt(dim))
            orders = torch.arange(10, dtype=torch.float64)
            gaussian = ((1 + a) / 2) ** dim * ((1 - a) / (1 + a)) ** orders
            torch.testing.assert_close(spectrum[0, :10], gaussian, rtol=1e-6, atol=0)
            # kernel weights: alpha_k / C(dim, k) at order k, and no order-0 component
            alpha = torch.rand(dim, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
            weighted = kernel_spectrum(alpha @ table[1:])
            torch.testing.assert_close(weighted[1:], alpha / binomials[1:], rtol=0, atol=1e-13)
            self.assertAlmostEqual(float(weighted[0]), 0.0, places=13)
        with self.subTest("A kernel that is no kernel shows a negative eigenvalue"):
            improper = kernel_spectrum(-kernel_profiles(16)[2])
            self.assertAlmostEqual(float(improper.min()), -1 / math.comb(16, 2), places=14)
        with self.subTest("The result has the dtype of the profiles"):
            single = kernel_spectrum(kernel_profiles(n, dtype=torch.float32))
            self.assertEqual(torch.float32, single.dtype)
            np.testing.assert_allclose(single.numpy(), self.lam, atol=1e-7)
        with self.subTest("Validation"):
            with self.assertRaisesRegex(TypeError, "profiles must be a torch.Tensor, got list"):
                kernel_spectrum([1.0, 0.5, 0.25])
            for bad in (torch.ones(5, dtype=torch.long), torch.tensor(1.0), torch.ones(3, 1)):
                with self.assertRaisesRegex(ValueError, "profiles must be a floating tensor of shape"):
                    kernel_spectrum(bad)


class TestExactTables(unittest.TestCase):
    """The binary64 tables' contract, pinned with exact rational arithmetic."""

    def test_binary64_table_spectrum_within_profile_error_of_single_band(self):
        # the shipped tables are NOT exactly single-band kernels in general: transformed
        # exactly, the central row at n = 200 has lambda_2 ~ -1.3e-48 and lambda_200 ~ 1.9e-46
        # against an intended band of 1/C(200, 100) = 1.1e-59, and at that degree no binary64
        # table is (the correctly rounded exact profile leaks ~2e-48 too). The contract is the
        # precision bound on the order rows of kernel_profiles: every entry within eps <= 2e-14 of
        # the exact rational, hence every eigenvalue within eps of the single band (lambda_j = 2^-n
        # sum_d f(d) K_d(j) with |K_d(j)| <= C(n, d)) and every score exact to 4 eps.
        for n, k in ((24, 12), (48, 24), (100, 50), (200, 100)):
            rows = exact_integer_rows(n, n)
            binom = [math.comb(n, d) for d in range(n + 1)]
            exact = [Fraction(rows[k][d], binom[k]) for d in range(n + 1)]
            table = kernel_profiles(n)[k]
            eps = max(abs(Fraction(float(v)) - e) for v, e in zip(table, exact, strict=True))
            self.assertLessEqual(eps, Fraction(2, 10**14), f"n={n} k={k}: eps={float(eps):.2e}")
            lam = [exact_eigenvalue(table, j, n, rows) for j in range(n + 1)]
            off_band = max(abs(v) for j, v in enumerate(lam) if j != k)
            self.assertLessEqual(off_band, eps, f"n={n} k={k}")  # the leakage bound
            self.assertLessEqual(abs(lam[k] - Fraction(1, binom[k])), eps, f"n={n} k={k}")
            if (n, k) == (200, 100):
                self.assertLess(min(lam), 0)  # the represented table is not PSD ...
                self.assertGreater(
                    off_band, 1e10 * Fraction(1, binom[k])
                )  # ... leaks past its band
                rounded = [float(e) for e in exact]  # the best table binary64 admits
                self.assertLess(min(exact_eigenvalue(rounded, j, n, rows) for j in (2, 200)), 0)

    def test_on_band_eigenvalue_survives_past_the_certificate(self):
        # an upper bound on the off-band error says nothing about the realized on-band error,
        # and the two have different mechanisms: by reciprocity the on-band eigenvalue is the
        # table's inner product with its own exact profile under the Binomial(n, 1/2) distance
        # law, so relative entry errors move it only relatively (exact to ~1e-16 relative at
        # every surveyed degree), while the off-band eigenvalues carry the absolute entry
        # errors and overtake the band weight only past n ~ 100 at central degrees
        two52 = Fraction(1, 2**52)
        rel: dict[tuple[int, int], Fraction] = {}
        leak: dict[tuple[int, int], Fraction] = {}
        for n, k in ((24, 12), (48, 24), (64, 32), (100, 50), (200, 50), (200, 100), (200, 150)):
            rows = exact_integer_rows(n, n)
            binom = [math.comb(n, d) for d in range(n + 1)]
            exact = [Fraction(rows[k][d], binom[k]) for d in range(n + 1)]
            table = kernel_profiles(n)[k]
            lam_k = exact_eigenvalue(table, k, n, rows)
            rel[(n, k)] = abs(lam_k * binom[k] - 1)
            self.assertLessEqual(rel[(n, k)], two52, f"n={n} k={k}: {float(rel[(n, k)]):.2e}")
            weighted = sum(
                Fraction(binom[d], 2**n) * abs(Fraction(float(table[d])) - exact[d]) * abs(exact[d])
                for d in range(n + 1)
            )
            self.assertLessEqual(abs(lam_k - Fraction(1, binom[k])), weighted, f"n={n} k={k}")
            off = max(abs(exact_eigenvalue(table, j, n, rows)) for j in range(n + 1) if j != k)
            leak[(n, k)] = off * binom[k]  # largest off-band eigenvalue, in units of the band
        # A pinned value: the relative error of the on-band eigenvalue of the binary64 table at
        # n = 200, k = 100, as the exact rational arithmetic of this test gave it. It depends
        # on the rounding of every entry of the row, so it moves if the recurrence of
        # kernel_profiles is evaluated in another order; the contract is the bound above
        self.assertAlmostEqual(float(rel[(200, 100)]) / 1.046e-16, 1.0, places=2)
        self.assertGreater(math.comb(100, 50), 5e13)  # past the certificate's threshold ...
        self.assertLess(leak[(100, 50)], Fraction(5, 100))  # ... yet the band still dominates
        self.assertGreater(leak[(100, 50)], Fraction(1, 100))
        self.assertGreater(leak[(200, 50)], 1e7)  # the crossover lies between n = 100 and 200
        self.assertGreater(leak[(200, 100)], 1e13)
        self.assertLess(leak[(24, 12)], 1e-13)

    def test_dyadic_profiles_are_exactly_single_band(self):
        # a profile whose exact values are dyadic rationals is stored exactly, and its exact
        # Walsh transform is then exactly the single band: order n (the alternating +-1 row) at
        # every n, and orders 1 / n-1 (entries in multiples of 1/n) when n is a power of two
        for n, k in ((8, 1), (8, 7), (8, 8), (16, 1), (16, 15), (5, 5), (12, 12), (2, 1)):
            rows = exact_integer_rows(n, n)
            binom = math.comb(n, k)
            table = kernel_profiles(n)[k]
            self.assertEqual(
                [Fraction(float(v)) for v in table],
                [Fraction(rows[k][d], binom) for d in range(n + 1)],
                f"n={n} k={k}: table is not the exact profile",
            )
            lam = [exact_eigenvalue(table, j, n, rows) for j in range(n + 1)]
            self.assertEqual([v for j, v in enumerate(lam) if j != k], [0] * n, f"n={n} k={k}")
            self.assertEqual(lam[k], Fraction(1, binom), f"n={n} k={k}")
        # a non-dyadic neighbour is not exact, even at tiny n: order 1 at n = 12
        rows = exact_integer_rows(12, 12)
        table = kernel_profiles(12)[1]
        self.assertNotEqual(Fraction(float(table[1])), Fraction(rows[1][1], 12))
        self.assertLess(min(exact_eigenvalue(table, j, 12, rows) for j in range(13)), 0)
        # the central degree is exact at n = 2 only: R_{n/2}(2) = -1/(n - 1) for even n and
        # R_{(n-1)/2}(1) = 1/n for odd n are non-dyadic rationals once n >= 3
        for n in range(3, 65):
            k = n // 2
            rows = exact_integer_rows(n, k)
            d, expected = (2, Fraction(-1, n - 1)) if n % 2 == 0 else (1, Fraction(1, n))
            self.assertEqual(Fraction(rows[k][d], math.comb(n, k)), expected, f"n={n}")
            self.assertNotEqual(Fraction(float(expected)), expected, f"n={n}: dyadic?")
            self.assertNotEqual(Fraction(float(kernel_profiles(n)[k][d])), expected, f"n={n}")

    def test_gaussian_table_spectrum_within_leakage(self):
        # the binary64 gaussian table is NOT positive semi-definite: transformed exactly, the
        # n = 24 table has lambda_22 = -1.28e-19 where the kernel has +1.42e-23. The table's
        # contract is the leakage bound |lambda~_j - lambda_j| <= L = 2^-n sum_d |delta_d|
        # C(n, d) <= u lambda_0 (delta_d the entry errors, u their largest relative size), so
        # scores are exact to 4 max|delta_d| and eigenvalues of either sign only past
        # j* = min{j : lambda_j < L}. 50-digit decimals for the kernel (Decimal's exp and
        # sqrt are correctly rounded).
        getcontext().prec = 50
        j_star_seen: dict[int, int] = {}
        for n in (8, 16, 24, 48, 100, 200):
            rows = exact_integer_rows(n, n)
            table = kernel_profiles(n)[0]
            sig = Decimal(n).sqrt()
            exact_f = [(-Decimal(d) / sig).exp() for d in range(n + 1)]
            delta = [abs(Decimal(float(table[d])) - f) for d, f in enumerate(exact_f)]
            u = max(dl / f for dl, f in zip(delta, exact_f, strict=True))
            self.assertLessEqual(max(delta), Decimal("1.1e-16"), f"n={n}")
            self.assertLessEqual(u, (sig + 4) * Decimal(2) ** -52, f"n={n}")  # argument rounding
            a = (-1 / sig).exp()
            lam0, rho = ((1 + a) / 2) ** n, (1 - a) / (1 + a)  # rho = tanh(1 / (2 sigma))
            leak = sum(dl * math.comb(n, d) for d, dl in enumerate(delta)) / Decimal(2) ** n
            self.assertLessEqual(leak, u * lam0, f"n={n}")
            j_star = next((j for j in range(n + 1) if lam0 * rho**j < leak), n + 1)
            j_star_seen[n] = j_star
            lam = [exact_eigenvalue(table, j, n, rows) for j in range(n + 1)]
            for j, v in enumerate(lam):
                dec = Decimal(v.numerator) / Decimal(v.denominator)
                self.assertLessEqual(abs(dec - lam0 * rho**j), leak, f"n={n} j={j}")
                if v < 0:
                    self.assertGreaterEqual(j, j_star, f"n={n}: negative eigenvalue below j*")
            if n <= 16:
                self.assertEqual(j_star, n + 1)  # every kernel eigenvalue clears the leakage
                self.assertGreater(min(lam), Fraction(0))  # ... so the table is exactly PSD
            if n == 24:
                self.assertLess(lam[22], Fraction(0))
                # A pinned value, the -1.28e-19 of the comment at the head of this test: the
                # order-22 eigenvalue of the binary64 table at n = 24, as the exact rational
                # transform of this test gave it. It moves only if torch.exp rounds an entry
                # of the table in another way; the contract is the leakage bound above
                self.assertAlmostEqual(float(lam[22]) / -1.2805e-19, 1.0, places=3)
                self.assertGreater(lam0 * rho**22, 0)  # the kernel's eigenvalue is positive
                dec22 = Decimal(lam[22].numerator) / Decimal(lam[22].denominator)
                self.assertGreaterEqual(dec22, -4 * max(delta))  # inside the score tolerance
        # Pinned values: the first orders j* at which the Gaussian kernel's eigenvalue falls
        # below the leakage of the binary64 table, as the loop above computed them: 16 at
        # n = 24, 14 at n = 48, 11 at n = 200. They move only with the rounding of the table
        self.assertEqual((j_star_seen[24], j_star_seen[48], j_star_seen[200]), (16, 14, 11))


class TestKravchukSums(unittest.TestCase):
    """The differentiable sweep: the tables at integer distances, a smooth extension between."""

    def setUp(self):
        torch.manual_seed(0)

    def test_sums_match_the_table_and_their_gradient(self):
        # at integer distances the differentiable sweep reproduces every table row (the
        # reflected rows through cos(pi d)), and its hand-written backward matches finite
        # differences at real distances, reflected rows included (odd and even n)
        for n in (1, 2, 3, 8, 9, 24):
            d_int = torch.arange(n + 1, dtype=torch.float64)
            sums = torch.stack([KravchukSums.apply(d_int[i : i + 1], n) for i in range(n + 1)], 1)
            torch.testing.assert_close(sums[1:], kernel_profiles(n)[1:], rtol=0, atol=1e-14)
            np.testing.assert_array_equal(sums[0].numpy(), 1.0)  # R_0 = 1
        for n in (8, 9):
            d = (torch.rand(15, dtype=torch.float64) * n).requires_grad_()
            self.assertTrue(
                torch.autograd.gradcheck(
                    lambda t, n=n: KravchukSums.apply(t, n),
                    (d,),
                    eps=1e-6,
                    atol=1e-6,
                    rtol=1e-4,
                )
            )

    def test_backward_is_autograd_through_the_unrolled_recurrence(self):
        # for an arbitrary upstream gradient the hand-written backward equals autograd run
        # through the same rows written out in plain tensor operations (the swept recurrence
        # and the cos(pi d) reflections) to rounding, sharper than the finite-difference
        # gradcheck above; both parities of n, and the partition of the row indices into swept
        # and reflected rows enumerated alongside
        def unrolled(d: torch.Tensor, n: int) -> torch.Tensor:
            half = n // 2
            rows = [torch.ones_like(d)]
            if half >= 1:
                rows.append((n - 2 * d) / n)
            for k in range(1, half):
                rows.append(((n - 2 * d) * rows[k] - k * rows[k - 1]) / (n - k))
            twist = torch.cos(math.pi * d)
            sums = torch.zeros(n + 1, dtype=torch.float64)
            for j, row in enumerate(rows):
                sums[j] = row.sum()
                if n - j > half:  # the reflection of every swept row above the middle
                    sums[n - j] = (twist * row).sum()
            return sums

        for n in (1, 2, 8, 9, 24, 25):
            half = n // 2
            written = list(range(half + 1)) + [n - j for j in range(half + 1) if n - j > half]
            self.assertEqual(sorted(written), list(range(n + 1)), n)  # every row exactly once
            d = torch.rand(97, dtype=torch.float64) * n
            g = torch.randn(n + 1, dtype=torch.float64)
            hand, plain = d.clone().requires_grad_(), d.clone().requires_grad_()
            (KravchukSums.apply(hand, n) @ g).backward()
            (unrolled(plain, n) @ g).backward()
            torch.testing.assert_close(hand.grad, plain.grad, rtol=0, atol=1e-13, msg=f"n={n}")

    def test_sums_over_the_last_axis_of_any_shape(self):
        # a (..., E) input sums over its last axis: the (n + 1, ...) result and its gradient
        # agree with the 1-D sweep row by row
        n = 9
        d = torch.rand(3, 4, 11, dtype=torch.float64) * n
        g = torch.randn(n + 1, 3, 4, dtype=torch.float64)
        batched = d.clone().requires_grad_()
        sums = KravchukSums.apply(batched, n)
        self.assertEqual((n + 1, 3, 4), tuple(sums.shape))
        (sums * g).sum().backward()
        for i in range(3):
            for j in range(4):
                single = d[i, j].clone().requires_grad_()
                values = KravchukSums.apply(single, n)
                torch.testing.assert_close(sums[:, i, j], values, rtol=0, atol=1e-13)
                (values @ g[:, i, j]).backward()
                torch.testing.assert_close(batched.grad[i, j], single.grad, rtol=0, atol=1e-13)

    def test_float32_gradient_of_reflected_rows_at_integer_distances(self):
        # the reflection's derivative cos(pi d) R'_k - pi sin(pi d) R_k must lose its sine term
        # exactly at integer d in every dtype: a float32 sin(pi * d) is off by ~3e-7 d, which at
        # n = 4800 turned the gradient of row n - 1 (exactly (-1)^d (-2 / n)) into a value of the
        # wrong sign and five times the magnitude; the angle is reduced to the nearest integer
        # first, so the sine is exactly zero there
        n = 4800
        d = torch.tensor([4704.0, 17.0, 0.0, n], dtype=torch.float32, requires_grad=True)
        sums = KravchukSums.apply(d, n)
        (sums[n - 1]).backward()
        expected = (-1.0) ** d.detach() * (-2.0 / n)
        torch.testing.assert_close(d.grad, expected, rtol=1e-6, atol=1e-9)
        d.grad = None
        KravchukSums.apply(d, n)[n].backward()  # the parity row: derivative exactly 0
        torch.testing.assert_close(d.grad, torch.zeros(4), rtol=0, atol=0)
        with self.subTest("Real distances keep the smooth extension and its gradient"):
            real = (torch.rand(9, dtype=torch.float64) * 9).requires_grad_()
            self.assertTrue(torch.autograd.gradcheck(lambda t: KravchukSums.apply(t, 9), (real,), eps=1e-6, atol=1e-6))
            unrolled = torch.cos(math.pi * real.detach()) * (9 - 2 * real.detach()) / 9  # row 8 = reflection of row 1
            torch.testing.assert_close(KravchukSums.apply(real, 9)[8], unrolled.sum(), rtol=1e-13, atol=1e-13)

    def test_kernel_means(self):
        # entry k is the mean order-k kernel over the last axis, entry 0 the Gaussian mean or
        # the alpha combination of the order means; at integer distances both read off the table
        n = 6
        table = kernel_profiles(n)
        distances = torch.tensor([[0.0, 2.0, 5.0], [6.0, 1.0, 1.0]], dtype=torch.float64)
        means = kernel_means(distances, n)
        self.assertEqual((n + 1, 2), tuple(means.shape))
        torch.testing.assert_close(means, table[:, distances.long()].mean(-1), rtol=0, atol=1e-14)
        alpha = torch.tensor([0.5, 0.0, 0.2, 0.1, 0.1, 0.1], dtype=torch.float64)
        weighted = kernel_means(distances, n, alpha)
        torch.testing.assert_close(weighted[1:], means[1:], rtol=0, atol=0)
        torch.testing.assert_close(weighted[0], alpha @ means[1:])
        with self.subTest("A real distance gives a smooth extension with a gradient"):
            d = (torch.rand(7, dtype=torch.float64) * n).requires_grad_()
            self.assertTrue(torch.autograd.gradcheck(lambda t: kernel_means(t, n, alpha), (d,), eps=1e-6, atol=1e-6))
        with self.subTest("Kernel weights are validated"):
            for bad in (torch.ones(5), torch.ones(2, 6), -torch.ones(6), torch.zeros(6), torch.full((6,), math.inf)):
                with self.assertRaisesRegex(ValueError, "alpha"):
                    kernel_means(distances, n, bad)
            with self.assertRaisesRegex(ValueError, "alpha"):
                kernel_means(distances, n, [1.0] * 6)

    def test_integer_distances_are_refused(self):
        # The sums are written in the dtype of the distances, so integer distances used to
        # truncate every sum toward zero. At four spins and the distances 0, 1, 2 the order
        # kernels are R_1 = (1, 1/2, 0), R_2 = (1, 0, -1/3), R_3 = (1, -1/2, 0) and
        # R_4 = (1, -1, 1): the order-1 sum 3/2 became 1, and its mean 1/3 in place of 1/2
        n = 4
        means = kernel_means(torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64), n)
        gaussian = (1 + math.exp(-1 / 2) + math.exp(-1)) / 3
        expected = torch.tensor([gaussian, 1 / 2, 2 / 9, 1 / 6, 1 / 3], dtype=torch.float64)
        torch.testing.assert_close(means, expected, rtol=0, atol=1e-15)
        for integers in (torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2], dtype=torch.int8),
                         torch.tensor([False, True, True])):
            with self.subTest(dtype=integers.dtype):
                dtype = str(integers.dtype).replace(".", r"\.")
                with self.assertRaisesRegex(ValueError, f"distances must have a floating dtype, got {dtype}"):
                    kernel_means(integers, n)
                with self.assertRaisesRegex(ValueError, f"d must have a floating dtype, got {dtype}"):
                    KravchukSums.apply(integers, n)
        with self.subTest("Other layouts that have no mean"):
            with self.assertRaisesRegex(TypeError, "distances must be a torch.Tensor, got list"):
                kernel_means([0.0, 1.0, 2.0], n)
            with self.assertRaisesRegex(ValueError, "without dimensions"):
                kernel_means(torch.tensor(1.0), n)
            with self.assertRaisesRegex(ValueError, "at least one distance"):
                kernel_means(torch.zeros(2, 0), n)
            with self.assertRaisesRegex(ValueError, "^dim must be >= 1"):
                kernel_means(torch.tensor([0.0, 1.0]), 0)

    def test_validate_alpha(self):
        validate_alpha(torch.tensor([0.5, 0.0, 0.5]))
        validate_alpha(torch.tensor([0.5, 0.0, 0.5]), 3)
        refused = (torch.ones(2), torch.ones(1, 3), -torch.ones(3), torch.zeros(3),
                   torch.tensor([1.0, math.nan, 1.0]), [1.0, 1.0, 1.0])
        for bad in refused:
            with self.assertRaisesRegex(ValueError, "^alpha must"):
                validate_alpha(bad, 3)
        with self.assertRaisesRegex(ValueError, "at least one weight"):
            validate_alpha(torch.ones(0))
        # the name it had while it was private is gone: every importer uses the public one
        self.assertFalse(hasattr(kernels, "_validate_alpha"))


def pairwise_mmd(spins: torch.Tensor, reference: torch.Tensor, profile: torch.Tensor) -> float:
    """The unbiased estimate of the squared MMD between spins and a reference under one kernel,
    written out pair by pair with the kernel read off its profile."""
    n = spins.shape[1]

    def kernel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(profile[round((n - float(a @ b)) / 2)])

    def within(rows: torch.Tensor) -> float:
        pairs = [kernel(a, b) for i, a in enumerate(rows) for j, b in enumerate(rows) if i != j]
        return sum(pairs) / len(pairs)

    cross = sum(kernel(a, b) for a in spins for b in reference)
    return within(spins) + within(reference) - 2 * cross / (len(spins) * len(reference))


class TestSquaredMMD(unittest.TestCase):
    """The unbiased estimate of the squared MMD: the formula on three mean kernel values, and
    its evaluation between samples at real distances."""

    def setUp(self):
        self.generator = torch.Generator().manual_seed(0)

    def spins(self, *shape: int) -> torch.Tensor:
        return 2.0 * torch.randint(0, 2, shape, generator=self.generator).double() - 1

    def soft(self, *shape: int) -> torch.Tensor:
        return torch.tanh(torch.randn(shape, dtype=torch.float64, generator=self.generator))

    def test_unbiased_mmd_is_the_formula(self):
        within_x = torch.tensor([[0.5, 0.25], [1.0, 0.0]])
        within_y = torch.tensor([0.75, 0.5])
        cross = torch.tensor(0.125)
        # within_x + within_y - 2 * cross, in the broadcast shape of the three
        self.assertEqual(unbiased_mmd(within_x, within_y, cross).tolist(), [[1.0, 0.5], [1.5, 0.25]])
        with self.subTest("A distribution in closed form: the uniform one"):
            # its mean kernel value is lambda_0 within itself and across to any sample, which
            # leaves the sample's own mean minus lambda_0
            lambda_0 = uniform_kernel_mean(kernel_profiles(6))  # (7,)
            within = torch.rand(4, 7, dtype=torch.float64, generator=self.generator)
            torch.testing.assert_close(unbiased_mmd(within, lambda_0, lambda_0), within - lambda_0)

    def test_squared_mmd_pair_by_pair(self):
        # One estimate per batch element and per kernel. On spins every one is the estimate
        # written out pair by pair, with the kernel read off the profile table
        n = 5
        table = kernel_profiles(n)
        spins, shared, per_set = self.spins(2, 3, 6, n), self.spins(4, n), self.spins(2, 3, 4, n)
        for name, reference in (("one reference sample for all", shared), ("one per set", per_set)):
            with self.subTest(name):
                estimates = squared_mmd(spins, reference)
                self.assertEqual((2, 3, n + 1), tuple(estimates.shape))
                for b in range(2):
                    for c in range(3):
                        rows = reference if reference.ndim == 2 else reference[b, c]
                        expected = [pairwise_mmd(spins[b, c], rows, profile) for profile in table]
                        torch.testing.assert_close(
                            estimates[b, c], torch.tensor(expected, dtype=torch.float64), rtol=0, atol=1e-13
                        )
        with self.subTest("Kernel weights put their combination of the order kernels at entry 0"):
            alpha = torch.rand(n, dtype=torch.float64, generator=self.generator)
            plain, weighted = squared_mmd(spins, per_set), squared_mmd(spins, per_set, alpha)
            torch.testing.assert_close(weighted[..., 1:], plain[..., 1:], rtol=0, atol=0)
            torch.testing.assert_close(weighted[..., 0], plain[..., 1:] @ alpha)
        with self.subTest("Unbatched samples give one row of estimates"):
            self.assertEqual((n + 1,), tuple(squared_mmd(spins[0, 0], shared).shape))

    def test_blocks_are_batch_elements(self):
        # Nothing is averaged over the leading dimensions: rows cut into blocks along a new
        # dimension give one estimate per block, that of a call on the block alone
        n = 4
        spins, reference = self.soft(12, n), self.spins(12, n)
        per_block = squared_mmd(spins.unflatten(0, (-1, 4)), reference.unflatten(0, (-1, 4)))
        self.assertEqual((3, n + 1), tuple(per_block.shape))
        for b in range(3):
            rows = slice(4 * b, 4 * b + 4)
            torch.testing.assert_close(per_block[b], squared_mmd(spins[rows], reference[rows]))

    def test_leave_one_out_is_the_estimate_without_each_sample(self):
        n = 4
        spins, alpha = self.soft(2, 6, n), torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)
        for reference in (self.soft(5, n), self.soft(2, 5, n)):
            for weights in (None, alpha):
                with self.subTest(reference=tuple(reference.shape), alpha=weights is not None):
                    values = squared_mmd_leave_one_out(spins, reference, weights)
                    self.assertEqual((2, 6, n + 1), tuple(values.shape))
                    for m in range(6):
                        others = spins[:, [k for k in range(6) if k != m]]
                        torch.testing.assert_close(values[:, m], squared_mmd(others, reference, weights))

    def test_gradients_reach_both_arguments(self):
        # on soft spins the estimates are smooth in the samples and in the reference
        spins, reference = self.soft(4, 3).requires_grad_(), self.soft(3, 3).requires_grad_()
        alpha = torch.tensor([0.5, 0.2, 0.3], dtype=torch.float64)
        for function in (squared_mmd, squared_mmd_leave_one_out):
            for weights in (None, alpha):
                with self.subTest(function=function.__name__, alpha=weights is not None):
                    self.assertTrue(torch.autograd.gradcheck(
                        lambda a, b: function(a, b, weights), (spins, reference), eps=1e-6, atol=1e-6
                    ))

    def test_two_dtypes_are_scored_in_the_wider_one(self):
        spins, reference = self.spins(2, 6, 4), self.soft(5, 4)
        alpha = torch.tensor([0.4, 0.3, 0.2, 0.1])  # float32
        for function in (squared_mmd, squared_mmd_leave_one_out):
            with self.subTest(function=function.__name__):
                mixed = function(spins.float(), reference, alpha)
                self.assertEqual(torch.float64, mixed.dtype)
                torch.testing.assert_close(mixed, function(spins, reference, alpha.double()))


if __name__ == "__main__":
    unittest.main()
