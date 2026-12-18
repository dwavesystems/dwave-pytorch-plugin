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

import torch

from dwave.plugins.torch.kernels import kernel_profiles, kernel_spectrum, squared_mmd
from dwave.plugins.torch.nn.functional import _PAIRS_PER_THREAD, _SERIAL_ELEMENTS, _batch_sizes
from dwave.plugins.torch.nn.functional import gumbel_spins
from dwave.plugins.torch.nn.functional import maximum_mean_discrepancy_loss as mmd_loss
from dwave.plugins.torch.nn.functional import straight_through_spins
from tests.helper_functions import randspins


def table_mmd(spins: torch.Tensor, reference: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """The per-profile MMD estimate of spins by table lookup at the Hamming distances."""
    n = spins.shape[1]

    def hamming(a, b):
        return ((n - a @ b.T) / 2).long()

    values = []
    for profile in table:
        within = profile[hamming(spins, spins)]
        within_reference = profile[hamming(reference, reference)]
        cross = profile[hamming(spins, reference)]
        m, r = spins.shape[0], reference.shape[0]
        values.append(
            (within.sum() - within.trace()) / (m * (m - 1))
            + (within_reference.sum() - within_reference.trace()) / (r * (r - 1))
            - 2 * cross.mean()
        )
    return torch.stack(values)


class TestMaximumMeanDiscrepancyLoss(unittest.TestCase):
    def test_spins_match_the_profile_table(self):
        # One estimate per profile: [0] the Gaussian kernel exp(-d / sqrt(n)), [k] the order-k
        # kernel; on spins every entry is the plain U-statistic read off the profile table, for
        # any two numbers of rows
        spins, reference = randspins(9, 7, seed=1).double(), randspins(5, 7, seed=2).double()
        loss = mmd_loss(spins, reference)
        self.assertEqual((8,), tuple(loss.shape))
        expected = table_mmd(spins, reference, kernel_profiles(7))
        torch.testing.assert_close(loss, expected, rtol=0, atol=1e-12)
        with self.subTest("Symmetric in its arguments"):
            torch.testing.assert_close(mmd_loss(reference, spins), loss, rtol=0, atol=1e-12)
        with self.subTest("A point mass against its copy scores zero at every profile"):
            # (A copy of spread-out rows does not: the unbiased estimate's cross term includes
            # the pairs of a row with its copy, which the within terms exclude.)
            ones = torch.ones(4, 7, dtype=torch.float64)
            zeros = torch.zeros(8, dtype=torch.float64)
            torch.testing.assert_close(mmd_loss(ones, ones.clone()), zeros)

    def test_hand_computed(self):
        # Two spins: the order-1 kernel is the mean spin agreement s_i . s_j / 2, the order-2
        # kernel the product agreement s_1 s_2 s_1' s_2'
        spins = torch.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0]])
        reference = torch.tensor([[1.0, 1.0], [-1.0, 1.0]])
        order1 = lambda a, b: (a @ b.T) / 2
        order2 = lambda a, b: (a.prod(1)[:, None] * b.prod(1)[None, :])
        gaussian = lambda a, b: torch.exp(-((2 - a @ b.T) / 2) / math.sqrt(2))

        def estimate(kernel):
            within, within_reference = kernel(spins, spins), kernel(reference, reference)
            return ((within.sum() - within.trace()) / 6
                    + (within_reference.sum() - within_reference.trace()) / 2
                    - 2 * kernel(spins, reference).mean())

        loss = mmd_loss(spins, reference)
        torch.testing.assert_close(loss[1:], torch.stack([estimate(order1), estimate(order2)]))
        torch.testing.assert_close(loss[0], estimate(gaussian))

    def test_kernel_weights_and_blocks(self):
        spins, reference = randspins(8, 6, seed=3).double(), randspins(8, 6, seed=4).double()
        loss = mmd_loss(spins, reference)
        with self.subTest("The alpha row is the weighted sum of the order entries"):
            alpha = torch.rand(6, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
            weighted = mmd_loss(spins, reference, alpha=alpha)
            torch.testing.assert_close(weighted[1:], loss[1:], rtol=0, atol=0)
            torch.testing.assert_close(weighted[0], alpha @ loss[1:])
        with self.subTest("Blocks are scored block against block and averaged"):
            blocked = mmd_loss(spins, reference, block_size=4)
            halves = [mmd_loss(spins[:4], reference[:4]), mmd_loss(spins[4:], reference[4:])]
            torch.testing.assert_close(blocked, torch.stack(halves).mean(0))
            torch.testing.assert_close(mmd_loss(spins, reference, block_size=8), loss)
        with self.subTest("The estimates behind the loss: one per block, with their spread"):
            # the recipe of the docstring for the standard error of the loss: the blocks one
            # by one through the loss itself, so that every block is checked
            def per_block(spins, reference, block_size, alpha=None):
                return torch.stack([
                    mmd_loss(s, r, alpha=alpha)
                    for s, r in zip(spins.split(block_size), reference.split(block_size))
                ])

            estimates = per_block(spins, reference, 4)
            self.assertEqual((2, 7), tuple(estimates.shape))
            torch.testing.assert_close(estimates.mean(0), blocked, rtol=0, atol=1e-15)
            standard_error = estimates.std(0) / math.sqrt(len(estimates))
            self.assertEqual((7,), tuple(standard_error.shape))
            self.assertTrue(bool(standard_error.isfinite().all() and standard_error[0] > 0))
            # `squared_mmd` gives the same estimates for blocks as a leading dimension ...
            unchecked = squared_mmd(spins.unflatten(0, (-1, 4)), reference.unflatten(0, (-1, 4)))
            torch.testing.assert_close(unchecked, estimates, rtol=0, atol=1e-15)
            # ... but it checks nothing: bits pass it, and the recipe refuses them
            bits = (reference + 1) / 2
            self.assertTrue(squared_mmd(spins.unflatten(0, (-1, 4)), bits.unflatten(0, (-1, 4)))
                            .isfinite().all())
            with self.assertRaisesRegex(ValueError, "reference must hold .* these are bits"):
                per_block(spins, bits, 4)
        with self.subTest("The options are keyword arguments"):
            # by position, kernel weights could be taken for a block size and the reverse
            with self.assertRaisesRegex(TypeError, "positional"):
                mmd_loss(spins, reference, alpha)

    def test_headline_is_a_weighted_sum_of_the_order_entries(self):
        # On spins the Gaussian headline is the sum of the order entries, each weighted by the
        # kernel's eigenvalue at its order times the number of parities of that order. The
        # weights fall with the order; the guide quotes those of the orders 1 to 4 of 9 spins
        dim = 9
        spins = randspins(40, dim, seed=20).double()
        reference = randspins(30, dim, seed=21).double()
        eigenvalues = kernel_spectrum(kernel_profiles(dim)[0])
        weights = torch.stack([eigenvalues[k] * math.comb(dim, k) for k in range(1, dim + 1)])
        loss = mmd_loss(spins, reference)
        torch.testing.assert_close(loss[0], weights @ loss[1:], rtol=0, atol=1e-14)
        self.assertEqual([0.38, 0.25, 0.10, 0.02], [round(w, 2) for w in weights[:4].tolist()])
        self.assertTrue(bool((weights[1:] < weights[:-1]).all()))

    def test_blocks_are_scored_in_bounded_batches(self):
        # The blocks are scored a few at a time, so that the work of one call stays in the
        # cache and the memory of the forward pass does not grow with the rows. However the
        # blocks are grouped, the loss is the mean of the estimates of the single blocks, up
        # to the rounding of the sums. The three cases are grouped in three ways on four
        # threads: batches for one thread, a batch aligned to the threads with a block left
        # over, and one block at a time
        generator = torch.Generator().manual_seed(9)
        for rows, dim, block_size in ((1024, 6, 64), (1280, 5, 256), (600, 4, 300)):
            raw = torch.randn(2, rows, dim, dtype=torch.float64, generator=generator)
            for name, (spins, reference) in (("spins", raw.sign()), ("soft spins", raw.tanh())):
                with self.subTest(name, rows=rows, block_size=block_size):
                    blocked = mmd_loss(spins, reference, block_size=block_size)
                    blocks = zip(spins.split(block_size), reference.split(block_size))
                    singly = torch.stack([mmd_loss(s, r) for s, r in blocks]).mean(0)
                    torch.testing.assert_close(blocked, singly, rtol=0, atol=1e-13)
                    shape = (-1, block_size)
                    together = squared_mmd(spins.unflatten(0, shape), reference.unflatten(0, shape))
                    torch.testing.assert_close(blocked, together.mean(0), rtol=0, atol=1e-13)

    def test_batch_sizes(self):
        # How the blocks are grouped. Every block is scored once. A batch of several blocks
        # stays within the budget of pair distances, and it is either small enough for one
        # thread or holds a whole number of blocks per thread and occupies every thread: only
        # then does a thread sum the rows that it wrote
        for threads in (1, 2, 3, 4, 8, 64):
            budget = min(threads, 4) * _PAIRS_PER_THREAD
            for num_blocks in (1, 2, 3, 5, 16, 64, 200):
                for block_size in (2, 64, 100, 128, 256, 300, 512, 1024, 2000):
                    sizes = _batch_sizes(num_blocks, block_size, threads)
                    case = f"{num_blocks} blocks of {block_size} on {threads} threads: {sizes}"
                    self.assertEqual(num_blocks, sum(sizes), case)
                    for size in sizes:
                        if size == 1:
                            continue
                        self.assertLessEqual(size * block_size**2, budget, case)
                        within = size * block_size * (block_size - 1)
                        serial = size * block_size**2 < _SERIAL_ELEMENTS
                        aligned = size % threads == 0 and within > (threads - 1) * _SERIAL_ELEMENTS
                        self.assertTrue(serial or aligned, case)
        with self.subTest("On four threads"):
            self.assertEqual([7, 7, 2], _batch_sizes(16, 64, 4))  # batches for one thread
            self.assertEqual([4, 4, 1, 1], _batch_sizes(10, 256, 4))  # aligned, then the rest
            self.assertEqual([1] * 6, _batch_sizes(6, 512, 4))  # large blocks: the loop
        with self.subTest("On one thread the budget alone bounds a batch"):
            self.assertEqual([16, 16, 8], _batch_sizes(40, 64, 1))

    def test_soft_spins_are_differentiable(self):
        # Soft spins give a smooth surrogate: finite values and gradients to both arguments,
        # which agree with finite differences; spins with autograd history get gradients too
        generator = torch.Generator().manual_seed(6)
        normal = torch.randn(8, 4, dtype=torch.float64, generator=generator)
        spins = torch.tanh(normal[:5]).requires_grad_()
        reference = torch.tanh(normal[5:]).requires_grad_()
        loss = mmd_loss(spins, reference)
        self.assertTrue(loss.requires_grad and loss.isfinite().all())
        self.assertTrue(torch.autograd.gradcheck(mmd_loss, (spins, reference), eps=1e-6, atol=1e-6))
        alpha = torch.tensor([0.1, 0.5, 0.0, 0.4], dtype=torch.float64)
        self.assertTrue(torch.autograd.gradcheck(
            lambda a, b: mmd_loss(a, b, alpha=alpha), (spins, reference), eps=1e-6, atol=1e-6
        ))
        exact = randspins(6, 4, seed=7).double().requires_grad_()
        mmd_loss(exact, randspins(6, 4, seed=8).double(), block_size=3)[0].backward()
        self.assertTrue(exact.grad.isfinite().all())

    def test_two_dtypes_are_scored_in_the_wider_one(self):
        # A sampler returns float32 spins, while data, and calibrated kernel weights, are often
        # float64: the loss computes in the wider dtype of its two arguments and the weights
        # follow
        spins = randspins(12, 5, seed=3).double()
        reference = torch.tanh(torch.linspace(-2.0, 2.0, 40, dtype=torch.float64).reshape(8, 5))
        alpha = torch.tensor([0.4, 0.3, 0.2, 0.1, 0.0], dtype=torch.float64)
        expected = mmd_loss(spins, reference, alpha=alpha)
        narrow = spins.float().requires_grad_()
        mixed = mmd_loss(narrow, reference, alpha=alpha)
        self.assertEqual(torch.float64, mixed.dtype)
        torch.testing.assert_close(mixed, expected)  # float32 holds spins exactly
        mixed[0].backward()
        self.assertEqual(torch.float32, narrow.grad.dtype)
        self.assertTrue(bool((narrow.grad != 0).any()))
        with self.subTest("The weights are cast to the spins, not the spins to the weights"):
            single = mmd_loss(spins.float(), reference.float(), alpha=alpha)
            self.assertEqual(torch.float32, single.dtype)
            torch.testing.assert_close(single.double(), expected, rtol=1e-4, atol=1e-5)

    def test_bits_are_refused(self):
        # Bits lie in [-1, 1] like soft spins, where a 0 reads as a spin halfway between -1 and
        # +1. The loss used to take them, and then scored two samples of one distribution as
        # far apart, without an error
        spins, other = randspins(40, 6, seed=1), randspins(40, 6, seed=2)
        bits = (other + 1) / 2
        cases = ((spins, bits, "reference"), (bits, spins, "spins"), (bits, bits, "spins"))
        for first, second, name in cases:
            with self.assertRaisesRegex(ValueError, f"{name} must hold .* these are bits"):
                mmd_loss(first, second)
        with self.subTest("Mapped to spins, they are scored"):
            torch.testing.assert_close(mmd_loss(spins, 2 * bits - 1), mmd_loss(spins, other))
        with self.subTest("Soft spins that hold a 0 or a 1 are not bits"):
            # all zero (an untrained encoder), all one, and a tanh output saturated at both ends
            for soft in (torch.zeros(40, 6), torch.ones(40, 6),
                         torch.tanh(torch.linspace(-30.0, 30.0, 240).reshape(40, 6))):
                self.assertTrue(mmd_loss(spins, soft).isfinite().all())

    def test_validation(self):
        spins = torch.tensor([[1.0, -1.0], [1.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "must each hold at least two rows"):
            mmd_loss(spins, spins[:1])
        with self.assertRaisesRegex(ValueError, "reference must have one column for each of the 2"):
            mmd_loss(spins, torch.ones(2, 3))
        with self.assertRaisesRegex(ValueError, "spins must have 2 dimensions"):
            mmd_loss(spins.unsqueeze(0), spins)
        for integers in (spins.long(), spins > 0):
            message = f"spins must have a floating dtype, got {integers.dtype}"
            with self.assertRaisesRegex(ValueError, message):
                mmd_loss(integers, spins)
        with self.assertRaisesRegex(TypeError, "reference must be a torch.Tensor, got list"):
            mmd_loss(spins, spins.tolist())
        with self.assertRaisesRegex(ValueError, "reference must hold finite values"):
            mmd_loss(spins, torch.tensor([[1.0, math.nan], [1.0, 1.0]]))
        with self.assertRaisesRegex(ValueError, r"reference must hold values in \[-1, 1\]"):
            mmd_loss(spins, 2 * spins)
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            mmd_loss(spins, torch.ones(4, 2), block_size=2)
        for bad in (1, 3, 0):
            with self.assertRaisesRegex(ValueError, "block_size"):
                mmd_loss(spins, spins, block_size=bad)
        with self.assertRaisesRegex(ValueError, "one weight per order"):
            mmd_loss(spins, spins, alpha=torch.ones(3))
        with self.assertRaisesRegex(ValueError, "positive"):
            mmd_loss(spins, spins, alpha=torch.zeros(2))


class TestGumbelSpins(unittest.TestCase):
    def test_shape_and_values(self):
        logits = torch.linspace(-2, 2, 24).reshape(4, 3, 2)
        spins = gumbel_spins(logits, num_samples=5)
        self.assertEqual((4, 5, 3, 2), tuple(spins.shape))
        self.assertTrue(torch.all(spins.abs() == 1))
        self.assertEqual((4, 1, 3, 2), tuple(gumbel_spins(logits).shape))

    def test_strong_logits_are_deterministic(self):
        # A logit of 20 is flipped by the Gumbel noise with probability sigmoid(-20), i.e. never
        logits = torch.tensor([[20.0, -20.0], [-20.0, 20.0]])
        spins = gumbel_spins(logits, num_samples=100)
        expected = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]).unsqueeze(1).expand(-1, 100, -1)
        torch.testing.assert_close(spins, expected)

    def test_straight_through_gradient(self):
        # At a high temperature the relaxation never saturates, so every logit receives a positive
        # gradient from every sample while the forward spins are still exactly ±1
        logits = torch.zeros(3, 4, requires_grad=True)
        spins = gumbel_spins(logits, num_samples=7, tau=100.0)
        self.assertTrue(torch.all(spins.abs() == 1))
        spins.sum().backward()
        self.assertTrue(torch.all(logits.grad > 0))

    def test_spins_are_exact_and_follow_the_logits(self):
        # P(s = +1) = sigmoid(logit) at any positive temperature, which only shapes the gradient
        torch.manual_seed(0)
        logits = torch.tensor([[-2.0, -0.5, 0.0, 1.0, 3.0]])
        probabilities = torch.sigmoid(logits[0]).double()
        draws = 100_000
        for dtype, tau in ((torch.float32, 1 / 7), (torch.float64, 1.0), (torch.float32, 3.0)):
            with self.subTest(dtype=dtype, tau=tau):
                spins = gumbel_spins(logits.to(dtype), num_samples=draws, tau=tau)
                self.assertEqual(dtype, spins.dtype)
                self.assertTrue(torch.all(spins.abs() == 1))  # not a rounding error away
                frequency = (spins > 0).double().mean((0, 1))
                standard_error = (probabilities * (1 - probabilities) / draws).sqrt()
                self.assertLess(((frequency - probabilities) / standard_error).abs().max().item(), 5.0)

    def test_validation(self):
        logits = torch.full((1, 2000), 5.0)
        # A negative temperature picks the smaller of the two perturbed logits, so it draws
        # every spin with the opposite probability, sigmoid(-logit), and raised no error
        for tau in (0.0, -1 / 7, math.nan, math.inf):
            with self.assertRaisesRegex(ValueError, "tau must be a finite positive temperature"):
                gumbel_spins(logits, tau=tau)
        for num_samples in (0, -1):
            with self.assertRaisesRegex(ValueError, "num_samples must be at least 1"):
                gumbel_spins(logits, num_samples=num_samples)
        with self.assertRaisesRegex(ValueError, "logits must be a floating tensor.*torch.int64"):
            gumbel_spins(torch.ones(2, 3, dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "logits must be a floating tensor"):
            gumbel_spins(torch.tensor(0.5))
        with self.assertRaisesRegex(TypeError, "logits must be a torch.Tensor, got list"):
            gumbel_spins([[0.0, 1.0]])
        # Logits that are not finite used to come out as NaN in the place of spins
        for bad in (math.nan, math.inf, -math.inf):
            with self.assertRaisesRegex(ValueError, "logits must be finite; 1 of 2 entries"):
                gumbel_spins(torch.tensor([[bad, 0.5]]))


class TestStraightThroughSpins(unittest.TestCase):
    def test_forward_is_the_sign_and_backward_the_identity(self):
        soft = torch.tensor([[-0.7, 0.0, 0.3], [1.0, -1e-9, -0.0]], requires_grad=True)
        spins = straight_through_spins(soft)
        # exactly ±1, with +1 at zero
        self.assertEqual(spins.tolist(), [[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0]])
        self.assertEqual((spins.dtype, spins.shape), (soft.dtype, soft.shape))
        weights = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        (weights * spins).sum().backward()
        torch.testing.assert_close(soft.grad, weights)
        with self.subTest("The argument is named spins"):
            torch.testing.assert_close(straight_through_spins(spins=soft), spins)

    def test_the_squashing_shapes_the_gradient(self):
        # Composed with a squashing, the gradient is that of the squashing, and the forward
        # value is still exactly ±1: the spins of an encoder go into every loss of the package
        z = torch.linspace(-3, 3, 14, dtype=torch.float64).reshape(2, 7).requires_grad_()
        spins = straight_through_spins(torch.tanh(z))
        self.assertTrue(torch.all(spins.abs() == 1))
        spins.sum().backward()
        torch.testing.assert_close(z.grad, 1 - torch.tanh(z.detach()) ** 2)
        reference = torch.ones(3, 7, dtype=torch.float64)
        loss = mmd_loss(straight_through_spins(torch.tanh(z)), reference)
        self.assertTrue(loss.isfinite().all() and loss.requires_grad)

    def test_dtypes(self):
        for dtype in (torch.float32, torch.float64):
            spins = straight_through_spins(torch.tanh(torch.randn(50, 20, dtype=dtype)))
            self.assertEqual(spins.dtype, dtype)
            self.assertTrue(torch.all(spins.abs() == 1))

    def test_validation(self):
        with self.subTest("Bits would all round to +1"):
            with self.assertRaisesRegex(ValueError, "spins must hold .* these are bits"):
                straight_through_spins(torch.tensor([0.0, 1.0, 0.0]))
        with self.subTest("An integer dtype has no gradient to pass on"):
            for integers in (torch.tensor([1, -1, 0]), torch.tensor([True, False])):
                with self.assertRaisesRegex(ValueError, "spins must have a floating dtype"):
                    straight_through_spins(integers)
        with self.assertRaisesRegex(ValueError, r"spins must hold values in \[-1, 1\]"):
            straight_through_spins(torch.tensor([2.5, -0.3]))  # squash first, e.g. with tanh
        for bad in (math.nan, math.inf):
            with self.assertRaisesRegex(ValueError, "spins must hold finite values"):
                straight_through_spins(torch.tensor([bad, 0.5]))
        with self.assertRaisesRegex(TypeError, "spins must be a torch.Tensor, got list"):
            straight_through_spins([0.5, -0.5])


if __name__ == "__main__":
    unittest.main()
