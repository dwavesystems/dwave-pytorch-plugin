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
import unittest

import torch

from dwave.plugins.torch.spins import validate_soft_spins, validate_spins

# Three configurations of four spins
SPINS = torch.tensor([[1.0, -1.0, 1.0, 1.0],
                      [-1.0, -1.0, -1.0, 1.0],
                      [1.0, 1.0, -1.0, -1.0]])


class TestValidateSpins(unittest.TestCase):
    def test_accepts_spins_of_every_floating_dtype_and_shape(self):
        for dtype in (torch.float16, torch.float32, torch.float64):
            validate_spins(SPINS.to(dtype))
        validate_spins(SPINS[0])
        validate_spins(SPINS.reshape(3, 1, 4), dim=4, min_ndim=3)
        validate_spins(SPINS, dim=4, ndim=2)
        # An empty batch holds no entry that could be wrong
        validate_spins(SPINS[:0], dim=4)

    def test_does_not_touch_the_tensor_or_its_graph(self):
        spins = SPINS.clone().requires_grad_()
        before = spins.detach().clone()
        self.assertIsNone(validate_spins(spins))
        self.assertTrue(torch.equal(spins.detach(), before))
        self.assertTrue(spins.requires_grad)

    def test_bits_are_named_as_bits(self):
        bits = (SPINS + 1) / 2
        with self.assertRaisesRegex(ValueError, "these are bits.*2 \\* b - 1"):
            validate_spins(bits)
        with self.assertRaisesRegex(ValueError, "data must hold only -1 and \\+1"):
            validate_spins(bits, "data")

    def test_other_values_are_counted(self):
        scaled = 3 * SPINS
        with self.assertRaisesRegex(ValueError, "12 of 12 entries.*range from -3 to 3"):
            validate_spins(scaled)
        zero = SPINS.clone()
        zero[1, 2] = 0.0
        with self.assertRaisesRegex(ValueError, "1 of 12 entries"):
            validate_spins(zero)
        soft = SPINS * 0.5
        with self.assertRaisesRegex(ValueError, "12 of 12 entries"):
            validate_spins(soft)
        for bad in (float("nan"), float("inf")):
            broken = SPINS.clone()
            broken[0, 0] = bad
            with self.assertRaisesRegex(ValueError, "1 of 12 entries.*; 1 are NaN or infinite"):
                validate_spins(broken)
        # With unknown spins allowed, NaN is a mark and only an infinite entry is counted
        broken = SPINS.clone()
        broken[0, 0], broken[1, 1] = float("nan"), float("inf")
        with self.assertRaisesRegex(ValueError, "1 of 12 entries.*; 1 are NaN or infinite"):
            validate_spins(broken, unknown=True)
        with self.assertRaisesRegex(ValueError, "no entry is finite"):
            validate_spins(torch.full((2, 2), float("nan")))

    def test_unknown_spins(self):
        partial = SPINS.clone()
        partial[0, 1] = float("nan")
        validate_spins(partial, unknown=True)
        validate_spins(torch.full((2, 4), float("nan")), unknown=True)
        with self.assertRaisesRegex(ValueError, "-1 and \\+1;"):
            validate_spins(partial)
        partial[2, 2] = 0.5
        with self.assertRaisesRegex(ValueError, "NaN \\(an unknown spin\\); 1 of 12"):
            validate_spins(partial, unknown=True)
        # Bits with unknown entries are still named as bits
        bits = (SPINS + 1) / 2
        bits[0, 1] = float("nan")
        with self.assertRaisesRegex(ValueError, "these are bits"):
            validate_spins(bits, unknown=True)

    def test_dtype(self):
        for dtype in (torch.int8, torch.int64, torch.bool):
            with self.assertRaisesRegex(ValueError, "floating dtype"):
                validate_spins(SPINS.to(dtype))
        with self.assertRaisesRegex(TypeError, "torch.Tensor, got list"):
            validate_spins(SPINS.tolist())

    def test_shape(self):
        with self.assertRaisesRegex(ValueError, "each of the 5 variables"):
            validate_spins(SPINS, dim=5)
        with self.assertRaisesRegex(ValueError, "must have 2 dimensions, \\(rows, 4\\)"):
            validate_spins(SPINS[0], dim=4, ndim=2)
        with self.assertRaisesRegex(ValueError, "must have 1 dimensions, \\(dim,\\)"):
            validate_spins(SPINS, ndim=1)
        with self.assertRaisesRegex(ValueError, "at least 2 dimension"):
            validate_spins(SPINS[0], min_ndim=2)
        with self.assertRaisesRegex(ValueError, "at least 1 dimension"):
            validate_spins(torch.tensor(1.0))


class TestValidateSoftSpins(unittest.TestCase):
    def test_accepts_spins_and_soft_spins(self):
        validate_soft_spins(SPINS)
        validate_soft_spins(torch.tanh(torch.linspace(-3, 3, 12).reshape(3, 4)))
        validate_soft_spins(SPINS.double(), dim=4, ndim=2)
        # Soft spins of an untrained encoder are all zero; hard spins can all be +1
        validate_soft_spins(torch.zeros(3, 4))
        validate_soft_spins(torch.ones(3, 4))
        # A zero among soft spins that are not all 0 or 1 is a soft spin
        mixed = torch.tensor([[0.0, 1.0, -1.0, 0.25]])
        validate_soft_spins(mixed)

    def test_bits_are_refused(self):
        bits = (SPINS + 1) / 2
        with self.assertRaisesRegex(ValueError, "only 0s and 1s: these are bits"):
            validate_soft_spins(bits)
        with self.assertRaisesRegex(ValueError, "reference must hold"):
            validate_soft_spins(bits, "reference")

    def test_values_outside_the_interval(self):
        with self.assertRaisesRegex(ValueError, "range from -2 to 2"):
            validate_soft_spins(2 * SPINS)
        for bad in (float("nan"), float("inf"), -float("inf")):
            broken = SPINS.clone()
            broken[0, 0] = bad
            with self.assertRaisesRegex(ValueError, "1 of 12 entries are NaN or infinite"):
                validate_soft_spins(broken)

    def test_dtype_and_shape(self):
        with self.assertRaisesRegex(ValueError, "floating dtype"):
            validate_soft_spins(SPINS.long())
        with self.assertRaisesRegex(ValueError, "each of the 3 variables"):
            validate_soft_spins(SPINS, dim=3)
        with self.assertRaisesRegex(ValueError, "at least 2 dimension"):
            validate_soft_spins(SPINS[0], min_ndim=2)
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            validate_soft_spins(None)


if __name__ == "__main__":
    unittest.main()
