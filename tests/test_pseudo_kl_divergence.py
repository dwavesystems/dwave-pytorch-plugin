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
"""
Unit tests for pseudo_kl_divergence_loss.

These tests verify the *statistical structure* of the pseudo-KL divergence used
in the DVAE setting, not the correctness of the Boltzmann machine itself.

In particular, we test that:
1) The loss matches the reference decomposition:
       pseudo_KL = cross_entropy_with_prior - entropy_of_encoder
2) The function supports both documented spin shapes.
3) The gradient w.r.t. encoder logits behaves as expected.
4) The expected value is the KL divergence minus the entropy of the model.

The tests intentionally use deterministic dummy Boltzmann machines to isolate
and validate the behavior of pseudo_kl_divergence_loss in isolation. The entropy
and the KL divergence that the loss is compared with are computed by enumeration
of all spin configurations, from the definitions and not from the formula of the
loss.
"""
import itertools
import unittest

import torch
import torch.nn.functional as F
from dimod import ExactSolver

from dwave.plugins.torch.models.boltzmann_machine import GraphRestrictedBoltzmannMachine as GRBM
from dwave.plugins.torch.nn.functional import gumbel_spins
from dwave.plugins.torch.nn.functional import maximum_mean_discrepancy_loss as mmd_loss
from dwave.plugins.torch.nn.functional import pseudo_kl_divergence_loss
from dwave.plugins.torch.samplers import DimodSampler


def all_configurations(n_spins: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Every configuration of ``n_spins`` spins, one per row: shape (2 ** n_spins, n_spins)."""
    return torch.tensor(list(itertools.product([-1.0, 1.0], repeat=n_spins)), dtype=dtype)


def encoder_log_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """The logarithm of the probability of every configuration under the encoder's factorized
    distribution of each data point, P(s_i = +1) = sigmoid(logit_i): shape (2 ** n, batch)."""
    up = (all_configurations(logits.shape[-1], logits.dtype) > 0).to(logits.dtype)
    return up @ F.logsigmoid(logits).T + (1 - up) @ F.logsigmoid(-logits).T


def encoder_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Average over the batch of the entropy of the encoder's distribution of each data point,
    from its definition: minus the sum of q(s) log q(s) over all configurations s."""
    log_q = encoder_log_probabilities(logits)
    return -(log_q.exp() * log_q).sum(0).mean()


class UnitLinearBiasObjective:
    """A minimal and deterministic stand-in for GraphRestrictedBoltzmannMachine.

    The purpose of this class is NOT to model a real Boltzmann machine.
    Instead, it provides a simple, deterministic quasi_objective so that
    we can verify how pseudo_kl_divergence_loss combines its terms.
    """

    def quasi_objective(self, *, data: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
        """Return a deterministic scalar representing a positive-minus-negative phase
        objective, independent of encoder logits.
        """
        return data.float().mean() - samples.float().mean()


class TestPseudoKLDivergenceLoss(unittest.TestCase):
    """Unit tests for pseudo_kl_divergence_loss."""

    def test_matches_reference_2d(self):
        """Match explicit cross-entropy minus entropy reference for 2D spins."""

        model = UnitLinearBiasObjective()

        spins = torch.tensor(
            [[-1, 1, -1, 1, -1, 1],
             [1, -1, 1, -1, 1, -1],
             [-1, -1, 1, 1, -1, 1],
             [1, 1, -1, -1, 1, -1]],
            dtype=torch.float32
        )

        batch_size, n_spins = spins.shape
        logits = torch.linspace(-2.0, 2.0, steps=batch_size * n_spins).reshape(batch_size, n_spins)

        samples = torch.ones(batch_size, n_spins, dtype=torch.float32)

        out = pseudo_kl_divergence_loss(model, spins=spins, logits=logits, samples=samples)

        cross_entropy = model.quasi_objective(data=spins, samples=samples)
        ref = cross_entropy - encoder_entropy(logits)

        torch.testing.assert_close(out, ref)

    def test_the_three_tensors_are_keyword_arguments(self):
        """The encoder's spins and the model's samples have one shape, so by position they
        could change places unnoticed; they, and the logits, are given by name."""
        model = UnitLinearBiasObjective()
        spins, logits, samples = -torch.ones(2, 3), torch.zeros(2, 3), torch.ones(4, 3)
        loss = pseudo_kl_divergence_loss(model, spins=spins, logits=logits, samples=samples)
        with self.subTest("Exchanged, the two sets of spins give another loss"):
            exchanged = pseudo_kl_divergence_loss(
                model, spins=samples[:2], logits=logits, samples=spins
            )
            self.assertNotEqual(loss.item(), exchanged.item())
        with self.subTest("By position, as in earlier releases"):
            with self.assertRaisesRegex(TypeError, "positional"):
                pseudo_kl_divergence_loss(model, spins, logits, samples)
            with self.assertRaisesRegex(TypeError, "positional"):
                pseudo_kl_divergence_loss(spins, logits, samples, model)
        with self.subTest("The names of earlier releases"):
            with self.assertRaisesRegex(TypeError, "boltzmann_machine"):
                pseudo_kl_divergence_loss(
                    spins=spins, logits=logits, samples=samples, boltzmann_machine=model
                )
        with self.subTest("A tensor in the place of the model"):
            with self.assertRaisesRegex(TypeError, "model must be the prior, .* got a Tensor"):
                pseudo_kl_divergence_loss(spins, spins=spins, logits=logits, samples=samples)
        with self.subTest("The model is given the two sets of spins by name"):

            class Recorder:
                def quasi_objective(self, **kwargs):
                    self.kwargs = kwargs
                    return torch.tensor(0.0)

            recorder = Recorder()
            pseudo_kl_divergence_loss(recorder, spins=spins, logits=logits, samples=samples)
            self.assertEqual({"data", "samples"}, set(recorder.kwargs))
            self.assertIs(recorder.kwargs["data"], spins)
            self.assertIs(recorder.kwargs["samples"], samples)

    def test_supports_3d_spins(self):
        """Support 3D spins of shape (batch_size, num_samples, n_spins) as documented."""
        model = UnitLinearBiasObjective()

        batch_size, num_samples, n_spins = 3, 5, 4
        logits = torch.zeros(batch_size, n_spins)
        # Zero logits are used in the 3D shape test to keep the entropy term simple and stable (p = 0.5),
        # allowing the test to focus purely on documented shape support; nonzero values are covered in the
        # 2D numerical correctness test.

        # spins: (batch_size, num_samples, n_spins)
        spins = torch.ones(batch_size, num_samples, n_spins)
        samples = -torch.ones(batch_size, n_spins)

        out = pseudo_kl_divergence_loss(model, spins=spins, logits=logits, samples=samples)

        cross_entropy = model.quasi_objective(data=spins, samples=samples)

        torch.testing.assert_close(out, cross_entropy - encoder_entropy(logits))

    def test_gradient_matches_exact_kl_divergence(self):
        """The gradient with respect to the logits equals the gradient of the exact KL divergence
        between a factorized encoder distribution and the Boltzmann machine prior.

        With spins replaced by their expectations under the factorized encoder distribution,
        the energy term of the pseudo-KL divergence is the exact expected energy (the model has
        no self-couplings), so the pseudo-KL divergence and the exact KL divergence differ only by
        a term independent of the encoder.
        """
        torch.manual_seed(0)
        model = GRBM([0, 1, 2], [(0, 1), (1, 2), (0, 2)],
                     linear={0: 0.3, 1: -0.2, 2: 0.1},
                     quadratic={(0, 1): 0.5, (1, 2): -0.4, (0, 2): 0.2})
        logits = torch.randn(4, 3, requires_grad=True)

        # P(s = +1) = sigmoid(logit) so that E[s] = 2 sigmoid(logit) - 1 = tanh(logit / 2)
        expected_spins = torch.tanh(logits / 2)
        samples = torch.ones(1, 3)  # the negative phase does not depend on the encoder
        loss = pseudo_kl_divergence_loss(
            model, spins=expected_spins, logits=logits, samples=samples
        )
        grad_pseudo, = torch.autograd.grad(loss, logits)

        energies = model(all_configurations(3))
        log_partition = torch.logsumexp(-energies, 0)
        log_q = encoder_log_probabilities(logits)  # (8, 4)
        kl = (log_q.exp() * (log_q + energies.unsqueeze(1))).sum(0) + log_partition
        grad_exact, = torch.autograd.grad(kl.mean(), logits)

        torch.testing.assert_close(grad_pseudo, grad_exact)


    def test_expected_value_is_the_kl_divergence_minus_the_entropy_of_the_model(self):
        """With spins drawn from the encoder's distribution and samples drawn from the model,
        the loss is, on average, the KL divergence averaged over the batch minus the entropy
        of the model: checked by enumeration of both draws.

        The value is therefore no measure of the divergence: here it is negative although the
        divergence is positive.
        """
        torch.manual_seed(0)
        model = GRBM([0, 1, 2], [(0, 1), (1, 2), (0, 2)],
                     linear={0: 0.3, 1: -0.2, 2: 0.1},
                     quadratic={(0, 1): 0.5, (1, 2): -0.4, (0, 2): 0.2}).double()
        logits = torch.randn(4, 3, dtype=torch.float64)
        configurations = all_configurations(3, torch.float64)
        with torch.no_grad():
            energies = model(configurations)
            log_p = -energies - torch.logsumexp(-energies, 0)  # the model, exactly
            log_q = encoder_log_probabilities(logits)  # the encoder, (8, 4)
            kl = (log_q.exp() * (log_q - log_p.unsqueeze(1))).sum(0)  # one per data point
            entropy_of_model = -(log_p.exp() * log_p).sum()
            expected = kl.mean() - entropy_of_model

            # The loss is a mean over the batch, so its expectation is the mean over the data
            # points of the expectation for one: over the 8 x 8 pairs of a configuration of
            # the encoder and a configuration of the model, weighted by their probabilities
            average = torch.zeros((), dtype=torch.float64)
            for b in range(len(logits)):
                for i, spins in enumerate(configurations):
                    for j, sample in enumerate(configurations):
                        loss = pseudo_kl_divergence_loss(
                            model, spins=spins[None], logits=logits[b:b + 1], samples=sample[None]
                        )
                        average += log_q[i, b].exp() * log_p[j].exp() * loss / len(logits)
        torch.testing.assert_close(average, expected, rtol=0, atol=1e-12)
        self.assertGreater(kl.min().item(), 0.01)  # every divergence is positive ...
        self.assertLess(expected.item(), -1.0)  # ... and the expected loss is negative
        with self.subTest("The same with the encoder's expected spins in the place of draws"):
            # No two factors of a term of the energy are the same spin, so the mean energy
            # under the factorized encoder is the energy of the expected spins tanh(logit / 2)
            with torch.no_grad():
                average = sum(
                    log_p[j].exp() * pseudo_kl_divergence_loss(
                        model, spins=torch.tanh(logits / 2), logits=logits, samples=sample[None]
                    )
                    for j, sample in enumerate(configurations)
                )
            torch.testing.assert_close(average, expected, rtol=0, atol=1e-12)

    def test_gradient_from_entropy_only(self):
        """Verify gradient behavior of pseudo_kl_divergence_loss.

        If the quasi_objective of the model returns a constant value,
        then the loss gradient w.r.t. logits must come entirely from the
        negative entropy term.

        This test ensures that pseudo_kl_divergence_loss applies the correct
        statistical pressure on encoder logits.
        """

        class ConstantObjective:
            def quasi_objective(self, *, data: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
                # Constant => contributes no gradient wrt logits
                return torch.tensor(1.2345, dtype=data.dtype, device=data.device)

        model = ConstantObjective()

        batch_size, n_spins = 2, 3

        torch.manual_seed(0)
        logits = torch.randn(batch_size, n_spins, requires_grad=True)
        spins = torch.ones(batch_size, n_spins)
        samples = -torch.ones(batch_size, n_spins)

        out = pseudo_kl_divergence_loss(model, spins=spins, logits=logits, samples=samples)

        out.backward()

        # reference gradient from -entropy only
        logits2 = logits.detach().clone().requires_grad_(True)
        (-encoder_entropy(logits2)).backward()

        torch.testing.assert_close(logits.grad, logits2.grad)

    def test_tensors_are_checked_against_each_other(self):
        """Logits, spins and samples that do not go together are refused before anything is
        computed.

        Logits of another width or batch size than the spins used to enter the entropy as
        they came, and an empty set of samples made the loss NaN, all without an error.
        """
        torch.manual_seed(0)
        model = GRBM(range(4), [(0, 1), (1, 2), (2, 3)])
        logits = torch.randn(6, 4)
        spins = gumbel_spins(logits)  # (6, 1, 4)
        samples = 2.0 * torch.randint(0, 2, (10, 4)) - 1

        def loss(model, spins, logits, samples):
            return pseudo_kl_divergence_loss(model, spins=spins, logits=logits, samples=samples)

        for encoded in (spins, spins.squeeze(1), spins.expand(-1, 3, -1)):
            self.assertTrue(loss(model, encoded, logits, samples).isfinite())

        infinite = logits.clone()
        infinite[2, 1] = torch.inf
        refused = [
            ("logits of 7 columns for a model of 4 nodes", "logits must have 4 columns",
             (spins, torch.randn(6, 7), samples)),
            ("logits of 3 rows for 6 sets of spins", r"spins must have shape \(3, 4\) or \(3, num_samples, 4\)",
             (spins, logits[:3], samples)),
            ("spins and samples swapped", r"spins must have shape \(6, 4\) or \(6, num_samples, 4\)",
             (samples, logits, spins)),
            ("spins of four dimensions", r"spins must have shape \(6, 4\)",
             (spins.unsqueeze(1), logits, samples)),
            ("no spins per row of logits", r"spins must have shape \(6, 4\)",
             (spins[:, :0], logits, samples)),
            ("no samples", "samples must hold at least one configuration", (spins, logits, samples[:0])),
            ("samples of 3 columns", "samples must have 4 columns", (spins, logits, samples[:, :3])),
            ("samples of three dimensions", "samples must have 2 dimensions",
             (spins, logits, samples.reshape(2, 5, 4))),
            ("logits of one dimension", "logits must be a floating tensor of shape",
             (spins[0], logits[0], samples)),
            ("an empty batch", "logits must hold at least one row", (spins[:0], logits[:0], samples)),
            ("integer logits", "logits must be a floating tensor .* torch.int64",
             (spins, logits.long(), samples)),
            ("logits that are not finite", "logits must be finite; 1 of 24 entries",
             (spins, infinite, samples)),
            ("bits as spins", "spins must hold .* these are bits", ((spins + 1) / 2, logits, samples)),
            ("bits as samples", r"samples must hold only -1 and \+1.* these are bits",
             (spins, logits, (samples + 1) / 2)),
            ("soft samples", r"samples must hold only -1 and \+1", (spins, logits, 0.5 * samples)),
            ("integer spins", "spins must have a floating dtype", (spins.long(), logits, samples)),
            ("integer samples", "samples must have a floating dtype", (spins, logits, samples.long())),
            ("spins that are not finite", "spins must hold finite values",
             (spins * torch.nan, logits, samples)),
        ]
        for name, message, arguments in refused:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, message):
                    loss(model, *arguments)
        for position, name in enumerate(("spins", "logits", "samples")):
            with self.subTest(f"{name} that are not a tensor"):
                arguments = [spins, logits, samples]
                arguments[position] = arguments[position].tolist()
                with self.assertRaisesRegex(TypeError, f"{name} must be a torch.Tensor, got list"):
                    loss(model, *arguments)
        with self.subTest("A model that states no number of nodes: the tensors check each other"):
            stand_in = UnitLinearBiasObjective()
            self.assertTrue(loss(stand_in, spins, logits, samples).isfinite())
            with self.assertRaisesRegex(ValueError, "spins must have one column for each of the 7"):
                loss(stand_in, spins, torch.randn(6, 7), samples)
            with self.assertRaisesRegex(ValueError, "samples must have 4 columns"):
                loss(stand_in, spins, logits, samples[:, :3])

    def test_prior_with_hidden_units(self):
        """The encoder's spins are observations of the visible units of a prior with hidden
        units, whose samples may be complete configurations or observations."""
        torch.manual_seed(0)
        prior = GRBM(range(5), [(i, j) for i in range(3) for j in (3, 4)], hidden_nodes=[3, 4])
        logits = torch.randn(6, 3)
        spins = gumbel_spins(logits)
        complete = 2.0 * torch.randint(0, 2, (10, 5)) - 1
        for samples in (complete, complete[:, prior.visible_idx]):
            loss = pseudo_kl_divergence_loss(prior, spins=spins, logits=logits, samples=samples)
            self.assertTrue(loss.isfinite())
        with self.assertRaisesRegex(ValueError, "samples must have 3 or 5 columns"):
            pseudo_kl_divergence_loss(prior, spins=spins, logits=logits, samples=complete[:, :4])
        with self.assertRaisesRegex(ValueError, "logits must have 3 or 5 columns"):
            wide = torch.randn(6, 4)
            pseudo_kl_divergence_loss(
                prior, spins=gumbel_spins(wide), logits=wide, samples=complete
            )


# Data in the corners of the unit square and the spin strings they encode to
CORNERS = torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
SPINS = 2 * CORNERS - 1


def bit_encoder(bits: torch.Tensor) -> torch.Tensor:
    """A parameter-free encoder mapping bits to logits of ±20, at which the Gumbel noise flips a
    spin with probability sigmoid(-20), i.e. never in practice."""
    return bits * 40 - 20


def sign_map(logits: torch.Tensor, num_samples: int) -> torch.Tensor:
    """A deterministic straight-through discretisation: the signs of the logits, repeated."""
    spins = torch.sign(logits) + (logits - logits.detach())  # exactly the signs
    return spins.unsqueeze(1).expand(-1, num_samples, *logits.shape[1:])


class TestDiscreteAutoencoderObjectives(unittest.TestCase):
    """The objectives of a discrete variational autoencoder with a Boltzmann machine prior, wired
    as in ``examples/discrete_variational_autoencoder.py``: encoder -> spins -> decoder."""

    def test_objectives_reach_every_parameter(self):
        # Gradients flow through the straight-through discretisation to the encoder, to the
        # decoder and to the prior
        encoder, decoder = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        prior = GRBM((0, 1), [(0, 1)], linear={0: 0.1, 1: -0.2}, quadratic={(0, 1): -1.2})

        logits = encoder(CORNERS)
        spins = sign_map(logits, num_samples=3)
        reconstruction = F.mse_loss(decoder(spins), CORNERS.unsqueeze(1).expand(-1, 3, -1))
        kl = pseudo_kl_divergence_loss(prior, spins=spins, logits=logits, samples=SPINS)
        (reconstruction + 0.1 * kl).backward()
        parameters = [*encoder.named_parameters(), *decoder.named_parameters(),
                      *prior.named_parameters()]
        for name, parameter in parameters:
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.any(parameter.grad != 0))

        with self.subTest("The maximum mean discrepancy also reaches the encoder"):
            encoder.zero_grad()
            spins = sign_map(encoder(CORNERS), num_samples=1)
            mmd_loss(spins.flatten(1), SPINS)[0].backward()
            self.assertTrue(torch.any(encoder.weight.grad != 0))

    def test_uniform_prior_is_a_fixed_point_of_uniform_data(self):
        # The corners encode to the four spin strings, which the zero-parameter prior generates
        # uniformly. ExactSolver enumerates every configuration once, i.e. it samples that prior
        # exactly, so the gradient of the pseudo-KL divergence with respect to the prior vanishes:
        # training the prior on this data leaves it uniform.
        prior = GRBM((0, 1), [(0, 1)], linear={0: 0.0, 1: 0.0}, quadratic={(0, 1): 0.0})
        logits = bit_encoder(CORNERS)
        spins = gumbel_spins(logits)  # strong logits: exactly the spin strings of the corners
        torch.testing.assert_close(spins, SPINS.unsqueeze(1))
        samples = DimodSampler(prior, ExactSolver()).sample()
        self.assertEqual((4, 2), tuple(samples.shape))
        loss = pseudo_kl_divergence_loss(prior, spins=spins, logits=logits, samples=samples)
        for grad in torch.autograd.grad(loss, list(prior.parameters())):
            torch.testing.assert_close(grad, torch.zeros_like(grad))


if __name__ == "__main__":
    unittest.main()
