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

# The use of the discrete autoencoder implementations below (including the
# DiscreteVariationalAutoencoder) with a quantum computing system is
# protected by the intellectual property rights of D-Wave Quantum Inc.
# and its affiliates.
#
# The use of the discrete autoencoder implementations below (including the
# DiscreteVariationalAutoencoder) with D-Wave's quantum computing
# system will require access to D-Wave’s LeapTM quantum cloud service and
# will be governed by the Leap Cloud Subscription Agreement available at:
# https://cloud.dwavesys.com/leap/legal/cloud_subscription_agreement/
#
"""A discrete variational autoencoder with a Boltzmann machine prior.

The autoencoder is an encoder that outputs one logit per latent spin, the straight-through
Gumbel-softmax discretisation ``gumbel_spins`` and a decoder that reads the spins. Its prior over
the latent spins is a graph-restricted Boltzmann machine sampled by a block-Gibbs sampler with
persistent chains. The objective is the reconstruction error plus the pseudo Kullback-Leibler
divergence between the encoder's distribution over the spins and the prior, whose gradient trains
the encoder and the prior together (see ``pseudo_kl_divergence_loss``).

After training, the script checks that the prior has moved to the spins that the encoder
produces. It compares new samples of the prior with the encoder's spins by their squared maximum
mean discrepancy (MMD), a distance between two distributions that is estimated from samples of
each, with uniformly random spins as the control. The check is repeated eleven times for the
trained model, each time with new rows of bits, new samples of the prior and new random spins,
to show the noise of one comparison, and once for each copy of the autoencoder and its prior
that the script kept during training. The script is the long form of the last section of
``dwave/plugins/torch/nn/README.md``. With ``--outdir`` it also draws the figure of that
section, ``nn_autoencoder.png``, which needs ``matplotlib``. Offline, a few seconds on a CPU::

    python examples/discrete_variational_autoencoder.py [--outdir docs/media]
"""
import argparse
import copy
import math

import networkx as nx
import torch
import torch.nn.functional as F
from torch import nn

from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine as GRBM
from dwave.plugins.torch.nn.functional import (
    gumbel_spins,
    maximum_mean_discrepancy_loss,
    pseudo_kl_divergence_loss,
)
from dwave.plugins.torch.samplers import BlockSampler


class DiscreteVariationalAutoencoder(nn.Module):
    """Encoder -> spins -> decoder, with ``num_samples`` spin configurations per row of bits.

    Args:
        encoder (nn.Module): Maps bits of shape (batch_size, ...) to logits of shape
            (batch_size, n_latent), one logit per latent spin.
        decoder (nn.Module): Maps spins of shape (batch_size, num_samples, n_latent) to
            reconstructions of shape (batch_size, num_samples, ...).
    """

    def __init__(self, encoder: nn.Module, decoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, bits: torch.Tensor, num_samples: int = 1):
        logits = self.encoder(bits)
        # Exact ±1 spins in the forward pass, gradients of the softmax relaxation in the backward
        # pass. gumbel_spins adds a dimension after the first: `num_samples` configurations a row
        spins = gumbel_spins(logits, num_samples)
        return logits, spins, self.decoder(spins)


def run(device: str = "cpu", n_iterations: int = 300, batch_size: int = 64, kl_weight: float = 0.1,
        outdir: str | None = None) -> dict:
    """Fit a discrete variational autoencoder with a Boltzmann machine prior to noisy binary
    prototypes.

    Args:
        device (str): Device on which to train, e.g. "cpu" or "cuda".
        n_iterations (int): Number of training iterations.
        batch_size (int): Number of rows of bits per iteration, and of persistent Markov chains.
        kl_weight (float): Weight of the pseudo Kullback-Leibler divergence in the objective.
        outdir (str, optional): Directory for the figure ``nn_autoencoder.png``, or ``None`` to
            print only.

    Returns:
        dict: ``reconstruction``, the reconstruction error of every iteration; ``repeats``,
        eleven entries ``(to_prior, to_random)`` for the trained model: the squared MMD from
        the encoder's spins to samples of the prior and to uniformly random spins, each repeat
        with new bits, new samples and new random spins; ``own``, ten values of the squared
        MMD between two sets of the encoder's own spins; ``checks``, a list with one entry
        ``(iteration, to_prior, to_random)`` per copy kept during training, and the first
        repeat as its last entry; and the two landmarks of the reconstruction error,
        ``chance`` and ``pattern``.
    """
    generator = torch.Generator().manual_seed(0)
    n_features = 12
    # Data: four binary prototypes, each bit flipped independently with probability 0.1
    prototypes = torch.randint(0, 2, (4, n_features), generator=generator).float().to(device)

    def sample_bits() -> torch.Tensor:
        """Rows of bits: one of the four prototypes each, every bit flipped with probability 0.1."""
        which = torch.randint(0, 4, (batch_size,), generator=generator)
        flips = (torch.rand(batch_size, n_features, generator=generator) < 0.1).float().to(device)
        return (prototypes[which] + flips) % 2

    # Prior: a Boltzmann machine on a 4x4 grid, one latent spin per node. The encoder's k-th logit
    # is the spin of prior.nodes[k]. Persistent block-Gibbs chains provide the negative phase:
    # they are kept between the iterations, and each iteration advances them by one sweep at the
    # prior's own inverse temperature, 1, the default `beta` of the sampler.
    grid = nx.grid_2d_graph(4, 4)
    prior = GRBM(grid.nodes, grid.edges)
    sampler = BlockSampler(prior, num_chains=batch_size, seed=0).to(device)
    n_latent = prior.n_nodes

    dvae = DiscreteVariationalAutoencoder(
        encoder=nn.Sequential(nn.Linear(n_features, 32), nn.ReLU(), nn.Linear(32, n_latent)),
        decoder=nn.Sequential(nn.Linear(n_latent, 32), nn.ReLU(), nn.Linear(32, n_features)),
    ).to(device)
    optimizer = torch.optim.Adam([*dvae.parameters(), *prior.parameters()], lr=1e-2)

    reconstruction_errors = []
    # Copies of the autoencoder and of the prior, kept every 25 iterations for the check below.
    # The first copy is the untrained model
    snapshots = [(0, copy.deepcopy(dvae), copy.deepcopy(prior))]
    for iteration in range(1, n_iterations + 1):
        bits = sample_bits()
        logits, spins, reconstruction = dvae(bits, num_samples=1)
        # Reconstruction error of the decoded spins ...
        target = bits.unsqueeze(1).expand_as(reconstruction)
        reconstruction_loss = F.binary_cross_entropy_with_logits(reconstruction, target)
        # ... plus the pseudo-KL divergence to the prior: its positive phase is the encoder's spins,
        # its negative phase one sweep of the prior's persistent chains
        kl = pseudo_kl_divergence_loss(
            prior, spins=spins, logits=logits, samples=sampler.sample(sweeps=1)
        )
        loss = reconstruction_loss + kl_weight * kl

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        reconstruction_errors.append(reconstruction_loss.item())
        if iteration % 25 == 0 and iteration < n_iterations:
            snapshots.append((iteration, copy.deepcopy(dvae), copy.deepcopy(prior)))
        if iteration == 1 or iteration % 50 == 0:
            # The pseudo-KL value estimates the KL divergence minus the entropy of the prior.
            # That entropy changes as the prior is trained, so the value does not show progress
            print(f"Iteration {iteration:4d} | reconstruction {reconstruction_loss.item():.3f} | "
                  f"pseudo-KL (KL minus the prior's entropy) {kl.item():8.3f}")

    # Has the prior learned the latent configurations the encoder uses? Compare new samples of
    # the prior with the encoder's spins by their squared maximum mean discrepancy (MMD), whose
    # estimate is zero on average for two sets of samples of one distribution; uniformly random
    # spins are the control, the distribution the untrained prior is close to
    n_check = 16 * batch_size

    def encode(autoencoder: nn.Module) -> torch.Tensor:
        """The encoder's spins for 16 new batches of bits, shape (n_check, n_latent)."""
        return torch.cat([autoencoder(sample_bits())[1].squeeze(1) for _ in range(16)])

    def check(autoencoder: nn.Module, model: GRBM, seed: int) -> tuple[float, float]:
        """Squared MMD from the encoder's spins to samples of the prior ``model`` and to
        random spins. Every call encodes new rows of bits and draws new random spins, and
        ``seed`` gives the sampler of the prior's samples."""
        with torch.no_grad():
            encoded = encode(autoencoder)
            fresh = BlockSampler(model, num_chains=n_check, seed=seed).to(device)
            from_prior = fresh.sample(sweeps=100)
            random_spins = 2.0 * torch.randint(0, 2, (n_check, n_latent), generator=generator) - 1
            to_prior = maximum_mean_discrepancy_loss(from_prior, encoded)[0]
            to_random = maximum_mean_discrepancy_loss(random_spins.to(device), encoded)[0]
        return to_prior.item(), to_random.item()

    # One check is noisy, so the script repeats it eleven times for the trained model, as the
    # README does: the results lead with the range of the repeats, not with one of them
    repeats = [check(dvae, prior, seed) for seed in range(1, 12)]
    names = ("samples of the prior", "uniformly random spins (the control)")
    print("\nSquared MMD to the encoder's spins in eleven repeats of the check for the trained "
          "model,\nsmallest to largest and the median")
    for name, values in zip(names, zip(*repeats)):
        print(f"{name:37s} {min(values):7.4f} to {max(values):7.4f}, median "
              f"{sorted(values)[len(values) // 2]:7.4f}")
    largest_prior = max(to_prior for to_prior, _ in repeats)
    smallest_control = min(to_random for _, to_random in repeats)
    print(f"The smallest of the control is {smallest_control / largest_prior:.1f} times the "
          "largest of the prior")
    # Two sets of the encoder's own spins follow one distribution, so their distance shows what
    # a perfect prior would score at this sample size
    with torch.no_grad():
        own = [maximum_mean_discrepancy_loss(encode(dvae), encode(dvae))[0].item()
               for _ in range(10)]
    name = "the encoder's own spins, ten times"
    print(f"{name:37s} {min(own):7.4f} to {max(own):7.4f}")

    # Two landmarks of the reconstruction error, the binary cross-entropy in nats per bit. A
    # decoder that knows nothing scores ln 2. A decoder that knows the prototype of every row,
    # but not which of its bits were flipped, scores the entropy of the flips. That is no floor:
    # the 16 spins could carry the flips too, and the pull to the prior keeps them from it
    chance, pattern = math.log(2), -(0.1 * math.log(0.1) + 0.9 * math.log(0.9))
    recent = sum(reconstruction_errors[-50:]) / len(reconstruction_errors[-50:])
    print(f"\nReconstruction error over the last 50 iterations: {recent:.3f} nats per bit, between "
          f"{chance:.3f} (a decoder that knows nothing)\nand {pattern:.3f} (a decoder that "
          "knows the prototype of every row but not its flipped bits)")

    # How the two distances came about: the same check for the copies kept during training. The
    # encoder's spins move away from uniformly random spins, and the prior follows them
    checks = [(iteration, *check(autoencoder, model, seed=1))
              for iteration, autoencoder, model in snapshots]
    checks.append((n_iterations, *repeats[0]))
    print("\nThe same two distances for the copies kept during training, one check each")
    for iteration, distance_prior, distance_random in checks:
        print(f"Iteration {iteration:4d} | samples of the prior {distance_prior:7.4f} | "
              f"uniformly random spins {distance_random:7.4f}")

    results = {"reconstruction": reconstruction_errors, "checks": checks, "repeats": repeats,
               "own": own, "chance": chance, "pattern": pattern}
    if outdir is not None:
        render_figure(results, outdir)
    return results


def render_figure(results: dict, outdir: str) -> None:
    """Draw the figure of the last section of ``dwave/plugins/torch/nn/README.md``.

    Args:
        results (dict): The results that :func:`run` returns.
        outdir (str): Directory to write ``nn_autoencoder.png`` into.
    """
    import figure_style

    fig, (left, right) = figure_style.new_figure(ncols=2)
    errors = results["reconstruction"]
    left.plot(range(1, len(errors) + 1), errors, color=figure_style.BLUE, linewidth=2)
    figure_style.style(left)
    left.set_ylim(bottom=results["pattern"] - 0.06)  # room for the name of the lower line
    figure_style.reference_line(left, results["chance"],
                                f"a decoder that knows nothing: {results['chance']:.2f}")
    figure_style.reference_line(left, results["pattern"],
                                f"the pattern known, its flips not: {results['pattern']:.2f}",
                                before=True)
    left.set_xlabel("training step")
    left.set_ylabel("reconstruction error of the batch (nats per bit)")
    figure_style.title(left, "The reconstruction error falls")

    iterations, to_prior, to_random = zip(*results["checks"])
    line = dict(figure_style.POINTS, linestyle="-", linewidth=2)
    right.plot(iterations, to_random, color=figure_style.CONTEXT,
               label="uniformly random spins (the control)", **line)
    right.plot(iterations, to_prior, color=figure_style.BLUE, label="samples of the prior", **line)
    # The noise of one check: the range of the eleven repeats for the trained model, smallest
    # to largest, beside the point of the first of them
    beside = iterations[-1] + 0.035 * (iterations[-1] - iterations[0])
    for values, color in zip(zip(*results["repeats"]), (figure_style.BLUE, figure_style.CONTEXT)):
        right.plot([beside, beside], [min(values), max(values)], color=color, linewidth=2,
                   marker="_", markersize=7, markeredgewidth=2)
    figure_style.style(right)
    right.set_ylim(bottom=-0.14 * max(to_random))  # room for the name of the line at zero
    figure_style.reference_line(right, 0.0, "0 on average for two sets from one distribution",
                                before=True)
    right.set_xlabel("training step")
    right.set_ylabel("squared MMD to the encoder's spins")
    figure_style.title(right, "The prior follows the encoder's spins")
    figure_style.legend(right, loc="upper left")
    figure_style.save(fig, outdir, "nn_autoencoder.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", default=None,
                        help="directory for the figure nn_autoencoder.png (default: none)")
    args = parser.parse_args()
    torch.manual_seed(0)
    run(outdir=args.outdir)
