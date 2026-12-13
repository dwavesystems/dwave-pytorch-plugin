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
"""Fits without a sampler: maximum pseudolikelihood and the Bethe inverse for a fully visible
Boltzmann machine, and the inverse temperature at which spins were sampled.

The script plants a Boltzmann machine on a 4-by-4 grid with known biases and draws 20,000
samples of it with a ``BlockSampler``. Two estimators then recover the biases from the samples
alone. Maximum pseudolikelihood (``fit_pseudolikelihood``) is a convex optimization: no sampler
is involved. The Bethe inverse (``fit_bethe``) is a closed form in the means and covariances of
the samples. The script scores both estimates on held-out samples. It then draws samples of the
planted model at inverse temperature 2 and recovers that temperature with
``fit_inverse_temperature``, with a standard error, as one estimates the effective inverse
temperature of a quantum annealer from its reads.

Last, the script repeats the two fits on a copy of the planted model whose quadratic biases are
three times as strong. Block-Gibbs chains mix slowly at such biases, so the copy is sampled
exactly, by enumerating its 65,536 configurations. Maximum pseudolikelihood still recovers the
biases. The Bethe inverse, an approximation on a graph with loops, does not: some of its
estimates are too strong, others too weak, and an edge whose equation has no solution is given a
bound and flagged.

The script is the long form of the section "Fit without a sampler" of the models guide,
``dwave/plugins/torch/models/README.md``. With ``--outdir`` it draws the figure of that section,
``models_sampler_free_fits.png``, which needs ``matplotlib``. Offline, a few seconds on a CPU::

    python examples/pseudolikelihood.py [--outdir docs/media]
"""
import argparse
import itertools

import networkx as nx
import torch

from dwave.plugins.torch.bethe import fit_bethe
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.pseudolikelihood import (
    fit_inverse_temperature,
    negative_log_pseudolikelihood,
)
from dwave.plugins.torch.samplers import BlockSampler

STRONGER = 3.0  # factor on the quadratic biases of the strongly coupled copy


def exact_samples(model, num_samples: int, beta: float = 1.0, generator=None) -> torch.Tensor:
    """Samples of the Boltzmann distribution of a small model at inverse temperature ``beta``,
    by enumerating its configurations."""
    states = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=model.n_nodes)))
    with torch.no_grad():
        probabilities = torch.softmax(-beta * model(states), 0)
    rows = torch.multinomial(probabilities, num_samples, replacement=True, generator=generator)
    return states[rows]


def run(num_samples: int = 20_000, seed: int = 0, outdir: str | None = None) -> dict:
    """Fit a planted model by maximum pseudolikelihood and by the Bethe inverse, and estimate
    the temperature of its samples.

    Args:
        num_samples (int): Samples that each fit of the biases is given.
        seed (int): Seed of the planted biases; the samplers are seeded with ``seed``,
            ``seed + 1`` and ``seed + 2``.
        outdir (str, optional): Directory for the figure, or ``None`` to print only.

    Returns:
        dict: The diagnostics of the pseudolikelihood fit, the Bethe estimate, the largest
        errors of the quadratic biases of both, on the planted model and on its strongly coupled
        copy, and the temperature estimates.
    """
    generator = torch.Generator().manual_seed(seed)
    graph = nx.grid_2d_graph(4, 4)  # 16 nodes and 24 edges
    truth = GraphRestrictedBoltzmannMachine(
        graph.nodes,
        graph.edges,
        linear=0.3 * torch.randn(16, generator=generator),
        quadratic=0.5 * torch.randn(24, generator=generator),
    )
    # Stand-in for your data: samples of this model with known biases, and 5000 held out. One
    # chain per row; schedule=[1.0] * 100 means 100 sweeps at inverse temperature 1
    data = BlockSampler(truth, num_chains=num_samples, schedule=[1.0] * 100, seed=seed).sample()
    held_out = BlockSampler(truth, num_chains=5000, schedule=[1.0] * 100, seed=seed + 1).sample()

    def largest_error(estimate: torch.Tensor, planted: torch.Tensor) -> float:
        """The largest absolute difference between estimated and planted biases."""
        return float((estimate.detach() - planted.detach()).abs().max())

    # 1. Maximum pseudolikelihood: the biases of a fresh model are replaced by the estimate
    model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
    fit = model.fit_pseudolikelihood(data)
    error_linear = largest_error(model.linear, truth.linear)
    error_quadratic = largest_error(model.quadratic, truth.quadratic)
    print(f"Maximum pseudolikelihood: {fit.nlpl:.4f} nats per configuration after "
          f"{fit.n_iterations} L-BFGS iterations, converged={fit.converged}")
    print(f"  largest error of a linear bias {error_linear:.4f}, of a quadratic bias "
          f"{error_quadratic:.4f}")

    # 2. The Bethe inverse: every bias in closed form; the function returns the estimate and
    # leaves the model as it is
    bethe = fit_bethe(model, data)
    error_bethe = largest_error(bethe.quadratic, truth.quadratic)
    print(f"Bethe inverse: largest error of a linear bias "
          f"{largest_error(bethe.linear, truth.linear):.4f}, of a quadratic bias "
          f"{error_bethe:.4f}; {int(bethe.capped.sum())} of {model.n_edges} edges capped")

    # Both estimates, and the planted biases, scored on held-out samples: smaller is better
    with torch.no_grad():
        scores = dict(
            pseudolikelihood=float(negative_log_pseudolikelihood(model, held_out)),
            bethe=float(negative_log_pseudolikelihood(
                model, held_out, linear=bethe.linear, quadratic=bethe.quadratic)),
            planted=float(negative_log_pseudolikelihood(truth, held_out)),
        )
    print("Negative log-pseudolikelihood of held-out samples, in nats per configuration: "
          + ", ".join(f"{name} {value:.4f}" for name, value in scores.items()))

    # 3. The temperature fit: the planted biases are the fixed Hamiltonian of samples drawn at
    # inverse temperature 2
    beta_true = 2.0
    cold = BlockSampler(truth, num_chains=5000, schedule=[beta_true] * 200, seed=seed + 2).sample()
    temperature = fit_inverse_temperature(truth, cold)
    print(f"Inverse temperature of samples drawn at {beta_true}: {float(temperature.beta):.4f} "
          f"± {float(temperature.beta_stderr):.4f}")
    # The method of the model returns the same estimate alone, as a float
    print(f"  the same from truth.estimate_beta(cold): {truth.estimate_beta(cold):.4f}")
    # Against the fitted model, the training data are at unit inverse temperature, up to the
    # rounding of the estimate to the model's float32 parameters
    own = fit_inverse_temperature(model, data)
    print(f"Inverse temperature of the training data under the fitted model: "
          f"{float(own.beta):.6f}")

    # The same two fits where the spins depend on each other strongly: a copy of the planted
    # model with stronger quadratic biases, sampled exactly
    strong = GraphRestrictedBoltzmannMachine(
        graph.nodes,
        graph.edges,
        linear=truth.linear.detach(),
        quadratic=STRONGER * truth.quadratic.detach(),
    )
    strong_data = exact_samples(strong, num_samples, generator=generator)
    strong_fit = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges).fit_pseudolikelihood(
        strong_data
    )
    strong_bethe = fit_bethe(strong, strong_data)
    error_strong = largest_error(strong_fit.quadratic, strong.quadratic.double())
    error_strong_bethe = largest_error(strong_bethe.quadratic, strong.quadratic.double())
    print(f"Quadratic biases {STRONGER:g} times as strong: largest error of a quadratic bias "
          f"{error_strong:.4f} by maximum pseudolikelihood, {error_strong_bethe:.4f} by the Bethe "
          f"inverse; {int(strong_bethe.capped.sum())} of {model.n_edges} edges capped")
    # A capped edge is one whose Bethe equation has no solution. Its bias is not an estimate: it
    # is the strongest that the smoothing of the method allows, whatever the planted bias
    capped = strong_bethe.capped
    values = ", ".join(f"{value:.2f}" for value in strong_bethe.quadratic[capped].tolist())
    planted = ", ".join(f"{value:.2f}" for value in strong.quadratic[capped].tolist())
    error_uncapped = largest_error(strong_bethe.quadratic[~capped],
                                   strong.quadratic.double()[~capped])
    print(f"  the capped biases are {values} (planted: {planted}); the largest error of the "
          f"other Bethe estimates is {error_uncapped:.4f}")

    if outdir is not None:
        render_fits(
            [(truth.quadratic.detach(), model.quadratic.detach(), bethe),
             (strong.quadratic.detach(), strong_fit.quadratic, strong_bethe)],
            outdir,
        )
    return dict(fit=fit, bethe=bethe, error_linear=error_linear, error_quadratic=error_quadratic,
                error_bethe=error_bethe, scores=scores, temperature=temperature,
                own_temperature=own, error_strong=error_strong,
                error_strong_bethe=error_strong_bethe, strong_bethe=strong_bethe)


def render_fits(panels: list, outdir: str) -> None:
    """Draw ``models_sampler_free_fits.png``: the estimated against the planted quadratic biases
    for both estimators, on the planted model and on its strongly coupled copy.

    Args:
        panels (list): Per model, the planted quadratic biases, their estimate by maximum
            pseudolikelihood and the ``BetheFit`` of the Bethe inverse.
        outdir (str): Directory to write the figure into.
    """
    import figure_style as fs

    titles = ("Weak dependence: both estimates recover the biases",
              f"Biases {STRONGER:g} times as strong: some Bethe estimates are off")
    fig, axes = fs.new_figure(ncols=2)
    for ax, name, (planted, pseudolikelihood, bethe) in zip(axes, titles, panels):
        # Where the two estimates agree, the smaller mark sits inside the larger one
        ax.plot(planted.tolist(), pseudolikelihood.tolist(), color=fs.BLUE,
                label="maximum pseudolikelihood", **{**fs.POINTS, "markersize": 9.5})
        ax.plot(planted.tolist(), bethe.quadratic.tolist(), color=fs.VERMILLION,
                label="Bethe inverse", **{**fs.POINTS, "markersize": 4.8, "markeredgewidth": 0.7})
        # A capped edge is ringed and named: its bias is a bound, not an estimate
        for x, y in zip(planted[bethe.capped].tolist(), bethe.quadratic[bethe.capped].tolist()):
            ax.plot([x], [y], linestyle="none", marker="o", markersize=15,
                    markerfacecolor="none", markeredgecolor=fs.MUTED, markeredgewidth=1.2)
            ax.annotate("capped", xy=(x, y), xytext=(12, 0), textcoords="offset points",
                        va="center", fontsize=9, color=fs.MUTED)
        fs.style(ax)
        fs.identity_line(ax)
        ax.set_xlabel("true quadratic bias")
        ax.set_ylabel("estimated quadratic bias")
        fs.title(ax, name)
        fs.legend(ax, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    fs.save(fig, outdir, "models_sampler_free_fits.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", default=None,
                        help="directory for the figure of the models guide (default: none)")
    args = parser.parse_args()
    run(outdir=args.outdir)
