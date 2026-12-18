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

The script builds a *teacher*, a Boltzmann machine on a 4-by-4 grid with known biases (the
teacher of ``examples/quickstart.py``), and draws 20,000 samples of it with a ``BlockSampler``.
Two estimators then recover the biases from the samples alone. Maximum pseudolikelihood
(``fit_pseudolikelihood``) is a convex optimization: no sampler is involved. The Bethe inverse
(``fit_bethe``) is a closed form in the means and covariances of the samples. The script scores
both estimates on held-out samples. It then draws samples of the teacher at inverse temperature
2 and recovers that inverse temperature with ``fit_inverse_temperature``, with a standard error,
as one estimates the effective inverse temperature of a quantum annealer from its reads.

The script then repeats the two fits on a copy of the teacher whose quadratic biases are three
times as strong, with the same linear biases. Block-Gibbs chains mix slowly at such biases, so
the copy is sampled exactly, by enumerating its 65,536 configurations. Maximum pseudolikelihood
still recovers the biases. The Bethe inverse, an approximation on a graph with loops, does not:
some of its estimates are too strong, others too weak, and an edge whose equation has no
solution is given a bound and flagged.

Last, the script fits a copy with quadratic biases five times as strong. There the samples no
longer determine the estimate: it is off by up to 8.5. The fit warns, because it finds both of
the signs that it looks for. Its result carries them in the fields ``predicted`` and
``max_abs_bias``. An ``l2`` penalty bounds the estimate. The signs are hints, not proofs: an
undetermined estimate can show neither, and a determined one can show the first (see
``fit_pseudolikelihood``).

The script is the long form of the section "Fit without a sampler" of the models guide,
``dwave/plugins/torch/models/README.md``. With ``--outdir`` it draws the figure of that section,
``models_sampler_free_fits.png``, which needs ``matplotlib``. Offline, a few seconds on a CPU::

    python examples/pseudolikelihood.py [--outdir docs/media]
"""
import argparse
import itertools
import math
import warnings

import networkx as nx
import torch

from dwave.plugins.torch.bethe import fit_bethe
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.pseudolikelihood import (
    fit_inverse_temperature,
    fit_pseudolikelihood,
    negative_log_pseudolikelihood,
)
from dwave.plugins.torch.samplers import BlockSampler

STRONGER = 3.0  # factor on the quadratic biases of the strongly coupled copy
STRONGEST = 5.0  # factor at which the samples no longer determine the estimate


def exact_samples(model, num_samples: int, beta: float = 1.0, generator=None) -> torch.Tensor:
    """Samples of the Boltzmann distribution of a small model at inverse temperature ``beta``,
    by enumerating its configurations."""
    configurations = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=model.n_nodes)))
    with torch.no_grad():
        # In float64: a draw then does not depend on how the last digit of an energy rounds
        energies = model.energy(
            configurations.double(),
            linear=model.linear.double(),
            quadratic=model.quadratic.double(),
        )
        probabilities = torch.softmax(-beta * energies, 0)
    rows = torch.multinomial(probabilities, num_samples, replacement=True, generator=generator)
    return configurations[rows]


def run(num_samples: int = 20_000, seed: int = 0, outdir: str | None = None) -> dict:
    """Fit a teacher's biases to its samples by maximum pseudolikelihood and by the Bethe
    inverse, and estimate the inverse temperature of its samples.

    Args:
        num_samples (int): Samples that each fit of the biases is given.
        seed (int): Seed of the teacher's biases; the samplers are seeded with ``seed``,
            ``seed + 1`` and ``seed + 2``.
        outdir (str, optional): Directory for the figure, or ``None`` to print only.

    Returns:
        dict: The pseudolikelihood fit with its diagnostics, the Bethe estimate, the largest
        errors of the quadratic biases of both, on the teacher and on its strongly coupled
        copy, the two estimates of an inverse temperature, and the two fits of the copy that the
        samples do not determine, without (``"undetermined"``) and with a penalty
        (``"bounded"``).
    """
    generator = torch.Generator().manual_seed(seed)
    graph = nx.grid_2d_graph(4, 4)  # 16 nodes and 24 edges
    teacher = GraphRestrictedBoltzmannMachine(
        graph.nodes,
        graph.edges,
        linear=0.3 * torch.randn(16, generator=generator),
        quadratic=0.5 * torch.randn(24, generator=generator),
    )
    # Stand-in for your data: samples of this model with known biases, and 5000 held out. One
    # chain per row, after 100 sweeps at the sampler's default inverse temperature, 1
    data = BlockSampler(teacher, num_chains=num_samples, seed=seed).sample(sweeps=100)
    held_out = BlockSampler(teacher, num_chains=5000, seed=seed + 1).sample(sweeps=100)

    def largest_error(estimate: torch.Tensor, planted: torch.Tensor) -> float:
        """The largest absolute difference between estimated and planted biases."""
        return float((estimate.detach() - planted.detach()).abs().max())

    # 1. Maximum pseudolikelihood: a function of a graph and data. A fresh model serves as the
    # graph, and its setters then take the estimate, cast to the dtype of the model
    model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
    fit = fit_pseudolikelihood(model, data)
    model.set_linear(fit.linear)
    model.set_quadratic(fit.quadratic)
    error_linear = largest_error(model.linear, teacher.linear)
    error_quadratic = largest_error(model.quadratic, teacher.quadratic)
    print(f"Maximum pseudolikelihood: {fit.nlpl:.4f} nats per configuration after "
          f"{fit.n_iterations} L-BFGS iterations, converged={fit.converged}")
    print(f"  largest error of a linear bias {error_linear:.4f}, of a quadratic bias "
          f"{error_quadratic:.4f}")

    # 2. The Bethe inverse: every bias in closed form; the function returns the estimate and
    # leaves the model as it is
    bethe = fit_bethe(model, data)
    error_bethe = largest_error(bethe.quadratic, teacher.quadratic)
    print(f"Bethe inverse: largest error of a linear bias "
          f"{largest_error(bethe.linear, teacher.linear):.4f}, of a quadratic bias "
          f"{error_bethe:.4f}; {int(bethe.capped.sum())} of {model.n_edges} edges capped")

    # Both estimates, and the planted biases, scored on held-out samples: smaller is better
    with torch.no_grad():
        scores = dict(
            pseudolikelihood=float(negative_log_pseudolikelihood(model, held_out)),
            bethe=float(negative_log_pseudolikelihood(
                model, held_out, linear=bethe.linear, quadratic=bethe.quadratic)),
            planted=float(negative_log_pseudolikelihood(teacher, held_out)),
        )
    print("Negative log-pseudolikelihood of held-out samples, in nats per configuration: "
          + ", ".join(f"{name} {value:.4f}" for name, value in scores.items()))

    # 3. The inverse temperature: the planted biases are held fixed, and the samples are drawn
    # at inverse temperature 2
    beta_true = 2.0
    sampler = BlockSampler(teacher, num_chains=5000, beta=beta_true, seed=seed + 2)
    cold = sampler.sample(sweeps=200)
    estimate = fit_inverse_temperature(teacher, cold)
    print(f"Inverse temperature of samples drawn at {beta_true}: {float(estimate.beta):.4f} "
          f"± {float(estimate.standard_error):.4f}, converged={bool(estimate.converged)}")
    # Against the fitted model, the training data are at unit inverse temperature, up to the
    # rounding of the estimate to the model's float32 parameters
    own = fit_inverse_temperature(model, data)
    print(f"Inverse temperature of the training data under the fitted model: "
          f"{float(own.beta):.6f}")

    # The same two fits where the spins depend on each other strongly: a copy of the teacher
    # model with stronger quadratic biases, sampled exactly
    strong = GraphRestrictedBoltzmannMachine(
        graph.nodes,
        graph.edges,
        linear=teacher.linear.detach(),
        quadratic=STRONGER * teacher.quadratic.detach(),
    )
    strong_data = exact_samples(strong, num_samples, generator=generator)
    strong_fit = fit_pseudolikelihood(strong, strong_data)  # the model serves as the graph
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
    # How many of the other Bethe estimates are as close as every pseudolikelihood estimate is
    others = (strong_bethe.quadratic - strong.quadratic.detach().double())[~capped].abs()
    far = others[others > error_strong]
    off = (f"; the other {far.numel()} are off by {float(far.min()):.2f} to "
           f"{float(far.max()):.2f}") if far.numel() else ""
    print(f"  of these other {others.numel()} Bethe estimates, {others.numel() - far.numel()} "
          f"are within {error_strong:.2f} of the planted bias{off}")
    # The pseudolikelihood fit did not warn: neither of its two signs of an undetermined
    # estimate is present. No spin sits where its neighbours put it in every row, and the
    # largest bias is below 0.5 * log(num_samples), the largest that a spin without neighbours
    # can get from that many rows
    bound = 0.5 * math.log(num_samples)
    print(f"  maximum pseudolikelihood: {int(strong_fit.predicted.sum())} spins predicted by "
          f"their neighbours in every row, largest absolute bias {strong_fit.max_abs_bias:.2f} "
          f"against a bound of {bound:.2f}")

    # Five times as strong: the samples no longer determine the estimate, and here the fit warns.
    # A penalty bounds the estimate; l2 = 1 / num_samples weighs like one more row
    strongest = GraphRestrictedBoltzmannMachine(
        graph.nodes,
        graph.edges,
        linear=teacher.linear.detach(),
        quadratic=STRONGEST * teacher.quadratic.detach(),
    )
    strongest_data = exact_samples(strongest, num_samples, generator=generator)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        undetermined = fit_pseudolikelihood(strongest, strongest_data)
    bounded = fit_pseudolikelihood(strongest, strongest_data, l2=1 / num_samples)
    error_strongest = largest_error(undetermined.quadratic, strongest.quadratic.double())
    error_bounded = largest_error(bounded.quadratic, strongest.quadratic.double())
    print(f"Quadratic biases {STRONGEST:g} times as strong: largest error of a quadratic bias "
          f"{error_strongest:.2f} by maximum pseudolikelihood, converged={undetermined.converged}; "
          f"{int(undetermined.predicted.sum())} spin predicted by its neighbours in every row, "
          f"largest absolute bias {undetermined.max_abs_bias:.2f} against a bound of {bound:.2f}")
    for warning in caught:
        print(f"  the fit warned: {warning.message}")
    print(f"  with l2 = 1 / num_samples: largest error of a quadratic bias {error_bounded:.2f}, "
          f"largest absolute bias {bounded.max_abs_bias:.2f}")

    if outdir is not None:
        render_fits(
            [(teacher.quadratic.detach(), model.quadratic.detach(), bethe),
             (strong.quadratic.detach(), strong_fit.quadratic, strong_bethe)],
            outdir,
        )
    return dict(fit=fit, bethe=bethe, error_linear=error_linear, error_quadratic=error_quadratic,
                error_bethe=error_bethe, scores=scores, inverse_temperature=estimate,
                own_inverse_temperature=own, error_strong=error_strong,
                error_strong_bethe=error_strong_bethe, strong_bethe=strong_bethe,
                strong_fit=strong_fit, undetermined=undetermined, bounded=bounded)


def render_fits(panels: list, outdir: str) -> None:
    """Draw ``models_sampler_free_fits.png``: the estimated against the planted quadratic biases
    for both estimators, on the teacher and on its strongly coupled copy.

    Args:
        panels (list): Per model, the planted quadratic biases, their estimate by maximum
            pseudolikelihood and the ``BetheFit`` of the Bethe inverse.
        outdir (str): Directory to write the figure into.
    """
    import figure_style as fs

    titles = ("The teacher's biases: both estimates recover them",
              f"Quadratic biases × {STRONGER:g}: some Bethe estimates are off")
    fig, axes = fs.new_figure(ncols=2)
    for ax, name, (planted, pseudolikelihood, bethe) in zip(axes, titles, panels):
        # Where the two estimates agree, the smaller mark sits inside the larger one
        ax.plot(planted.tolist(), pseudolikelihood.tolist(), color=fs.BLUE,
                label="maximum pseudolikelihood", **{**fs.POINTS, "markersize": 9.5})
        ax.plot(planted.tolist(), bethe.quadratic.tolist(), color=fs.VERMILLION,
                label="Bethe inverse", **{**fs.POINTS, "markersize": 4.8, "markeredgewidth": 0.7})
        # A capped edge is ringed and named: its bias is a bound, not an estimate
        capped = zip(planted[bethe.capped].tolist(), bethe.quadratic[bethe.capped].tolist())
        for true_bias, bound in capped:
            ax.plot([true_bias], [bound], linestyle="none", marker="o", markersize=15,
                    markerfacecolor="none", markeredgecolor=fs.MUTED, markeredgewidth=1.2)
            ax.annotate("capped", xy=(true_bias, bound), xytext=(12, 0),
                        textcoords="offset points", va="center", fontsize=9, color=fs.MUTED)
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
