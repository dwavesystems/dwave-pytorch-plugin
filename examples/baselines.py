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
"""Moment-matched baselines against a synthetic sample, scored by interaction order.

The script draws a 12-spin dichotomized Gaussian with zero means (the family of
``DichotomizedGaussian`` itself), fits every baseline of ``BASELINES`` on one sample, builds the
*spin-space match* (the sample's spin mean and covariance fed to the family's sampler as if they
were the latent parameters, a natural but wrong moment match), scores everything with an
``Evaluator`` against an independent sample, and prints the captured fraction of the data's
distance from uniform at the Gaussian kernel and at interaction orders 2 and 4. With
``--outdir`` it also draws the two figures of ``docs/baselines.md``: ``link_function.png`` (the
family's link function and what each match realizes) and ``captured_by_order.png`` (the captured
fraction by interaction order).

The script then fits the three baselines to data outside that family: noisy copies of four
patterns of 12 spins, the data of ``examples/restricted_boltzmann_machine.py``. It prints what
each baseline keeps of them: the means of the spins, their pairwise correlations, and how far a
drawn row is from the nearest pattern. This part is the long form of the section "Baselines" of
the models guide, ``dwave/plugins/torch/models/README.md``, and with ``--outdir`` it draws the
figure of that section, ``models_baselines.png``. The figures need ``matplotlib``. Offline,
under a minute on a CPU::

    python examples/baselines.py [--outdir docs/media]
"""
import argparse
import math

import torch

from dwave.plugins.torch.evaluation import Evaluator
from dwave.plugins.torch.models import BASELINES


def sign_of_gaussian(mean: torch.Tensor, corr: torch.Tensor, n: int) -> torch.Tensor:
    """``n`` rows of ``sign(mean + L eps)``, ``L L^T = corr``: the family's definition, written out.

    The synthetic truth is drawn this way from known latent parameters, and the spin-space foil
    by feeding it the spin mean and covariance instead.
    """
    chol = torch.linalg.cholesky(corr.double())
    latent = torch.randn(n, mean.shape[0], dtype=torch.float64) @ chol.mT + mean.double()
    return torch.where(latent >= 0, 1.0, -1.0).to(torch.float64)


def run(outdir: str | None = None) -> dict:
    """Fit and score the baselines on a synthetic sample, then fit them to noisy copies of four
    patterns; draw the figures when ``outdir`` is given.

    Args:
        outdir (str, optional): Directory for the three figures, or ``None`` to print only.

    Returns:
        dict: Per model, the ``scores``/``se`` of ``Evaluator.score`` and the data's own
        ``uniform``/``uniform_se`` reference.
    """
    dim, rows, block_size = 12, 32768, 2048
    loadings = torch.randn(dim, 3, dtype=torch.float64) / math.sqrt(3)
    covariance = 0.6 * loadings @ loadings.mT + 0.4 * torch.eye(dim, dtype=torch.float64)
    scale = covariance.diagonal().sqrt()
    latent_corr = covariance / scale[:, None] / scale[None, :]
    zero = torch.zeros(dim, dtype=torch.float64)
    x_fit, x_ref = (sign_of_gaussian(zero, latent_corr, rows) for _ in range(2))
    evaluator = Evaluator(x_ref, block_size=block_size)

    draws = {}
    for name, make in BASELINES.items():
        model = make(dim)
        model.fit(x_fit)
        draws[name] = model.sample(rows)  # float32 spins: the evaluator casts them
    # The foil: the spin mean and covariance passed off as latent parameters (rho = r)
    draws["spin-space"] = sign_of_gaussian(x_fit.mean(0), torch.cov(x_fit.mT), rows)

    data, data_se = evaluator.uniform_score()
    print(f"synthetic dichotomized Gaussian, dim={dim}, rows={rows} (zero means): captured")
    print("fraction of the data's distance from uniform at gaussian / order 2 / order 4")
    print("(1 = all of the data's structure, 0 = none)")
    results = {}
    for name, draw in draws.items():
        scores, se = evaluator.score(draw)
        results[name] = {"scores": scores, "se": se, "uniform": data, "uniform_se": data_se}
        captured = [1 - float(scores[k] / data[k]) for k in (0, 2, 4)]
        print(f"  {name:12s} {captured[0]:6.3f} / {captured[1]:6.3f} / {captured[2]:6.3f}")
    if outdir is not None:
        render_figures(results, outdir)
    # Last, so that the random numbers of the part above are the same with and without it
    run_patterns(outdir)
    return results


def run_patterns(outdir: str | None = None) -> dict:
    """Fit every baseline to noisy copies of four patterns and print what each one keeps.

    Args:
        outdir (str, optional): Directory for the figure, or ``None`` to print the table only.

    Returns:
        dict: Per baseline, the largest gap between a mean spin of its draws and of the data,
        the largest gap between a pairwise correlation of its draws and of the data, and the
        mean share of the spins of a drawn row that differ from the nearest pattern; under
        ``"data"``, that share for the data.
    """
    # The data of examples/restricted_boltzmann_machine.py: 4000 copies of four random patterns
    # of 12 spins, each spin flipped with probability 0.1
    generator = torch.Generator().manual_seed(0)
    patterns = 2.0 * torch.randint(0, 2, (4, 12), generator=generator) - 1
    flips = 1 - 2.0 * (torch.rand(4000, 12, generator=generator) < 0.1)
    data = patterns[torch.randint(0, 4, (4000,), generator=generator)] * flips

    def distance(spins: torch.Tensor) -> float:
        """Mean share of the spins of a row that differ from the nearest pattern."""
        return float((spins[:, None, :] != patterns).float().mean(-1).min(-1).values.mean())

    correlations = {"data": torch.corrcoef(data.T)}
    kept = {"data": distance(data)}
    print("\nnoisy copies of four patterns, 12 spins, 4000 rows: largest gap to the data of a")
    print("mean spin / of a pairwise correlation / distance of a row from the nearest pattern")
    for name, baseline_class in BASELINES.items():
        baseline = baseline_class(12)  # the number of spins
        baseline.fit(data)
        samples = baseline.sample(4000, generator=generator)
        correlations[name] = torch.corrcoef(samples.T)
        gap_mean = float((samples.mean(0) - data.mean(0)).abs().max())
        gap_correlation = float((correlations[name] - correlations["data"]).abs().max())
        kept[name] = (gap_mean, gap_correlation, distance(samples))
        print(f"  {name:12s} {gap_mean:5.2f} / {gap_correlation:5.2f} / {kept[name][2]:5.2f}")
    print(f"  {'the data':12s}     - /     - / {kept['data']:5.2f}")
    gaussian = baseline  # the dichotomized Gaussian, the only baseline that records its fit
    # It fits each pair on its own and then shifts its correlations, those of the Gaussian vector
    # behind the signs, until the pairwise fits agree with each other. A clean fit shifts nothing
    info = gaussian.fit_info
    largest = float((correlations["data"] - torch.eye(12)).abs().max())
    print(f"dichotomized Gaussian: the projection ran for {info['projection_iterations']} sweeps "
          f"and moved a latent correlation by at most {info['projection_max_change']:.3f}; the "
          f"largest correlation of two spins in the data is {largest:.2f}")
    if outdir is not None:
        render_correlations(correlations, outdir)
    return kept


def render_figures(results: dict, outdir: str) -> None:
    """Draw the two figures of ``docs/baselines.md``: the link function and the captured fractions.

    Args:
        results (dict): Per model, the ``scores``/``se`` and the data's ``uniform``/``uniform_se``
            reference, as :func:`run` assembles them; the keys ``"dichotomized"`` and
            ``"spin-space"`` are drawn.
        outdir (str): Directory to write ``link_function.png`` and ``captured_by_order.png`` into.
    """
    import os

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(outdir, exist_ok=True)
    ink, muted, grid = "#222222", "#666666", "#DDDDDD"
    orange, violet, blue = "#E69F00", "#4a3aa7", "#0072B2"

    def style(ax) -> None:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(True, color=grid, linewidth=0.6)
        ax.set_axisbelow(True)

    # Figure 1: the link function and the two matches
    rho = torch.linspace(-1, 1, 401)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    style(axes[0])
    axes[0].plot(rho, rho, color=muted, linestyle="--", linewidth=1.2, label="identity")
    axes[0].plot(rho, 2 / math.pi * torch.asin(rho), color=blue, linewidth=2,
                 label="spin correlation r = (2/π) arcsin ρ")
    axes[0].set_xlabel("latent correlation ρ", color=ink)
    axes[0].set_ylabel("spin correlation r", color=ink)
    axes[0].legend(frameon=False, fontsize=9)
    style(axes[1])
    r = torch.linspace(-1, 1, 401)
    axes[1].plot(r, r, color=violet, linewidth=2, label="tetrachoric match: ρ = sin(πr/2)")
    axes[1].plot(r, 2 / math.pi * torch.asin(r), color=orange, linewidth=2, linestyle="-.",
                 label="spin-space match: ρ = r")
    axes[1].set_xlabel("target spin correlation r", color=ink)
    axes[1].set_ylabel("realized spin correlation", color=ink)
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("The dichotomized-Gaussian link and what each moment match realizes", color=ink)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "link_function.png"), dpi=140)
    plt.close(fig)

    # Figure 2: captured fraction by order on the synthetic sample
    ref = results["dichotomized"]  # every result shares the data reference
    orders = [k for k in range(1, 9) if float(ref["uniform"][k]) >= 3 * float(ref["uniform_se"][k])]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    style(ax)
    series = (("spin-space", orange, "D", "-."), ("dichotomized", violet, "^", "-"))
    labels = {
        "spin-space": "spin-space match: sign(mean + L ε) with the spin mean and covariance, ρ = r",
        "dichotomized": "tetrachoric match: DichotomizedGaussian.fit",
    }
    for name, color, marker, linestyle in series:
        res = results[name]
        captured = [1 - float(res["scores"][k] / res["uniform"][k]) for k in orders]
        err = [2 * abs(float(res["se"][k] / res["uniform"][k])) for k in orders]
        ax.errorbar(orders, captured, yerr=err, color=color, marker=marker, linestyle=linestyle,
                    linewidth=2, markersize=6, capsize=3, label=labels[name])
    even = [k for k in orders if k % 2 == 0]
    ax.plot(even, [1 - (1 - (2 / math.pi) ** (k / 2)) ** 2 for k in even], color=muted,
            marker="x", linestyle=":", linewidth=1.2,
            label="heuristic 1 − (1 − (2/π)^(k/2))² for the spin-space match")
    ax.set_xticks(orders)
    ax.axhline(1.0, color=grid, linewidth=0.8)
    ax.set_xlabel("interaction order k", color=ink)
    ax.set_ylabel("captured fraction of the data's order-k weight", color=ink)
    ax.set_ylim(-0.1, 1.15)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("Synthetic dichotomized Gaussian, 12 spins, zero means: the resolved orders",
                 color=ink, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "captured_by_order.png"), dpi=140)
    plt.close(fig)
    print(f"wrote {outdir}/link_function.png and {outdir}/captured_by_order.png")


def render_correlations(correlations: dict, outdir: str) -> None:
    """Draw ``models_baselines.png``: the pairwise correlations of the pattern data, of draws of
    independent spins at the data's means and of draws of the dichotomized Gaussian.

    Args:
        correlations (dict): The correlation matrices of the data and of the draws of every
            baseline, as :func:`run_patterns` assembles them; the keys ``"data"``,
            ``"bernoulli"`` and ``"dichotomized"`` are drawn.
        outdir (str): Directory to write the figure into.
    """
    import figure_style as fs

    pictures = (("data", "Correlations in the data"),
                ("bernoulli", "Independent spins: none kept"),
                ("dichotomized", "Dichotomized Gaussian: kept"))
    fig, axes = fs.new_figure(ncols=3, height=3.2, sharey=True)
    for ax, (name, text) in zip(axes, pictures):
        image = ax.imshow(correlations[name].numpy(), cmap=fs.DIVERGING, vmin=-1, vmax=1,
                          interpolation="nearest")
        fs.style(ax, grid=False)
        fs.title(ax, text)
        ax.set_xticks(range(0, correlations[name].shape[0], 2))
        ax.set_yticks(range(0, correlations[name].shape[0], 2))
        ax.set_xlabel("spin")
    axes[0].set_ylabel("spin")
    colorbar = fig.colorbar(image, ax=axes, shrink=0.9)
    colorbar.set_label("correlation of two spins", color=fs.INK, fontsize=9)
    colorbar.ax.tick_params(colors=fs.MUTED, labelcolor=fs.INK, labelsize=9)
    colorbar.outline.set_visible(False)
    fs.save(fig, outdir, "models_baselines.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", default=None,
                        help="directory for the three figures (default: none)")
    args = parser.parse_args()
    torch.manual_seed(0)
    run(args.outdir)
