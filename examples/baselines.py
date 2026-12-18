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
"""Moment-matched baselines against synthetic data, scored by interaction order.

The script draws data from a 12-spin dichotomized Gaussian with zero means (the family of
``DichotomizedGaussian`` itself), fits every baseline of ``BASELINES`` to them, builds the
*spin-space match* (the data's spin mean and covariance fed to the family's sampler as if they
were the latent parameters, a natural but wrong moment match), scores everything with an
``Evaluator`` against a reference drawn independently, and prints the captured share of the
data's own score (``captured_share``) at the Gaussian kernel and at interaction orders 2 and 4.
The data's own score is the score of the reference against the uniform distribution, the term
of the evaluation guide. With ``--outdir`` it also draws the two figures of ``docs/baselines.md``:
``link_function.png`` (the family's link function and what each match realizes) and
``captured_by_order.png`` (the captured share by interaction order, with its standard error).

The script then fits the three baselines to data outside that family: noisy copies of four
patterns of 12 spins, the data of ``examples/restricted_boltzmann_machine.py``. It prints what
each baseline keeps of them: the means of the spins, their pairwise correlations, and how far a
drawn row is from the nearest pattern. This part is the long form of the section "Baselines" of
the models guide, ``dwave/plugins/torch/models/README.md``, and with ``--outdir`` it draws the
figure of that section, ``models_baselines.png``. The figures need ``matplotlib``. Offline,
under a minute on a CPU::

    python examples/baselines.py [--outdir docs/media]

After each fit of the dichotomized Gaussian the script reads its record, ``fit_info``. The fit
to the synthetic data is clean: the model matches every pairwise table. The fit to the
patterns is not, and it warns: no Gaussian vector has all the pairwise tables of these data, so
the model moved its correlations by more than sampling noise explains. The script prints the
warning with the record.
"""
import argparse
import math
import warnings

import torch

from dwave.plugins.torch.evaluation import Evaluator, captured_share
from dwave.plugins.torch.models import BASELINES

# A fit of the dichotomized Gaussian is clean, and matches every pairwise table of the data,
# when these four counts of its record are zero (docs/baselines.md, "Diagnostics: fit_info")
CLEAN_FIT_COUNTS = (
    "constant_columns", "boundary_pairs", "nonconverged_pairs", "projection_iterations"
)


def describe_fit(info: dict) -> str:
    """One line on the record of a fit of the dichotomized Gaussian: clean, or what it counts."""
    counts = {key: info[key] for key in CLEAN_FIT_COUNTS if info[key]}
    if not counts:
        return (
            "a clean fit, fit_info counts no single-sign column, capped pair or projection "
            "iteration"
        )
    return f"not a clean fit, fit_info counts {counts}"


def sign_of_gaussian(mean: torch.Tensor, corr: torch.Tensor, num_samples: int) -> torch.Tensor:
    """``num_samples`` rows of ``sign(mean + L eps)``, ``L L^T = corr``: the family's definition,
    written out.

    The synthetic truth is drawn this way from known latent parameters, and the spin-space foil
    by feeding it the spin mean and covariance instead.
    """
    chol = torch.linalg.cholesky(corr.double())
    noise = torch.randn(num_samples, mean.shape[0], dtype=torch.float64)
    latent = noise @ chol.mT + mean.double()
    return torch.where(latent >= 0, 1.0, -1.0).to(torch.float64)


def run(outdir: str | None = None) -> dict:
    """Fit and score the baselines on synthetic data, then fit them to noisy copies of four
    patterns; draw the figures when ``outdir`` is given.

    Args:
        outdir (str, optional): Directory for the three figures, or ``None`` to print only.

    Returns:
        dict: ``"scores"``, the record of ``Evaluator.blocked`` for the three baselines and the
        spin-space match; ``"share"`` and ``"standard_error"``, their captured shares and the
        standard errors of these, one row per model and one column per kernel; and
        ``"own_score"``, the record of ``Evaluator.uniform_score``: the data's own score, that
        of the reference against the uniform distribution.
    """
    dim, rows, block_size = 12, 32768, 2048
    loadings = torch.randn(dim, 3, dtype=torch.float64) / math.sqrt(3)
    covariance = 0.6 * loadings @ loadings.mT + 0.4 * torch.eye(dim, dtype=torch.float64)
    scale = covariance.diagonal().sqrt()
    latent_corr = covariance / scale[:, None] / scale[None, :]
    zero = torch.zeros(dim, dtype=torch.float64)
    # The data that the baselines are fitted to, and the reference that their samples are scored
    # against: two independent draws of the same law
    data, reference = (sign_of_gaussian(zero, latent_corr, rows) for _ in range(2))
    evaluator = Evaluator(reference, block_size=block_size)

    samples = {}
    for name, make in BASELINES.items():
        model = make(dim)
        model.fit(data)
        samples[name] = model.sample(rows)  # float32 spins: the evaluator casts them
    gaussian_fit = model.fit_info  # the dichotomized Gaussian, the only baseline with a record
    # The foil: the spin mean and covariance passed off as latent parameters (rho = r)
    samples["spin-space"] = sign_of_gaussian(data.mean(0), torch.cov(data.mT), rows)

    # All samples are scored against the same 16 blocks of the reference. The record holds the
    # scores of every block, and captured_share reads them against the data's own score on the
    # same blocks, the score of the reference against the uniform distribution: 1 - score / own
    # score, with its standard error
    result = evaluator.blocked(samples)
    # (4, dim + 1) each: a row per model, a column per kernel
    share, standard_error = captured_share(result)
    print(f"synthetic dichotomized Gaussian, dim={dim}, rows={rows} (zero means): captured")
    print("share of the data's own score at gaussian / order 2 / order 4")
    print("(1 = all of the data's structure, 0 = none)")
    for name, row in zip(result.names, share):
        print(f"  {name:12s} {row[0]:6.3f} / {row[2]:6.3f} / {row[4]:6.3f}")
    # Read the record before trusting the dichotomized row: only a clean fit matches every pair
    print(f"dichotomized Gaussian: {describe_fit(gaussian_fit)}")
    # The data's own score, with its standard errors
    own_score = evaluator.uniform_score()
    if outdir is not None:
        render_figures(result.names, share, standard_error, own_score, outdir)
    # Last, so that the random numbers of the part above are the same with and without it
    run_patterns(outdir)
    return {
        "scores": result, "share": share, "standard_error": standard_error, "own_score": own_score
    }


def run_patterns(outdir: str | None = None) -> dict:
    """Fit every baseline to noisy copies of four patterns and print what each one keeps, then
    the record of the fit of the dichotomized Gaussian and the warning it raised.

    Args:
        outdir (str, optional): Directory for the figure, or ``None`` to print the table only.

    Returns:
        dict: Per baseline, the largest gap between a mean spin of its samples and of the data,
        the largest gap between a pairwise correlation of its samples and of the data, and the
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
    fit_warnings = []
    for name, baseline_class in BASELINES.items():
        baseline = baseline_class(12)  # the number of spins
        # A fit of the dichotomized Gaussian warns when it could not match the data's pairs:
        # collect the warnings and print them below, beside the record of the fit
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            baseline.fit(data)
        fit_warnings += [str(warning.message) for warning in caught]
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
    print(f"dichotomized Gaussian: {describe_fit(info)}")
    print(f"  the projection ran for {info['projection_iterations']} iterations "
          f"and moved a latent correlation by at most {info['projection_max_change']:.3f}; the "
          f"largest correlation of two spins in the data is {largest:.2f}")
    for message in fit_warnings:
        print(f"  the fit warned: {message}")
    if outdir is not None:
        render_correlations(correlations, outdir)
    return kept


def render_figures(
    names: tuple, share: torch.Tensor, standard_error: torch.Tensor, own_score, outdir: str
) -> None:
    """Draw the two figures of ``docs/baselines.md``: the link function and the captured shares.

    Args:
        names (tuple): The names of the scored models, as :func:`run` assembles them; the models
            ``"dichotomized"`` and ``"spin-space"`` are drawn.
        share (torch.Tensor): Their captured shares, one row per model and one column per kernel,
            the columns from 1 on being the interaction orders.
        standard_error (torch.Tensor): The standard errors of the shares, in the same layout.
        own_score: The record of ``Evaluator.uniform_score``: the data's own score, with its
            standard error. Its entry at order k is the data's weight at that order, the word of
            the figure.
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

    # Figure 2: captured share by order on the synthetic data, at the orders where the data's
    # own score stands three of its standard errors above zero
    orders = [
        k for k in range(1, 9)
        if float(own_score.scores[0, k]) >= 3 * float(own_score.standard_errors[0, k])
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    style(ax)
    series = (("spin-space", orange, "D", "-."), ("dichotomized", violet, "^", "-"))
    labels = {
        "spin-space": "spin-space match: sign(mean + L ε) with the spin mean and covariance, ρ = r",
        "dichotomized": "tetrachoric match: DichotomizedGaussian.fit",
    }
    for name, color, marker, linestyle in series:
        row = names.index(name)
        captured = [float(share[row, k]) for k in orders]
        # The bars are two standard errors of the share
        bars = [2 * float(standard_error[row, k]) for k in orders]
        ax.errorbar(orders, captured, yerr=bars, color=color, marker=marker, linestyle=linestyle,
                    linewidth=2, markersize=6, capsize=3, label=labels[name])
    even = [k for k in orders if k % 2 == 0]
    ax.plot(even, [1 - (1 - (2 / math.pi) ** (k / 2)) ** 2 for k in even], color=muted,
            marker="x", linestyle=":", linewidth=1.2,
            label="heuristic 1 − (1 − (2/π)^(k/2))² for the spin-space match")
    ax.set_xticks(orders)
    ax.axhline(1.0, color=grid, linewidth=0.8)
    ax.set_xlabel("interaction order k", color=ink)
    ax.set_ylabel("captured share of the data's order-k weight", color=ink)
    ax.set_ylim(-0.1, 1.3)  # room for the error bar of the highest resolved order
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("Synthetic dichotomized Gaussian, 12 spins, zero means: the resolved orders",
                 color=ink, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "captured_by_order.png"), dpi=140)
    plt.close(fig)
    print(f"wrote {outdir}/link_function.png and {outdir}/captured_by_order.png")


def render_correlations(correlations: dict, outdir: str) -> None:
    """Draw ``models_baselines.png``: the pairwise correlations of the pattern data, of samples
    of independent spins at the data's means and of samples of the dichotomized Gaussian.

    Args:
        correlations (dict): The correlation matrices of the data and of the samples of every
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
