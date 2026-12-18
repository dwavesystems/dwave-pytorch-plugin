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
"""Evaluating generative models of spins by interaction order, on samples of a Boltzmann machine.

The script runs two examples in turn.

The first is the example of ``dwave/plugins/torch/evaluation/README.md``, step for step. The data
are samples of a Boltzmann machine with random biases on a 4-by-4 grid, 16 spins (the *teacher*),
drawn by a ``BlockSampler`` with one chain per row. A second Boltzmann machine is fit to a
training split by maximum pseudolikelihood, and the script reads whether that fit converged. An
``Evaluator`` holds a test split and scores samples of that model and of the three baselines of
``dwave.plugins.torch.models``. The script reads ``fit_info``, the record of the dichotomized
Gaussian's fit, which says whether that baseline matches the data's pairwise tables. It prints
the share of the data's structure that each candidate captures and how far the orders can be
read, compares candidates block by block, calibrates the headline kernel, scores one candidate
under kernels of its own, checks the differentiable loss against the evaluator's score and
takes one training step against the training split. With ``--outdir`` it draws the README's
three figures: ``evaluation_scores.png`` (the captured shares), ``evaluation_by_order.png``
(the scores by interaction order) and ``evaluation_calibration.png`` (which orders the
calibration keeps).

The second is the worked example of ``docs/evaluation.md``. The data are samples of a
graph-restricted Boltzmann machine on a random 4-regular graph of 48 nodes with random biases
(the *teacher*), drawn by a ``BlockSampler`` with one chain per row swept long enough to mix, and
cut into a training, a validation and a test split. An ``Evaluator`` holds the test split, and
four candidates are scored against it: the two moment-matched baselines of
``dwave.plugins.torch.models`` fit on the training split (independent spins at the data's means,
and the dichotomized Gaussian fitted to its means and pairwise tables); a *student*, a
Boltzmann machine on the teacher's graph trained on the training split for a few steps of
persistent contrastive divergence; and a fresh, independent sample of the teacher itself, which
reproduces the data's law and therefore reads at the noise floor. The script reports the fit of
the dichotomized Gaussian from ``fit_info``, together with any warning of the fit. It prints the
captured shares, calibrates the headline kernel on the training and validation splits,
prints the captured shares under that headline, evaluates the differentiable training loss
once, and, with ``--outdir``, draws the three figures of ``docs/evaluation.md``:
``fourier_weights.png`` (every order), ``fourier_weights_low.png`` (the first 12 orders) and
``kernel_spectra.png`` (which orders each fixed kernel can see).

The package draws no figure itself. The two plots of results that the documents use are the
functions ``render_by_order`` and ``render_spectra`` below: the first reads a ``Scores`` record,
the second the eigenvalues that ``kernel_spectrum`` returns. Copy them to draw results of your
own. Offline, about a minute on a CPU::

    python examples/evaluation.py [--outdir docs/media]
"""
import argparse
import math
import warnings

import networkx as nx
import torch

from dwave.plugins.torch.evaluation import (
    Calibration,
    Evaluator,
    Scores,
    blocked_scores,
    calibrate,
    captured_share,
)
from dwave.plugins.torch.kernels import kernel_profiles, kernel_spectrum
from dwave.plugins.torch.models import BASELINES, DichotomizedGaussian
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine, IndependentBernoulli
from dwave.plugins.torch.nn.functional import (
    maximum_mean_discrepancy_loss,
    straight_through_spins,
)
from dwave.plugins.torch.pseudolikelihood import fit_pseudolikelihood
from dwave.plugins.torch.samplers import BlockSampler

TRAIN_ROWS, VAL_ROWS, TEST_ROWS = 16384, 4096, 8192
BLOCK_SIZE = 512  # rows per block: 32, 8 and 16 blocks for the three splits
SWEEPS = 1000  # block-Gibbs sweeps of every chain from random spins: far past mixing here
STUDENT_STEPS = 25  # steps of persistent contrastive divergence: an under-trained candidate
SHOWN_ORDERS = 8  # orders of the README's figures: the data's own score is clear of zero there


def draw(model: GraphRestrictedBoltzmannMachine, rows: int, seed: int) -> torch.Tensor:
    """A sample of ``rows`` independent rows of ``model``: one chain per row, swept 200 times."""
    return BlockSampler(model, num_chains=rows, seed=seed).sample(sweeps=200)


def describe_fit(model: DichotomizedGaussian) -> str:
    """One line on a fit of the dichotomized Gaussian, read from its record ``fit_info``.

    The fit is *clean*, and matches every pairwise table of its data, when four counts of the
    record are zero (``docs/baselines.md``, "Diagnostics: fit_info"). A fit that is not clean
    makes a weaker baseline than the name says, so the line then gives the counts and the
    largest move of a latent correlation.

    Args:
        model (DichotomizedGaussian): The baseline, after ``fit``.

    Returns:
        str: The line.
    """
    info = model.fit_info
    keys = ("constant_columns", "boundary_pairs", "nonconverged_pairs", "projection_iterations")
    counts = {key: info[key] for key in keys if info[key]}
    if not counts:
        return ("the fit of the dichotomized Gaussian is clean: it matches every pairwise table "
                "of the training split")
    return (f"the fit of the dichotomized Gaussian is not clean, fit_info counts {counts}: its "
            f"projection moved a latent correlation by at most "
            f"{info['projection_max_change']:.3f}, so it matches the pairwise tables of the "
            "training split only approximately")


def readme_example(outdir: str | None = None) -> tuple[Scores, Calibration]:
    """Run the example of the module's README: a Boltzmann machine and the three baselines,
    scored against held-out data.

    Args:
        outdir (str, optional): Directory for the README's figures, or ``None`` to print only.

    Returns:
        tuple[Scores, Calibration]: The scores of the four candidates under the Gaussian
        headline, and the record of the calibration.
    """
    generator = torch.Generator().manual_seed(0)
    graph = nx.grid_2d_graph(4, 4)
    teacher = GraphRestrictedBoltzmannMachine(
        graph.nodes,
        graph.edges,
        linear=0.3 * torch.randn(16, generator=generator),
        quadratic=0.5 * torch.randn(24, generator=generator),
    )
    train, test = draw(teacher, 8192, 0), draw(teacher, 4096, 1)
    model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
    fit = fit_pseudolikelihood(model, train)  # the Boltzmann machine: fitted without a sampler
    converged = fit.converged  # read this after every fit: whether the optimizer met its tolerance
    model.set_linear(fit.linear)
    model.set_quadratic(fit.quadratic)

    candidates = {"Boltzmann machine": draw(model, 4096, 2)}
    for name, baseline_class in BASELINES.items():  # "uniform", "bernoulli", "dichotomized"
        baseline = baseline_class(16)
        baseline.fit(train)
        candidates[name] = baseline.sample(4096, generator=generator)
    # The dichotomized Gaussian, the last baseline, records its fit: read the record after every
    # fit, because a fit that is not clean makes a weaker baseline than the name says
    fit_line = describe_fit(baseline)

    # Score samples against held-out data: every candidate against the same blocks of the test
    # split, read on the scale of the data's own score against the uniform distribution
    evaluator = Evaluator(test, block_size=256)  # 16 blocks of 256 rows
    result = evaluator.blocked(candidates)
    # (4, 17) each: a row per candidate; the headline, then the orders
    share, standard_error = captured_share(result)
    entries = range(SHOWN_ORDERS + 1)
    print("The README's example: 16 spins on a 4-by-4 grid, a test split of 4096 rows in 16 "
          "blocks of 256")
    print(f"the pseudolikelihood fit of the Boltzmann machine converged: {converged}")
    print(fit_line)
    print("\ncaptured share of the data's structure, ± one standard error")
    header = ["headline"] + [f"order {k}" for k in range(1, SHOWN_ORDERS + 1)]
    print(f"{'':18s} " + "   ".join(f"{cell:>13s}" for cell in header))
    for name, row, row_error in zip(result.names, share, standard_error):
        print(f"{name:18s} " + "   ".join(f"{row[k]:5.2f} ± {row_error[k]:.3f}" for k in entries))
    print("fraction of the pairs of rows in a block that are equal: within the reference "
          f"{result.reference_duplicates:.4f}; within each sample "
          + ", ".join(f"{rate:.4f}" for rate in result.sample_duplicates.tolist())
          + "; between the reference and each sample "
          + ", ".join(f"{rate:.4f}" for rate in result.cross_duplicates.tolist()))

    # The standard error of a captured share is computed block by block, against the data's own
    # score on the same block. For independent spins at order 3 the two scores move together
    # over the blocks, so the error is far below the one that two independent errors would give
    own_score = evaluator.uniform_score()  # the data's own score, as a record with a single row
    own, own_error = own_score.scores[0], own_score.standard_errors[0]
    i = result.names.index("bernoulli")
    scores, standard_errors = result.scores[i], result.standard_errors[i]
    together = torch.corrcoef(torch.stack([result.blocks[i, 3], result.uniform_blocks[3]]))[0, 1]
    apart = ((standard_errors[3] / own[3]) ** 2 + (scores[3] * own_error[3] / own[3] ** 2) ** 2)
    print("bernoulli at order 3: its score and the data's own score have a correlation of "
          f"{together:.2f} over the blocks; the standard error of its share is "
          f"{standard_error[i, 3]:.3f}, and two independent errors would give {apart.sqrt():.3f}")

    # The part of each order in the data's own headline score, by default: the order's entry,
    # times the number of products of that order, times how much the Gaussian kernel counts one
    # of them. kernel_spectrum returns that last factor for the orders 0 to 16; no score counts
    # order 0
    products = torch.tensor([math.comb(16, k) for k in range(1, 17)])
    parts = own[1:] * products * kernel_spectrum(kernel_profiles(16)[0])[1:]
    print("\nparts of orders 1 to 3 in the data's own headline score, by default: "
          + ", ".join(f"{part:.2f}" for part in (parts / parts.sum())[:3].tolist()))

    # Read a result order by order: how far to read, and the scores of independent spins
    resolved = [k for k in range(1, 17) if own[k] >= 3 * own_error[k]]
    print("\nthe data's own score in its standard errors, orders 1 to 10: "
          + ", ".join(f"{value:.1f}" for value in (own / own_error)[1:11].tolist()))
    print(f"it clears 3 standard errors at orders {resolved}")
    print("orders 1 to 4: the data's own score "
          + ", ".join(f"{value:.4f}" for value in own[1:5].tolist())
          + "; the score of bernoulli "
          + ", ".join(f"{value:.4f}" for value in scores[1:5].tolist())
          + ", in its standard errors "
          + ", ".join(f"{value:.1f}" for value in (scores / standard_errors)[1:5].tolist()))
    print(f"the captured share of bernoulli at order 3, from the two scores: "
          f"{1 - scores[3] / own[3]:.2f}")

    # Compare two models on the same blocks: per-block differences of two candidates' scores
    print("\ndifference between two candidates' scores, in its standard errors, at the headline "
          "and at order 2")
    for first in ("bernoulli", "dichotomized"):
        second = "Boltzmann machine"
        i, j = result.names.index(first), result.names.index(second)
        difference = result.blocks[i] - result.blocks[j]
        ratio = difference.mean(dim=1) / (difference.std(dim=1) / result.num_blocks ** 0.5)
        print(f"{first} minus {second}: {ratio[0]:.1f} and {ratio[2]:.1f}")

    # Calibrate the headline: it follows the orders that a sample of the test split's size can
    # measure. The fit reads a training and a validation split, never the test split's rows,
    # and it changes nothing: the weights are put to use by assigning them
    val = draw(teacher, 2048, 3)
    calibration = calibrate(
        train=train, val=val, block_size=256, test_blocks=evaluator.num_blocks
    )
    measurable = (calibration.measurable.nonzero().flatten() + 1).tolist()
    print(f"\ncalibrated headline: orders {measurable} of 16 are measurable and share "
          f"{1 - calibration.effective_floor:g} of the weight, "
          f"{calibration.alpha[measurable[0] - 1]:.3f} each; the other {16 - len(measurable)} "
          f"orders share {calibration.effective_floor:g}")
    print("parts of orders 1 to 3 at the calibrated headline, measured on the training and "
          "validation splits: "
          + ", ".join(f"{part:.2f}" for part in calibration.shares[:3].tolist()))
    print("the data's own score in noise floors, by order: "
          + ", ".join(f"{value:.3g}" for value in
                      (calibration.fourier_weight / calibration.noise).tolist()))
    evaluator.alpha = calibration.alpha  # entry 0 is now the calibrated headline
    calibrated, calibrated_error = captured_share(evaluator.blocked(candidates))
    print("captured share at the calibrated headline: " + ", ".join(
        f"{name} {row[0]:.2f} ± {row_error[0]:.3f}"
        for name, row, row_error in zip(candidates, calibrated, calibrated_error)))
    evaluator.alpha = None  # back to the Gaussian headline

    # Score with your own kernels: the Gaussian kernel, a wider one, and the mean of the kernels
    # of orders 1 and 2, each a row of values at the Hamming distances 0 to 16. A table is safe
    # to score with when none of its eigenvalues at the orders 1 to 16 is negative
    profiles = kernel_profiles(16)
    distances = torch.arange(17, dtype=profiles.dtype)
    custom = torch.stack(
        [profiles[0], torch.exp(-distances / 16), 0.5 * profiles[1] + 0.5 * profiles[2]]
    )
    smallest = kernel_spectrum(custom)[:, 1:].min().item()
    scored = blocked_scores(
        test, {"bernoulli": candidates["bernoulli"]}, num_blocks=16, profiles=custom.to(test)
    )
    print(f"\nthree kernels of your own: smallest eigenvalue at the orders 1 to 16 {smallest:.1e} "
          f"(not below zero beyond rounding: {smallest > -1e-12}); captured share of bernoulli "
          + ", ".join(f"{part:.2f}" for part in captured_share(scored)[0][0].tolist()))

    # Train with the same kernels: on the same blocks of rows, the loss is the evaluator's score.
    # A training step then compares a batch with rows of the training split, under the
    # calibrated weights, and rounds its soft spins first. Its 1,024 rows make 4 blocks of 256:
    # the loss sets no least number of blocks, where the evaluator refuses fewer than 8
    loss = maximum_mean_discrepancy_loss(candidates["bernoulli"], test, block_size=256)
    print("the loss of bernoulli against the test split equals its score: "
          f"{torch.allclose(loss, scores, atol=1e-6)}")
    logits = torch.randn(1024, 16, generator=generator).requires_grad_()
    step = maximum_mean_discrepancy_loss(
        straight_through_spins(torch.tanh(logits)), train[:1024], alpha=calibration.alpha,
        block_size=256,
    )
    step[0].backward()
    print(f"a training step against 1024 rows of the training split, in 4 blocks of 256: "
          f"calibrated headline {step[0].item():.3f}, gradient of shape "
          f"{tuple(logits.grad.shape)}")

    if outdir is not None:
        render_scores(result, outdir)
        # The uniform sample is left out: its line would cover the line of the data
        shown = [name for name in result.names if name != "uniform"]
        render_by_order(result, outdir, "evaluation_by_order.png", names=shown,
                        max_order=SHOWN_ORDERS)
        render_calibration(calibration, outdir)
    return result, calibration


def render_scores(result: Scores, outdir: str) -> None:
    """Draw ``evaluation_scores.png``: the share of the data's structure that every candidate
    captures, at the headline and at the first interaction orders, with bars of plus and minus
    two standard errors of the share.

    Args:
        result (Scores): The scores of the README's four candidates.
        outdir (str): Directory to write the figure into.
    """
    import figure_style as fs

    share, standard_error = captured_share(result)
    # The uniform sample is the control: it defines the zero of the scale, so it is drawn as
    # context and the three colours go to the candidates that are told apart
    looks = {  # candidate: colour, marker, shift along the horizontal axis, name in the legend
        "Boltzmann machine": (fs.BLUE, "o", -0.18, "Boltzmann machine"),
        "uniform": (fs.CONTEXT, "o", 0.18, "uniform (fair coins)"),
        "bernoulli": (fs.VERMILLION, "s", -0.06, "bernoulli (independent spins)"),
        "dichotomized": (fs.GREEN, "^", 0.06, "dichotomized Gaussian"),
    }
    orders = list(range(1, SHOWN_ORDERS + 1))
    headline_at = -0.6  # the headline stands apart: it is not an order

    fig, ax = fs.new_figure()
    fs.style(ax)
    for name, (colour, marker, shift, label) in looks.items():
        points = {**fs.POINTS, "marker": marker, "color": colour}
        row = result.names.index(name)
        values, bars = share[row], 2 * standard_error[row]
        ax.errorbar([headline_at + shift] + [k + shift for k in orders],
                    [float(values[k]) for k in [0] + orders],
                    yerr=[float(bars[k]) for k in [0] + orders], fmt="none", ecolor=colour,
                    elinewidth=1.3, capsize=2, zorder=3)
        ax.plot([k + shift for k in orders], [float(values[k]) for k in orders], color=colour,
                linewidth=2, zorder=4)
        ax.plot([headline_at + shift] + [k + shift for k in orders],
                [float(values[k]) for k in [0] + orders], label=label, zorder=5, **points)
    fs.reference_line(ax, 1.0, "all of it")
    fs.reference_line(ax, 0.0, "none of it", before=True)
    ax.set_xlim(headline_at - 0.6, SHOWN_ORDERS + 1.45)
    ax.set_ylim(-0.58, 1.48)
    ax.set_xticks([headline_at] + orders, ["headline"] + [f"order {k}" for k in orders])
    ax.set_xlabel("entry of the score")
    ax.set_ylabel("captured share of the data's structure")
    fs.title(ax, "Share of the data's structure that each candidate captures, ±2 standard errors")
    fs.legend(ax, loc="center left", bbox_to_anchor=(0.0, 0.44))
    fs.save(fig, outdir, "evaluation_scores.png")


def render_calibration(calibration: Calibration, outdir: str) -> None:
    """Draw ``evaluation_calibration.png``: the data's own score at every order in units of the
    noise floor, against the threshold ``ratio`` of ``calibrate``.

    Args:
        calibration (Calibration): The record that ``calibrate`` returned.
        outdir (str): Directory to write the figure into.
    """
    import figure_style as fs

    signal = (calibration.fourier_weight / calibration.noise).tolist()
    measurable = calibration.measurable.tolist()
    orders = list(range(1, len(signal) + 1))

    fig, ax = fs.new_figure()
    fs.style(ax)
    ax.plot(orders, signal, color=fs.BLUE, linewidth=2, zorder=3)
    kept = [k for k in orders if measurable[k - 1]]
    rest = [k for k in orders if not measurable[k - 1]]
    ax.plot(kept, [signal[k - 1] for k in kept], color=fs.BLUE, zorder=4,
            label="measurable: these orders share the headline's weight equally", **fs.POINTS)
    ax.plot(rest, [signal[k - 1] for k in rest], zorder=4,
            label="not measurable: these orders share a small remainder",
            **{**fs.POINTS, "color": "white", "markeredgecolor": fs.BLUE, "markeredgewidth": 1.5})
    ax.set_yscale("symlog", linthresh=1.0)  # logarithmic above 1, linear below: zero has a place
    ax.set_yticks([-1, 0, 1, 10, 100], ["\u22121", "0", "1", "10", "100"])
    ax.set_ylim(-1.0, 450.0)
    fs.reference_line(ax, calibration.ratio, f"ratio = {calibration.ratio:g}")
    ax.set_xticks(orders)
    ax.set_xlabel("interaction order")
    ax.set_ylabel("the data's own score at the order, in noise floors")
    fs.title(ax, "Calibration keeps the orders where the data's own score clears ten noise floors")
    fs.legend(ax, loc="upper right")
    fs.save(fig, outdir, "evaluation_calibration.png")


# --------------------------------------------------------------------------------------
# The two plots of results: scores by interaction order, and the spectra of the kernels
# --------------------------------------------------------------------------------------

# The data against the uniform distribution is what the models are read against, not one of
# them: it wears a neutral dark grey, and the models take the colours of ``figure_style``
REFERENCE_GREY = "#4d4d4d"
LADDER_COPPER = "#A0522D"


def symmetric_log_axis(ax, linthresh: float) -> None:
    """Give ``ax`` a symmetric-log y axis: logarithmic beyond ``+-linthresh``, linear and shaded
    inside, with a zero line. The whole linear band is as tall as one decade."""
    import figure_style as fs

    ax.set_yscale("symlog", linthresh=linthresh, linscale=0.5)
    ax.axhspan(-linthresh, linthresh, color=fs.GRID, alpha=0.4, zorder=0)
    ax.axhline(0.0, color=fs.MUTED, lw=0.7, ls=":", zorder=1)


def quiet_frame(ax) -> None:
    """Drop the top and right spines of ``ax``, mute the other two and shrink the tick labels."""
    import figure_style as fs

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(fs.MUTED)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=fs.MUTED, labelcolor=fs.INK, labelsize=8, width=0.8)


def render_by_order(result: Scores, outdir: str, name: str, names: list[str] | None = None,
                    title: str | None = None, max_order: int | None = None) -> None:
    """Draw the scores of a result by interaction order, beside the data's own score.

    One axis: the orders ``k = 1..dim`` on the horizontal axis and the entries of the scores on a
    symmetric-log vertical axis. The headline, entry 0, is not an order and is not drawn.

    - **data vs uniform** (dark grey): ``result.uniform_blocks``, the data's own score at each
      order, its Fourier weight. It is what a model that captured nothing at the order would
      score, and it sets the scale against which a misfit there is read.
    - one line per sample (blue, vermillion, green and pink, each with its own line style; at
      most four): ``result.scores``. On the grey line a sample has captured none of the order's
      structure, at noise level all of it that this sample size can resolve.

    Bars span plus and minus two standard errors over the blocks. The axis is logarithmic above
    the smallest such half-width on display and linear inside the shaded band around zero,
    which is also the bottom of the view. An unbiased estimate that came out negative is drawn
    where it falls inside the band; one below the band is drawn on its lower edge, with its
    lower bar cut there, and the footnote counts such estimates.

    Args:
        result (Scores): A result of an ``Evaluator``: its kernels are the headline and the
            orders ``1..dim``.
        outdir (str): Directory to write the figure into.
        name (str): The file name, ending in ``.png``.
        names (list[str], optional): The samples to draw, in order. Defaults to ``None``, every
            sample of the result.
        title (str, optional): Replaces the default title. Defaults to ``None``.
        max_order (int, optional): The last order drawn. Defaults to ``None``, every order.
    """
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    import figure_style as fs

    styles = ((fs.BLUE, "-"), (fs.VERMILLION, "--"), (fs.GREEN, "-."), (fs.PINK, ":"))
    names = list(result.names) if names is None else names
    if len(names) > len(styles):
        raise ValueError(f"at most {len(styles)} samples per figure, got {len(names)}")
    dim = len(result.kernel_names) - 1
    max_shown = dim if max_order is None else min(dim, int(max_order))
    orders = np.arange(1, max_shown + 1, dtype=np.float64)
    shown = slice(1, max_shown + 1)
    blocks = result.num_blocks
    own = result.uniform_blocks  # (dim + 1, blocks): the data's own score, block by block
    series = [("data vs uniform", own.mean(dim=1), own.std(dim=1) / blocks ** 0.5,
               REFERENCE_GREY, "-")]
    for label, (colour, linestyle) in zip(names, styles):
        row = result.names.index(label)
        series.append((f"{label} vs data", result.scores[row], result.standard_errors[row],
                       colour, linestyle))
    series = [
        (label, estimate.cpu().numpy()[shown], standard_error.cpu().numpy()[shown], colour, style)
        for label, estimate, standard_error, colour, style in series
    ]
    estimates = np.concatenate([estimate for _, estimate, _, _, _ in series])
    half_widths = 2.0 * np.concatenate([standard_error for _, _, standard_error, _, _ in series])
    # The linear threshold is the sharpest noise floor on display; a figure with no spread at
    # all falls back to its smallest nonzero magnitude, then to 1
    resolved = half_widths[half_widths > 0]
    candidates = resolved if resolved.size else np.abs(estimates[estimates != 0])
    linthresh = float(candidates.min()) if candidates.size else 1.0
    top = float((estimates + half_widths).max())
    clamped = int(np.count_nonzero(estimates < -linthresh))

    fig = Figure(figsize=(7.6, 4.6), constrained_layout=True)
    ax = fig.subplots()
    handles = []
    for label, estimate, standard_error, colour, linestyle in series:
        # Every estimate is drawn where it falls, except below the band, where it sits on the
        # lower edge and its lower bar is cut there; the upper bar keeps its true end
        drawn = np.maximum(estimate, -linthresh)
        lower = drawn - np.maximum(estimate - 2.0 * standard_error, -linthresh)
        upper = np.maximum(estimate + 2.0 * standard_error, -linthresh) - drawn
        (handle,) = ax.plot(orders, drawn, color=colour, ls=linestyle, lw=1.6, label=label,
                            zorder=3)
        ax.errorbar(orders, drawn, yerr=[lower, upper], fmt="none", ecolor=colour,
                    elinewidth=1.0, capsize=2.5, alpha=0.7, zorder=2)
        handles.append(handle)
    symmetric_log_axis(ax, linthresh)
    # the linear band is the floor of the view; room above the highest bar
    ax.set_ylim(-linthresh, 3.0 * max(top, linthresh))
    ax.set_xlim(0.5, max_shown + 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=min(12, max_shown)))
    ax.set_xlabel("interaction order $k$", fontsize=9, color=fs.INK)
    # three lines: the axes are short beside the footnote, and a longer line is cut at their top
    ax.set_ylabel(
        "Fourier weight at order $k$\n"
        "(mean squared Walsh coefficient;\n"
        "MMD$^2$ of the order-$k$ kernel)",
        fontsize=9,
        color=fs.INK,
    )
    ax.grid(axis="y", color=fs.GRID, lw=0.5)
    ax.set_axisbelow(True)
    quiet_frame(ax)
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="upper right")
    fig.suptitle(
        "Fourier weight by interaction order" if title is None else title,
        fontsize=11.5,
        color=fs.INK,
    )
    fig.supxlabel(
        f"dim={dim}; a reference of {blocks * result.block_size} rows in B={blocks} blocks.  "
        "Bars: ±2 standard errors over blocks.\n"
        f"Symmetric-log y axis: linear within ±{linthresh:.1e} (the smallest half-width of a bar "
        "shown; shaded band), logarithmic above.\n"
        f"{clamped} estimate(s) below the band are clamped onto its floor, with the lower bar "
        "cut there.\n"
        "data vs uniform: the data against the analytic uniform distribution, the weight a model "
        "that captures nothing would score.\n"
        "Other series: a model against the data; at noise level it has captured all the order's "
        "structure this sample size resolves.",
        fontsize=7.5,
        color=fs.MUTED,
    )
    fs.save(fig, outdir, name)


def render_spectra(outdir: str, name: str, dims: tuple[int, ...] = (48, 4800),
                   max_order: int = 32, linthresh: float = 1e-16) -> None:
    """Draw which interaction orders each fixed kernel can see: its eigenvalue at every order,
    divided by the sum of its eigenvalues over the orders from 1 on.

    One panel per dimension. The eigenvalue of a kernel at order ``j`` is the weight that a
    squared MMD under it gives to one unit of mismatch at that order
    (``dwave.plugins.torch.kernels.kernel_spectrum``). The Gaussian kernel's eigenvalues come
    from that function. Each order kernel has a single eigenvalue, at its own order, so after
    the division the order kernels form the unit line and need no computation. The vertical axis
    is symmetric-log: a value inside the shaded band of ``+-linthresh`` around zero, the
    resolution of double precision, is zero for every purpose.

    Args:
        outdir (str): Directory to write the figure into.
        name (str): The file name, ending in ``.png``.
        dims (tuple[int, ...]): The numbers of spins, one panel each. Defaults to
            ``(48, 4800)``.
        max_order (int): The last order drawn in every panel. Defaults to 32.
        linthresh (float): The linear threshold of the axis. Defaults to ``1e-16``.
    """
    import math

    import numpy as np
    from matplotlib.figure import Figure

    import figure_style as fs

    fig = Figure(figsize=(5.2 * len(dims) + 0.4, 4.4), constrained_layout=True)
    axes = np.atleast_1d(fig.subplots(1, len(dims), sharey=True))
    for ax, dim in zip(axes, dims, strict=True):
        handles = []
        label_at: list[tuple[str, float, float]] = []
        # The Gaussian kernel, row 0 of the battery: its eigenvalues fall geometrically, and far
        # out they are zero within rounding, which the symmetric-log axis places
        spectrum = kernel_spectrum(kernel_profiles(dim)[0])[1:]  # the orders 1 to dim
        orders = np.arange(1, min(dim, max_order) + 1)
        weight = (spectrum / spectrum.sum()).numpy()[: len(orders)]
        (line,) = ax.plot(orders, weight, color=fs.PINK, ls="-.", lw=1.6, label="gaussian",
                          zorder=2)
        handles.append(line)
        # label the Gaussian kernel at its knee: the last order still above the linear threshold
        knee = max(int(np.count_nonzero(weight > linthresh)) - 1, 0)
        label_at.append(("gaussian", float(orders[knee]), float(weight[knee])))
        # every order kernel has one eigenvalue, at its own order: after the division it is
        # exactly 1, so the ladder of the order kernels is the unit line
        (line,) = ax.plot(orders, np.ones(len(orders)), color=LADDER_COPPER, ls=(0, (2, 1)),
                          lw=1.6, label=f"order k, k = 1..{dim}", zorder=3)
        handles.append(line)
        label_at.append(("k = 1", 1.0, 1.0))
        if len(orders) > 1:
            label_at.append((f"k = {orders[-1]}", float(orders[-1]), 1.0))
        # direct labels, stacked when several series end at (numerically) the same point
        occupied: dict[tuple[float, int], int] = {}
        for text, label_x, label_y in label_at:
            # quarter-decade bins; a clamped label sits in the linear band's slot
            slot = (label_x, round(math.log10(max(label_y, linthresh)) * 4))
            row = occupied.get(slot, 0)
            occupied[slot] = row + 1
            ax.annotate(text, (label_x, label_y), xytext=(5, 6 - 10 * row),
                        textcoords="offset points", fontsize=7.5, color=fs.INK, va="center")
        symmetric_log_axis(ax, linthresh)
        ax.set_ylim(-linthresh, 3.0)  # the whole linear band below, room for labels above 1
        ax.set_xlabel("interaction order j", fontsize=9)
        ax.set_title(f"dim = {dim}  (gaussian sigma = {dim**0.5:.1f})", fontsize=10, color=fs.INK)
        ax.margins(x=0.14)
        ax.grid(axis="y", color=fs.GRID, lw=0.5)
        ax.set_axisbelow(True)
        quiet_frame(ax)
        # framed: the legend sits on the linear band, over the clamped Gaussian line
        ax.legend(handles=handles, fontsize=7, loc="lower right", framealpha=0.9, edgecolor="none")
    # the normalized eigenvalue, the weight per unit of order-j mismatch energy, never "share":
    # an order's share of spectral mass carries the band size C(dim, j) as well
    axes[0].set_ylabel(
        "normalized eigenvalue  $\\lambda_j \\,/\\, \\sum_{i \\geq 1} \\lambda_i$\n"
        "(weight per unit of order-$j$ mismatch energy)",
        fontsize=9,
        color=fs.INK,
    )
    fig.suptitle("kernel Walsh spectra: which interaction orders each score can see",
                 fontsize=11.5, color=fs.INK)
    fig.supxlabel(
        "MMD = maximum mean discrepancy; MMD^2 = sum_j lambda_j E_j with E_j the order-j "
        "mismatch energy, so lambda_j (from kernel_spectrum) is the weight one unit of\n"
        "order-j energy receives, normalized over orders >= 1 (order 0 cancels in MMD^2), "
        "not the order's share of spectral mass, which also carries the band size C(dim, j).\n"
        "The order ladder is the unit line: each order-k kernel puts unit weight at its own "
        "order and zero (blind) everywhere else; the Gaussian kernel's geometric decay covers "
        "every order.\n"
        f"Symmetric-log y axis: linear within ±{linthresh:.0e} (shaded band), where a normalized "
        "eigenvalue is numerically zero; the Gaussian kernel clamps onto zero past its knee.",
        fontsize=7.5,
        color=fs.MUTED,
    )
    fs.save(fig, outdir, name)


def teacher_samples(teacher: GraphRestrictedBoltzmannMachine, rows: int, seed: int) -> torch.Tensor:
    """A sample of ``rows`` independent rows of ``teacher``: one chain per row, swept ``SWEEPS``
    times."""
    sampler = BlockSampler(teacher, num_chains=rows, seed=seed)
    return sampler.sample(sweeps=SWEEPS).to(torch.float64)


def train_student(graph: nx.Graph, train: torch.Tensor) -> GraphRestrictedBoltzmannMachine:
    """A Boltzmann machine on ``graph`` after ``STUDENT_STEPS`` steps of persistent contrastive
    divergence on ``train`` (see ``examples/boltzmann_machine.py`` for the training loop)."""
    student = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
    sampler = BlockSampler(student, num_chains=512, seed=5)
    optimizer = torch.optim.SGD(student.parameters(), lr=0.05)
    generator = torch.Generator().manual_seed(6)
    for _ in range(STUDENT_STEPS):
        batch = train[torch.randint(0, train.shape[0], (512,), generator=generator)].float()
        optimizer.zero_grad()
        student.quasi_objective(data=batch, samples=sampler.sample()).backward()
        optimizer.step()
    return student


def docs_example(outdir: str | None = None) -> None:
    """Run the worked example of ``docs/evaluation.md``: score the candidates against the
    teacher's samples and draw the figures.

    Args:
        outdir (str, optional): Directory for the figures, or ``None`` to print only.
    """
    graph = nx.random_regular_graph(4, 48, seed=0)
    teacher = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
    with torch.no_grad():  # random biases: strong enough for structure at every order
        teacher.linear.normal_(0.0, 0.3)
        teacher.quadratic.normal_(0.0, 1.0)
    dim = teacher.n_nodes
    train, val, test, fresh = (
        teacher_samples(teacher, rows, seed)
        for rows, seed in ((TRAIN_ROWS, 1), (VAL_ROWS, 2), (TEST_ROWS, 3), (TEST_ROWS, 4))
    )
    evaluator = Evaluator(test, block_size=BLOCK_SIZE)
    print(f"teacher: a Boltzmann machine on a random 4-regular graph, dim={dim}; splits of "
          f"{TRAIN_ROWS}, {VAL_ROWS} and {TEST_ROWS} rows in blocks of {BLOCK_SIZE}")

    candidates = {}
    fit_warnings = []
    for name, model in (("independent Bernoulli", IndependentBernoulli(dim)),
                        ("dichotomized Gaussian", DichotomizedGaussian(dim))):
        # A fit of the dichotomized Gaussian warns when it could not match the data's pairs:
        # the warnings are collected and printed below, beside the record of the fit
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(train)
        fit_warnings += [str(warning.message) for warning in caught]
        candidates[name] = model.sample(TEST_ROWS)  # float32 spins: the evaluator casts them
    print(describe_fit(model))
    for message in fit_warnings:
        print(f"  the fit warned: {message}")
    student = train_student(graph, train)
    candidates[f"student ({STUDENT_STEPS} steps)"] = teacher_samples(student, TEST_ROWS, 7)
    candidates["the teacher"] = fresh

    # Evaluation: every candidate against the same blocks, read as the share of the data's own
    # score against the uniform distribution that it captures, with the standard error of that
    # share
    result = evaluator.blocked(candidates)
    share, standard_error = captured_share(result)
    shown = (1, 2, 3, 4, 6, 0)  # five orders, then the Gaussian headline
    print("\ncaptured share of the data's order-k Fourier weight, ± one standard error")
    print(f"{'':24s} " + "".join(f"k={k:<14d}" for k in shown[:-1]) + "gaussian")
    for name, row, row_error in zip(result.names, share, standard_error):
        print(f"{name:24s} " + "  ".join(f"{row[k]:6.3f} ± {row_error[k]:.3f}" for k in shown))
    own_score = evaluator.uniform_score()
    # the orders where a share can be read
    resolved = (own_score.scores / own_score.standard_errors)[0, 1:] >= 3
    print(f"the data's own Fourier weight clears 3 standard errors at {int(resolved.sum())} "
          f"of {dim} orders")
    short = (((share - 1) / standard_error)[:, 1:] < -2)[:, resolved].sum(dim=1)
    print("of these orders, those where the share lies more than 2 standard errors below 1: "
          + ", ".join(f"{name} {count}" for name, count in zip(result.names, short.tolist())))

    # Calibration: the headline kernel follows the orders a test-sized sample can measure. It
    # reads the training and validation splits, never the rows that samples are scored against
    calibration = calibrate(
        train=train, val=val, block_size=BLOCK_SIZE, test_blocks=evaluator.num_blocks
    )
    print(f"\ncalibrated headline: {int(calibration.measurable.sum())} of {dim} orders measurable, "
          "weights on orders 1-4: "
          + ", ".join(f"{w:.3f}" for w in calibration.alpha[:4].tolist()))
    evaluator.alpha = calibration.alpha
    calibrated = evaluator.blocked(candidates)
    share, standard_error = captured_share(calibrated)
    for name, score, score_error, row, row_error in zip(
        calibrated.names, calibrated.scores, calibrated.standard_errors, share, standard_error
    ):
        print(f"{name:24s} headline {score[0].item():.3e} +- {score_error[0].item():.1e}   "
              f"captured share {row[0].item():.3f} ± {row_error[0].item():.3f}")
    evaluator.alpha = None  # the figures below keep the Gaussian headline

    # Training: the same battery as a differentiable per-profile loss, of a batch against a batch
    # of the training split, under the calibrated headline. That headline weighs orders from 3
    # on, whose extensions to soft spins are not kernel scores, so the soft batch is rounded with
    # the straight-through estimator: exact spins forward, the gradient of the soft batch backward
    soft = torch.tanh(2 * candidates["dichotomized Gaussian"][:512].double() + 0.1)
    batch = soft.requires_grad_()
    loss = maximum_mean_discrepancy_loss(
        straight_through_spins(batch), train[:512], alpha=calibration.alpha, block_size=128
    )
    loss[0].backward()
    print(f"\nthe loss on a 512-row batch of rounded soft spins (block_size=128): headline "
          f"{loss[0].item():.3e}, order 2 {loss[2].item():.3e}; mean |gradient| "
          f"{batch.grad.abs().mean().item():.2e}")

    if outdir is not None:
        title = "Fourier weight by interaction order: samples of a Boltzmann machine on 48 nodes"
        render_by_order(result, outdir, "fourier_weights.png", title=title)
        render_by_order(result, outdir, "fourier_weights_low.png", title=title + ", k <= 12",
                        max_order=12)
        render_spectra(outdir, "kernel_spectra.png", dims=(48, 4800), max_order=32)


def run(outdir: str | None = None) -> None:
    """Run the README's example, then the worked example of ``docs/evaluation.md``.

    Args:
        outdir (str, optional): Directory for the figures, or ``None`` to print only.
    """
    readme_example(outdir)
    print()
    torch.manual_seed(0)  # the second example draws its biases from the global generator
    docs_example(outdir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", default=None,
                        help="directory for the figures of the evaluation README and of "
                             "docs/evaluation.md (default: none)")
    args = parser.parse_args()
    torch.manual_seed(0)
    run(args.outdir)
