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
training split by maximum pseudolikelihood. An ``Evaluator`` holds a test split and scores samples
of that model and of the three baselines of ``dwave.plugins.torch.models``. The script prints the
share of the data's structure that each candidate captures and how far the orders can be read,
compares candidates block by block, calibrates the headline kernel, scores one candidate under
kernels of its own, checks the differentiable loss against the evaluator's score and takes one
training step against the training split. With ``--outdir`` it draws the README's three figures:
``evaluation_scores.png`` (the captured shares), ``evaluation_by_order.png`` (the scores by
interaction order) and ``evaluation_calibration.png`` (which orders the calibration keeps).

The second is the worked example of ``docs/evaluation.md``. The data are samples of a
graph-restricted Boltzmann machine on a random 4-regular graph of 48 nodes with random biases
(the *teacher*), drawn by a ``BlockSampler`` with one chain per row swept long enough to mix, and
cut into a training, a validation and a test split. An ``Evaluator`` holds the test split, and
four candidates are scored against it: the two moment-matched baselines of
``dwave.plugins.torch.models`` fit on the training split (independent spins at the data's means,
and the dichotomized Gaussian matched to its means and pairwise tables); a *student*, a
Boltzmann machine on the teacher's graph trained on the training split for a few steps of
persistent contrastive divergence; and a fresh, independent sample of the teacher itself, which
reproduces the data's law and therefore reads at the noise floor. The script prints the
captured fractions, calibrates the headline kernel on the training and validation splits,
prints the normalized headlines, evaluates the differentiable training loss once, and, with
``--outdir``, draws the three figures of ``docs/evaluation.md``: ``fourier_weights.png`` (every
order), ``fourier_weights_low.png`` (the first 12 orders) and ``kernel_spectra.png`` (which
orders each fixed kernel can see). Offline, about a minute on a CPU::

    python examples/evaluation.py [--outdir docs/media]
"""
import argparse

import networkx as nx
import torch

from dwave.plugins.torch.evaluation import UNIFORM, Calibration, Evaluator, blocked_scores
from dwave.plugins.torch.kernels import kernel_profiles
from dwave.plugins.torch.models import BASELINES, DichotomizedGaussian
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine, IndependentBernoulli
from dwave.plugins.torch.nn.functional import (
    maximum_mean_discrepancy_loss,
    straight_through_spins,
)
from dwave.plugins.torch.samplers import BlockSampler

TRAIN_ROWS, VAL_ROWS, TEST_ROWS = 16384, 4096, 8192
BLOCK_SIZE = 512  # rows per block: 32, 8 and 16 blocks for the three splits
SWEEPS = 1000  # block-Gibbs sweeps of every chain from a random state: far past mixing here
STUDENT_STEPS = 25  # steps of persistent contrastive divergence: an under-trained candidate
SHOWN_ORDERS = 8  # orders of the README's figures: the data's own score is clear of zero there


def draw(model: GraphRestrictedBoltzmannMachine, rows: int, seed: int) -> torch.Tensor:
    """``rows`` independent samples of ``model``: one chain per row, swept 200 times."""
    return BlockSampler(model, num_chains=rows, schedule=[1.0] * 200, seed=seed).sample()


def readme_example(outdir: str | None = None) -> dict:
    """Run the example of the module's README: a Boltzmann machine and the three baselines,
    scored against held-out data.

    Args:
        outdir (str, optional): Directory for the README's figures, or ``None`` to print only.

    Returns:
        dict: Per candidate, the captured shares of the data's structure (``captured``) and the
        standard errors of the scores on that scale (``spread``), each a ``(17,)`` tensor; and
        the ``Calibration`` record (``calibration``).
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
    model.fit_pseudolikelihood(train)  # the Boltzmann machine: a sampler-free fit to the data

    candidates = {"Boltzmann machine": draw(model, 4096, 2)}
    for name, baseline_class in BASELINES.items():  # "uniform", "bernoulli", "dichotomized"
        baseline = baseline_class(16)
        baseline.fit(train)
        candidates[name] = baseline.sample(4096, generator=generator)

    # Score samples against held-out data: every candidate against the test split, read on the
    # scale of the data's own score against the uniform distribution
    evaluator = Evaluator(test, block_size=256)  # 16 blocks of 256 rows
    data_score, data_error = evaluator.uniform_score()
    results = {name: evaluator.score(sample) for name, sample in candidates.items()}
    captured = {name: 1 - scores / data_score for name, (scores, _) in results.items()}
    spread = {name: errors / data_score for name, (_, errors) in results.items()}
    entries = range(SHOWN_ORDERS + 1)
    print("The README's example: 16 spins on a 4-by-4 grid, a test split of 4096 rows in 16 "
          "blocks of 256")
    print("\ncaptured share of the data's structure, 1 - scores / data_score, ± one standard "
          "error of the score on that scale")
    header = ["headline"] + [f"order {k}" for k in range(1, SHOWN_ORDERS + 1)]
    print(f"{'':18s} " + "   ".join(f"{cell:>13s}" for cell in header))
    for name in candidates:
        print(f"{name:18s} " + "   ".join(
            f"{captured[name][k]:5.2f} ± {spread[name][k]:.3f}" for k in entries))

    # The default headline is a combination of the orders: its kernel is sum_j c_j R_j over the
    # order kernels R_j, with R_0 = 1, so the data's headline score is sum_j c_j data_score[j]
    table = kernel_profiles(16)
    basis = table.clone()
    basis[0] = 1.0
    coefficients = torch.linalg.solve(basis.T, table[0])[1:]
    parts = coefficients * data_score[1:].double()
    print("\nshares of orders 1 to 3 in the data's own score at the default headline: "
          + ", ".join(f"{share:.2f}" for share in (parts / parts.sum())[:3].tolist()))

    # Read a result order by order: how far to read, and the scores of independent spins
    resolved = [k for k in range(1, 17) if data_score[k] >= 3 * data_error[k]]
    scores, errors = results["bernoulli"]
    print("\nthe data's own score in its standard errors, orders 1 to 10: "
          + ", ".join(f"{value:.1f}" for value in (data_score / data_error)[1:11].tolist()))
    print(f"it clears 3 standard errors at orders {resolved}")
    print("orders 1 to 4: the data's own score "
          + ", ".join(f"{value:.4f}" for value in data_score[1:5].tolist())
          + "; the score of bernoulli "
          + ", ".join(f"{value:.4f}" for value in scores[1:5].tolist())
          + ", in its standard errors "
          + ", ".join(f"{value:.1f}" for value in (scores[1:5] / errors[1:5]).tolist()))

    # Compare two models on the same blocks: per-block differences of two candidates' scores
    blocked = evaluator.blocked(candidates)
    print("\ndifference between two candidates' scores, in its standard errors, at the headline "
          "and at order 2")
    for first in ("bernoulli", "dichotomized"):
        second = "Boltzmann machine"
        i, j = blocked.model_names.index(first), blocked.model_names.index(second)
        difference = blocked.scores[:, i] - blocked.scores[:, j]
        ratio = difference.mean(dim=1) / (difference.std(dim=1) / blocked.num_blocks ** 0.5)
        print(f"{first} minus {second}: {ratio[0]:.1f} and {ratio[2]:.1f}")

    # Calibrate the headline: it follows the orders that a sample of the test split's size can
    # measure. The fit reads a training and a validation split, never the test split's rows
    val = draw(teacher, 2048, 3)
    calibration = evaluator.calibrate(train, val)
    measurable = (calibration.measurable.nonzero().flatten() + 1).tolist()
    print(f"\ncalibrated headline: orders {measurable} of 16 are measurable and share "
          f"{1 - calibration.effective_floor:g} of the weight, "
          f"{calibration.alpha[measurable[0] - 1]:.3f} each; the other {16 - len(measurable)} "
          f"orders share {calibration.effective_floor:g}")
    print("shares of orders 1 to 3 in the data's own score at the calibrated headline: "
          + ", ".join(f"{share:.2f}" for share in calibration.shares[:3].tolist()))
    print("the data's own score in noise floors, by order: "
          + ", ".join(f"{value:.3g}" for value in
                      (calibration.fourier_weight / calibration.noise).tolist()))
    data_score, data_error = evaluator.uniform_score()  # entry 0: now the calibrated headline
    print("captured share at the calibrated headline: " + ", ".join(
        f"{name} {1 - evaluator.score(sample)[0][0] / data_score[0]:.2f}"
        for name, sample in candidates.items()))
    evaluator.alpha = None  # back to the Gaussian headline
    data_score, data_error = evaluator.uniform_score()

    # Score with your own kernels: the Gaussian kernel, a wider one, and the mean of the kernels
    # of orders 1 and 2, each a row of values at the Hamming distances 0 to 16
    profiles = kernel_profiles(16, dtype=test.dtype)
    distances = torch.arange(17, dtype=test.dtype)
    custom = torch.stack(
        [profiles[0], torch.exp(-distances / 16), 0.5 * profiles[1] + 0.5 * profiles[2]]
    )
    models = {"bernoulli": candidates["bernoulli"], "exact uniform": UNIFORM}
    mean = blocked_scores(test, models, num_blocks=16, profiles=custom).scores.mean(dim=2)
    print("\ncaptured share of bernoulli under three kernels of your own: "
          + ", ".join(f"{share:.2f}" for share in (1 - mean[:, 0] / mean[:, 1]).tolist()))

    # Train with the same kernels: on the same blocks of rows, the loss is the evaluator's score.
    # A training step then compares a batch with rows of the training split, under the
    # calibrated weights, and rounds its soft spins first
    loss = maximum_mean_discrepancy_loss(candidates["bernoulli"], test, block_size=256)
    print("the loss of bernoulli against the test split equals its score: "
          f"{torch.allclose(loss, scores, atol=1e-6)}")
    logits = torch.randn(1024, 16, generator=generator).requires_grad_()
    step = maximum_mean_discrepancy_loss(
        straight_through_spins(torch.tanh(logits)), train[:1024], alpha=calibration.alpha,
        block_size=256,
    )
    step[0].backward()
    print(f"a training step against 1024 rows of the training split: calibrated headline "
          f"{step[0].item():.3f}, gradient of shape {tuple(logits.grad.shape)}")

    if outdir is not None:
        import pathlib

        from dwave.plugins.torch.evaluation.visualize import plot_fourier_weights

        render_scores(captured, spread, outdir)
        shown = {name: result for name, result in results.items() if name != "uniform"}
        path = pathlib.Path(outdir) / "evaluation_by_order.png"
        plot_fourier_weights(evaluator, shown, max_order=SHOWN_ORDERS).savefig(path, dpi=150)
        print(f"wrote {path}")
        render_calibration(calibration, outdir)
    return dict(captured=captured, spread=spread, calibration=calibration)


def render_scores(captured: dict, spread: dict, outdir: str) -> None:
    """Draw ``evaluation_scores.png``: the share of the data's structure that every candidate
    captures, at the headline and at the first interaction orders, with bars of plus and minus
    two standard errors.

    Args:
        captured (dict): Per candidate, the ``(dim + 1,)`` tensor of captured shares.
        spread (dict): Per candidate, the standard errors of the scores on that scale.
        outdir (str): Directory to write the figure into.
    """
    import figure_style as fs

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
        values, bars = captured[name], 2 * spread[name]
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
    noise floor, against the threshold ``ratio`` of ``Evaluator.calibrate``.

    Args:
        calibration (Calibration): The record that ``Evaluator.calibrate`` returned.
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


def teacher_samples(teacher: GraphRestrictedBoltzmannMachine, rows: int, seed: int) -> torch.Tensor:
    """``rows`` independent samples of ``teacher``: one chain per row, swept ``SWEEPS`` times."""
    sampler = BlockSampler(teacher, num_chains=rows, schedule=[1.0] * SWEEPS, seed=seed)
    return sampler.sample().to(torch.float64)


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
        student.quasi_objective(batch, sampler.sample()).backward()
        optimizer.step()
    return student


def reference_example(outdir: str | None = None) -> None:
    """Score the candidates against the teacher's samples; draw the figures.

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
    for name, model in (("independent Bernoulli", IndependentBernoulli(dim)),
                        ("dichotomized Gaussian", DichotomizedGaussian(dim))):
        model.fit(train)
        candidates[name] = model.sample(TEST_ROWS)  # float32 spins: the evaluator casts them
    student = train_student(graph, train)
    candidates[f"student ({STUDENT_STEPS} steps)"] = teacher_samples(student, TEST_ROWS, 7)
    candidates["the teacher"] = fresh

    # Evaluation: per-profile scores read against the data's own distance from uniform
    results = {name: evaluator.score(sample) for name, sample in candidates.items()}
    data, data_se = evaluator.uniform_score()
    print("\ncaptured fraction of the data's order-k Fourier weight, 1 - scores[k] / data[k]")
    print(f"{'':24s} " + " ".join(f"k={k:<6d}" for k in (1, 2, 3, 4, 6)) + " gaussian")
    for name, (scores, se) in results.items():
        captured = [1 - float(scores[k] / data[k]) for k in (1, 2, 3, 4, 6)]
        print(f"{name:24s} " + " ".join(f"{c:7.3f} " for c in captured)
              + f" {1 - float(scores[0] / data[0]):7.3f}")
    snr = data[1:] / data_se[1:]
    print(f"the data's own Fourier weight clears 3 standard errors at {int((snr >= 3).sum())} "
          f"of {dim} orders")

    # Calibration: the headline kernel follows the orders a test-sized sample can measure. It
    # reads the training and validation splits, never the rows that samples are scored against
    calibration = evaluator.calibrate(train, val)
    print(f"\ncalibrated headline: {int(calibration.measurable.sum())} of {dim} orders measurable, "
          "weights on orders 1-4: "
          + ", ".join(f"{w:.3f}" for w in calibration.alpha[:4].tolist()))
    baseline, _ = evaluator.uniform_score()
    for name, sample in candidates.items():
        scores, se = evaluator.score(sample)
        print(f"{name:24s} headline {scores[0].item():.3e} +- {se[0].item():.1e}   "
              f"normalized {scores[0].item() / baseline[0].item():.3f}")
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
        import pathlib

        from dwave.plugins.torch.evaluation.visualize import plot_fourier_weights, plot_kernel_spectra

        outdir = pathlib.Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        title = "Fourier weight by interaction order: samples of a Boltzmann machine on 48 nodes"
        figures = {
            "fourier_weights.png": plot_fourier_weights(evaluator, results, title=title),
            "fourier_weights_low.png": plot_fourier_weights(
                evaluator, results, title=title + ", k <= 12", max_order=12
            ),
            "kernel_spectra.png": plot_kernel_spectra(dims=(48, 4800), max_order=32),
        }
        for name, figure in figures.items():
            figure.savefig(outdir / name, dpi=150)
            print(f"wrote {outdir / name}")


def run(outdir: str | None = None) -> None:
    """Run the README's example, then the worked example of ``docs/evaluation.md``.

    Args:
        outdir (str, optional): Directory for the figures, or ``None`` to print only.
    """
    readme_example(outdir)
    print()
    torch.manual_seed(0)  # the second example draws its biases from the global generator
    reference_example(outdir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", default=None,
                        help="directory for the figures of the evaluation README and of "
                             "docs/evaluation.md (default: none)")
    args = parser.parse_args()
    torch.manual_seed(0)
    run(args.outdir)
