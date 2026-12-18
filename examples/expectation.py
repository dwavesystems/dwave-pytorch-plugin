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
"""Gradients of statistics of samples: ``expectation``, the ``Ising`` layer and the MMD statistic.

Samples of a Boltzmann machine are discrete, so autograd finds no path from a statistic of
samples back to the biases that produced them. The function ``expectation`` supplies one: it
returns the statistic and attaches an estimate of the gradient of the statistic's expected value
with respect to the biases. The script uses it in three ways, each on a 3-by-3 grid of spins:

1. The gradient itself. With the statistic ``Mean()`` the output is the mean of every spin. The
   script compares the derivative of every mean with respect to every bias, as ``expectation``
   attaches it from 20,000 samples, with the exact derivative. The model is small enough to
   enumerate its 512 configurations.
2. The ``Ising`` layer. A linear network maps each of four inputs to the biases of an Ising
   model. The layer returns the mean spins of samples drawn for these biases, and the network is
   trained for 200 steps toward a target for every mean spin. The script then computes the exact
   mean spins of the trained models by enumeration, and repeats the run with chains that are too
   short: the loss falls as far, but the exact mean spins miss their targets. Two checks need
   no enumeration. The inverse temperature fitted to the samples shows the shortest chains
   only; sampling again with ten times the sweeps shows both.
3. Training against data with the squared maximum mean discrepancy (MMD), a distance between
   two distributions that is estimated from samples of each. With the statistic
   ``SquaredMMD()`` a *student* Boltzmann machine is trained on samples of a *teacher*. The
   script then compares new samples of the student with held-out data, before and after
   training, in ten repeats of the comparison with other samples of the student.

The three parts are the long form of the first three sections of
``dwave/plugins/torch/nn/README.md``: they run the code of that page with the same seeds. With
``--outdir`` the script also draws the three figures of those sections,
``nn_expectation_gradient.png``, ``nn_ising_layer.png`` and ``nn_mmd_training.png``, which needs
``matplotlib``. Offline, a few seconds on a CPU::

    python examples/expectation.py [--outdir docs/media]
"""
import argparse
import itertools

import networkx as nx
import torch

from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.nn import Ising, Mean, SquaredMMD
from dwave.plugins.torch.nn.functional import expectation, maximum_mean_discrepancy_loss
from dwave.plugins.torch.pseudolikelihood import fit_inverse_temperature
from dwave.plugins.torch.samplers import BlockSampler


def jacobian(values: torch.Tensor, model: GraphRestrictedBoltzmannMachine) -> torch.Tensor:
    """The derivative of every entry of ``values`` with respect to every bias of ``model``.

    Args:
        values (torch.Tensor): A tensor of shape ``(D,)`` that depends on the biases.
        model (GraphRestrictedBoltzmannMachine): The model that holds the biases.

    Returns:
        torch.Tensor: A tensor of shape ``(D, n_nodes + n_edges)``: one row per entry of
        ``values``, with the linear biases first and the quadratic biases after them.
    """
    biases = (model.linear, model.quadratic)
    rows = [torch.cat(torch.autograd.grad(value, biases, retain_graph=True)) for value in values]
    return torch.stack(rows)


def gradient_of_means() -> dict:
    """Compare the gradient that ``expectation`` attaches to the mean spins with the exact one.

    Returns:
        dict: The tensors ``estimated`` and ``exact`` of shape ``(9, 21)``: the derivative of
        the mean of every spin with respect to the 9 linear and the 12 quadratic biases.
    """
    torch.manual_seed(0)
    graph = nx.grid_2d_graph(3, 3)  # 9 nodes and 12 edges
    model = GraphRestrictedBoltzmannMachine(
        graph.nodes, graph.edges, linear=0.3 * torch.randn(9), quadratic=0.5 * torch.randn(12)
    ).double()  # float64, so that the identity checked below holds to rounding
    # 20,000 samples: one Markov chain per row, each run for 50 sweeps from random spins
    spins = BlockSampler(model, num_chains=20000, seed=0).sample(sweeps=50)

    mean = expectation(model, spins, Mean())  # shape (9,): the sample mean of every spin
    estimated = jacobian(mean, model)         # the step of the README, for each of the 9 means

    # The exact expected value of every spin, from the probabilities of all 512 configurations.
    # Autograd differentiates it through the probabilities
    configurations = torch.tensor(
        list(itertools.product([-1.0, 1.0], repeat=9)), dtype=torch.float64
    )
    probabilities = torch.softmax(-model.energy(configurations), 0)
    exact_mean = probabilities @ configurations
    exact = jacobian(exact_mean, model)

    # For Mean(), the attached gradient with respect to the linear biases is minus the sample
    # covariance of the spins, with the divisor M - 1
    covariance = torch.cov(spins.T)
    print("1. The gradient that expectation attaches to the mean spins (20000 samples)")
    print(f"   mean of spin 0: {mean[0].item():.3f} in the samples, "
          f"{exact_mean[0].item():.3f} exactly")
    print(f"   its derivative with respect to its own linear bias: {estimated[0, 0].item():.3f} "
          f"attached, {exact[0, 0].item():.3f} exactly")
    print("   the attached derivatives with respect to the linear biases are minus the sample "
          f"covariances, to rounding: {torch.allclose(estimated[:, :9], -covariance)}")
    print(f"   largest difference among the {exact.numel()} derivatives of 9 means with respect "
          f"to 21 biases: {(estimated - exact).abs().max().item():.3f}")
    return {"estimated": estimated.detach(), "exact": exact.detach(), "samples": len(spins)}


def exact_mean_spins(graph: Ising, linear: torch.Tensor, quadratic: torch.Tensor) -> torch.Tensor:
    """The exact mean spins of Ising models on a small graph, from all their configurations.

    Args:
        graph (Ising): The graph module of the models.
        linear (torch.Tensor): Linear biases of shape ``(models, n_nodes)``.
        quadratic (torch.Tensor): Quadratic biases of shape ``(models, n_edges)``.

    Returns:
        torch.Tensor: The expected value of every spin under every model, of shape
        ``(models, n_nodes)``.
    """
    configurations = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=graph.n_nodes)))
    # The energy of every configuration under every model: (models, 2 ** n_nodes)
    energies = graph.energy(
        configurations.expand(len(linear), -1, -1), linear=linear, quadratic=quadratic
    )
    return torch.softmax(-energies, -1) @ configurations


def ising_layer(sweeps: int = 30) -> dict:
    """Train a network whose outputs are the biases of an ``Ising`` layer.

    Args:
        sweeps (int): Number of sweeps of the chains, which start from random spins at every
            step. The default is that of the README; with 10 the chains are too short.

    Returns:
        dict: The ``targets``; the mean spins of the 300 samples at the first step (``before``)
        and at the last step (``after``); the exact mean spins of the models of the last step
        (``exact``); all tensors of shape ``(4, 9)`` with one row per input; the list
        ``losses`` of the loss at every step; ``beta``, the inverse temperature fitted to
        the samples of the last step, one per input; ``moved``, the largest change of a mean
        spin of the last models when they are sampled again with ten times the sweeps; and
        ``noise``, the largest difference of a mean spin between two such sets of samples at
        equal sweeps.
    """
    torch.manual_seed(0)
    graph = nx.grid_2d_graph(3, 3)  # 9 nodes and 12 edges
    ising = Ising(graph.nodes, graph.edges)  # default statistic: Mean()
    sampler = BlockSampler(ising, seed=0)
    network = torch.nn.Linear(4, ising.n_nodes + ising.n_edges)
    inputs = torch.eye(4)
    targets = 0.8 * (2.0 * torch.randint(0, 2, (4, 9)) - 1)  # a target for every mean spin
    optimizer = torch.optim.Adam(network.parameters(), lr=0.05)
    losses, reached = [], []
    for step in range(200):
        # The network's 21 outputs: a linear bias per node, then a quadratic bias per edge
        linear, quadratic = network(inputs).split([ising.n_nodes, ising.n_edges], dim=-1)
        # 300 samples per input: each a chain that starts from random spins and runs for
        # `sweeps` sweeps at inverse temperature 1
        spins = sampler.sample_biases(linear, quadratic, num_samples=300, sweeps=sweeps)
        means = ising(linear, quadratic, spins)  # (4, 9), from spins of shape (4, 300, 9)
        loss = (means - targets).square().mean()
        optimizer.zero_grad()
        loss.backward()  # through the layer into the network
        optimizer.step()
        losses.append(loss.item())
        reached.append(means.detach())

    # What the models of the last step do exactly: each has only 512 configurations
    exact = exact_mean_spins(ising, linear.detach(), quadratic.detach())
    after = reached[-1]
    # Two checks of the chains that exist at any size. First, the inverse temperature of the
    # last samples under the biases that they were drawn from, one estimate per input: chains
    # that have settled read near 1
    fit = fit_inverse_temperature(
        ising, spins, linear=linear.detach(), quadratic=quadratic.detach()
    )
    # Second, more sweeps: the models of the last step sampled again, 3000 samples each time,
    # with the sweeps of the training and with ten times as many. A second set with ten times
    # as many gives the noise: how far the 36 mean spins of two sets differ at equal sweeps.
    # Means that move by more than that show chains that were too short
    with torch.no_grad():
        again = [sampler.sample_biases(linear, quadratic, num_samples=3000, sweeps=n).mean(-2)
                 for n in (sweeps, 10 * sweeps, 10 * sweeps)]
    moved = (again[1] - again[0]).abs().max().item()
    noise = (again[2] - again[1]).abs().max().item()
    print(f"   chains of {sweeps} sweeps: the loss falls from {losses[0]:.3f} to {losses[-1]:.4f} "
          f"in {len(losses)} steps. At the last step the mean spins\n   are within "
          f"{(after - targets).abs().max().item():.2f} of their targets in the 300 samples, and "
          f"within {(exact - targets).abs().max().item():.2f} exactly (root mean square "
          f"{(exact - targets).square().mean().sqrt().item():.2f}).\n   The inverse temperature "
          f"fitted to these samples is {fit.beta.min().item():.2f} to "
          f"{fit.beta.max().item():.2f} over the four inputs (standard errors up to "
          f"{fit.standard_error.max().item():.2f}).\n   Sampled again with {10 * sweeps} sweeps "
          f"in place of {sweeps}, 3000 samples each time, the mean spins of these models move "
          f"by up to {moved:.2f};\n   two sets with {10 * sweeps} sweeps differ by up to "
          f"{noise:.2f}, by sampling noise alone")
    return {"targets": targets, "before": reached[0], "after": after, "exact": exact,
            "losses": losses, "beta": fit.beta, "moved": moved, "noise": noise}


def mmd_training(repeats: int = 10) -> dict:
    """Train a Boltzmann machine against data with the squared MMD as the statistic.

    Args:
        repeats (int): Number of repeats of the comparison, before and after training, each
            with 1000 new samples of the student from a sampler with a seed of its own.

    Returns:
        dict: The tensors ``before`` and ``after`` of shape ``(repeats, 10)``: per repeat, the
        squared MMD between 1000 new samples of the student and the held-out data under every
        kernel, with the headline first and the orders 1 to 9 after it.
    """
    torch.manual_seed(0)
    graph = nx.grid_2d_graph(3, 3)  # 9 nodes and 12 edges
    # Stand-in for your data, rows of spins: samples of a teacher model with random biases
    teacher = GraphRestrictedBoltzmannMachine(
        graph.nodes, graph.edges, linear=0.3 * torch.randn(9), quadratic=0.5 * torch.randn(12)
    )
    data = BlockSampler(teacher, num_chains=5000, seed=0).sample(sweeps=100)
    train, held_out = data[:4000], data[4000:]

    # A model built without biases starts from linear biases of zero and small random
    # quadratic biases
    student = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
    # 200 chains, kept between the training steps and advanced by 10 sweeps at every step. Chains
    # that are kept lag behind a model that changes, and more sweeps per step shorten the lag
    sampler = BlockSampler(student, num_chains=200, seed=1)
    optimizer = torch.optim.Adam(student.parameters(), lr=0.02)

    def distance(seed: int) -> torch.Tensor:
        """Squared MMD between 1000 new samples of the student and the held-out data."""
        new = BlockSampler(student, num_chains=1000, seed=seed).sample(sweeps=100)
        return maximum_mean_discrepancy_loss(new, held_out)  # (10,): headline, then orders 1-9

    seeds = range(2, 2 + repeats)  # one repeat per seed: other samples of the student
    before = torch.stack([distance(seed) for seed in seeds])
    for step in range(300):
        reference = train[torch.randint(len(train), (200,))]  # 200 rows of data
        samples = sampler.sample(sweeps=10)
        loss = expectation(student, samples, SquaredMMD(), reference)  # shape (10,)
        optimizer.zero_grad()
        loss[0].backward()  # train on the headline
        optimizer.step()
    after = torch.stack([distance(seed) for seed in seeds])

    print("\n3. Training with the squared MMD: the distance between 1000 new samples of the")
    print("   student and the held-out data, under every kernel. First the repeat with seed 2,")
    print(f"   then the smallest and the largest of the {repeats} repeats (seeds 2 to "
          f"{seeds[-1]})")
    print(f"   {'kernel':9s} {'before training':29s} after 300 steps")
    for k in range(before.shape[1]):
        name = "headline" if k == 0 else f"order {k}"
        cells = [f"{values[0, k].item():7.4f} ({values[:, k].min().item():7.4f} to "
                 f"{values[:, k].max().item():7.4f})" for values in (before, after)]
        print(f"   {name:9s} {cells[0]}  {cells[1]}")
    return {"before": before, "after": after}


def run(outdir: str | None = None) -> dict:
    """Run the three parts and print their results; draw the figures when ``outdir`` is given.

    Args:
        outdir (str, optional): Directory for the three figures, or ``None`` to print only.

    Returns:
        dict: The results of :func:`gradient_of_means`, :func:`ising_layer` and
        :func:`mmd_training` under the keys ``"gradient"``, ``"layer"`` and ``"mmd"``.
    """
    gradient = gradient_of_means()
    print("\n2. The Ising layer: a network produces the biases, one set per input")
    layer = ising_layer()
    print("   For comparison, chains that are too short. The loss does not show it: the network")
    print("   learns biases whose short chains give the target means, not biases whose models do")
    ising_layer(sweeps=10)
    print("   The fitted inverse temperature misses those chains. It shows much shorter ones")
    ising_layer(sweeps=3)
    results = {"gradient": gradient, "layer": layer, "mmd": mmd_training()}
    if outdir is not None:
        render_figures(results, outdir)
    return results


def render_figures(results: dict, outdir: str) -> None:
    """Draw the figures of the first three sections of ``dwave/plugins/torch/nn/README.md``.

    Args:
        results (dict): The results that :func:`run` assembles.
        outdir (str): Directory to write ``nn_expectation_gradient.png``, ``nn_ising_layer.png``
            and ``nn_mmd_training.png`` into.
    """
    import figure_style

    # matplotlib takes arrays: every tensor is converted with `.numpy()` before it is drawn

    # Figure 1: the attached derivatives against the exact ones, one panel per kind of bias
    gradient = results["gradient"]
    fig, axes = figure_style.new_figure(ncols=2, height=4.7, sharex=True, sharey=True)
    kinds = (("a linear bias", slice(0, 9)), ("a quadratic bias", slice(9, None)))
    for ax, (name, columns), color in zip(axes, kinds, figure_style.SERIES):
        exact = gradient["exact"][:, columns].flatten().numpy()
        estimated = gradient["estimated"][:, columns].flatten().numpy()
        ax.plot(exact, estimated, color=color, **figure_style.POINTS)
        figure_style.style(ax)
        figure_style.title(ax, f"With respect to {name}: {len(exact)} derivatives")
        ax.set_xlabel("exact derivative, from all 512 configurations")
    for ax in axes:  # after both panels are drawn, so that they share the limits of the line
        figure_style.identity_line(ax)
        ax.set_aspect("equal")
    axes[0].set_ylabel(f"derivative attached by expectation, {gradient['samples']:,} samples")
    figure_style.save(fig, outdir, "nn_expectation_gradient.png")

    # Figure 2: the mean spins of the Ising layer before and after training, and the targets
    layer = results["layer"]
    fig, axes = figure_style.new_figure(ncols=3, height=2.9, sharey=True)
    panels = (("Mean spins at step 1", layer["before"]),
              (f"Mean spins at step {len(layer['losses'])}", layer["after"]),
              ("Target mean spins", layer["targets"]))
    for ax, (name, values) in zip(axes, panels):
        image = ax.imshow(values.numpy(), cmap=figure_style.DIVERGING, vmin=-1, vmax=1,
                          aspect="auto", interpolation="nearest")
        figure_style.style(ax, grid=False)
        figure_style.title(ax, name)
        ax.set_xticks(range(9))  # inputs and spins are numbered from 0, as in the code
        ax.set_yticks(range(4))
        # White lines between the cells, drawn on the minor ticks
        ax.set_xticks([k + 0.5 for k in range(8)], minor=True)
        ax.set_yticks([k + 0.5 for k in range(3)], minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", length=0)
        ax.set_xlabel("spin")
    axes[0].set_ylabel("input")
    colorbar = fig.colorbar(image, ax=axes, shrink=0.9, pad=0.02)
    colorbar.set_label("mean spin", color=figure_style.INK, fontsize=9)
    colorbar.ax.tick_params(colors=figure_style.MUTED, labelcolor=figure_style.INK, labelsize=9)
    colorbar.outline.set_visible(False)
    figure_style.save(fig, outdir, "nn_ising_layer.png")

    # Figure 3: the squared MMD to the held-out data under every kernel, before and after
    mmd = results["mmd"]
    fig, ax = figure_style.new_figure()
    kernels = torch.arange(mmd["before"].shape[1])
    stages = ((mmd["before"], figure_style.CONTEXT, "before training", -0.14),
              (mmd["after"], figure_style.BLUE, "after 300 steps", 0.14))
    points = dict(figure_style.POINTS, markersize=5.5)
    for values, color, name, shift in stages:
        positions = (kernels + shift).expand_as(values).flatten().numpy()
        ax.plot(positions, values.flatten().numpy(), color=color, label=name, **points)
    figure_style.style(ax)
    ax.grid(False, axis="x")
    ax.set_ylim(bottom=-0.1 * mmd["before"].max().item())  # room for the name of the line at zero
    figure_style.reference_line(ax, 0.0, "0 on average for two sets from one distribution",
                                at=0.0, before=True)
    ax.set_xticks(kernels.numpy(), ["headline", *(str(k) for k in kernels[1:].tolist())])
    ax.set_xlabel("kernel: the headline, then the interaction orders 1 to 9")
    ax.set_ylabel("squared MMD to the held-out data")
    figure_style.title(ax, "Distance between new samples of the student and the held-out data")
    figure_style.legend(ax, loc="upper right",
                        title=f"{len(mmd['before'])} repeats, 1000 samples each",
                        title_fontsize=9, alignment="left")
    figure_style.save(fig, outdir, "nn_mmd_training.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", default=None,
                        help="directory for the three figures of the page (default: none)")
    args = parser.parse_args()
    run(args.outdir)
