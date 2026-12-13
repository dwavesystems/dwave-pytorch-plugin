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
"""Quickstart: train a Boltzmann machine on data with persistent block-Gibbs chains, and check
the result.

The script builds a *teacher*, a Boltzmann machine on a 4-by-4 grid with random biases, and
draws 4000 samples of it as data. It then fits a second model on the same graph to the data: at
every step a ``BlockSampler`` advances 500 persistent Markov chains by one sweep, and
``quasi_objective`` turns a batch of data and the states of the chains into a scalar whose
gradient estimates the gradient of the negative log likelihood. The value of that scalar is not
a likelihood, so the script checks the result in two other ways. It compares the statistics that
training matches, the mean of every spin and the mean product of the two spins of every edge,
between the data and fresh samples of the model, before and after training. And it compares the
learned quadratic biases with the teacher's, which is possible only because the data come from a
known model.

The script is the long form of the section "Train a model on data" of the models guide,
``dwave/plugins/torch/models/README.md``. With ``--outdir`` it draws the figure of that section,
``models_training.png``, which needs ``matplotlib``. Offline, a few seconds on a CPU::

    python examples/quickstart.py [--outdir docs/media]
"""
import argparse

import networkx as nx
import torch

from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import BlockSampler


def run(num_steps: int = 500, seed: int = 0, outdir: str | None = None) -> dict:
    """Fit a Boltzmann machine to samples of a teacher and compare the two.

    Args:
        num_steps (int): Number of gradient steps.
        seed (int): Seed of the teacher's biases, of the initial biases of the model and of the
            batches; the three samplers are seeded with ``seed``, ``seed + 1`` and ``seed + 2``.
        outdir (str, optional): Directory for the figure, or ``None`` to print only.

    Returns:
        dict: The largest gaps between the statistics of the data and those of fresh samples of
        the model, before and after training, and the correlation between the learned quadratic
        biases and the teacher's.
    """
    torch.manual_seed(seed)
    graph = nx.grid_2d_graph(4, 4)  # 16 nodes and 24 edges; a node can be any hashable label

    # Stand-in for your data: samples of a teacher model with random biases. Each of 4000 Markov
    # chains starts from random spins and makes 100 sweeps at inverse temperature 1: the
    # schedule lists the inverse temperature of every sweep, a sweep being an update of every spin
    teacher = GraphRestrictedBoltzmannMachine(
        graph.nodes, graph.edges, linear=0.3 * torch.randn(16), quadratic=0.5 * torch.randn(24)
    )
    data = BlockSampler(teacher, num_chains=4000, schedule=[1.0] * 100, seed=seed).sample()
    print(f"Data: {data.shape[0]} rows of {data.shape[1]} spins, {data.dtype}")

    def fresh_samples(model: GraphRestrictedBoltzmannMachine) -> torch.Tensor:
        """New samples of a model, drawn like the data: 4000 chains of 100 sweeps each. A new
        sampler starts from random spins, so it needs many sweeps."""
        return BlockSampler(model, num_chains=4000, schedule=[1.0] * 100, seed=seed + 2).sample()

    # A new model starts with linear biases of zero and small random quadratic biases
    model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
    quadratic_before = model.quadratic.detach().clone()

    def statistics(spins: torch.Tensor) -> torch.Tensor:
        """The 16 mean spins followed by the 24 mean products of the two spins of an edge."""
        return torch.cat(model.sufficient_statistics(spins))

    statistics_before = statistics(fresh_samples(model))

    # The chains are persistent: with the default schedule, every call of sampler.sample()
    # continues them by one sweep, and the model changes a little between two calls
    sampler = BlockSampler(model, num_chains=500, seed=seed + 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    for step in range(num_steps):
        batch = data[torch.randint(len(data), (500,))]  # any size: it need not equal num_chains
        optimizer.zero_grad()
        # The gradient of this scalar is the difference of the statistics, data minus samples
        model.quasi_objective(batch, sampler.sample()).backward()
        optimizer.step()

    # The check: statistics of the data against statistics of fresh samples of the model
    statistics_data = statistics(data)
    statistics_after = statistics(fresh_samples(model))
    gaps = {}
    for name, values in (("before", statistics_before), ("after", statistics_after)):
        gap = (statistics_data - values).abs()
        gaps[name] = (float(gap[:16].max()), float(gap[16:].max()))
        print(f"Largest gap between data and fresh samples {name} training: {gaps[name][0]:.3f} "
              f"for a mean spin, {gaps[name][1]:.3f} for a product along an edge")
    quadratic_after = model.quadratic.detach().clone()
    quadratic_teacher = teacher.quadratic.detach()
    correlation = float(torch.corrcoef(torch.stack([quadratic_after, quadratic_teacher]))[0, 1])
    error = float((quadratic_after - quadratic_teacher).abs().max())
    print(f"Learned against teacher's quadratic biases: correlation {correlation:.4f}, "
          f"largest difference {error:.3f}")

    if outdir is not None:
        render_training(statistics_data, statistics_before, statistics_after, quadratic_teacher,
                        quadratic_before, quadratic_after, outdir)
    return dict(gap_before=gaps["before"], gap_after=gaps["after"], correlation=correlation,
                error=error)


def render_training(statistics_data: torch.Tensor, statistics_before: torch.Tensor,
                    statistics_after: torch.Tensor, quadratic_teacher: torch.Tensor,
                    quadratic_before: torch.Tensor, quadratic_after: torch.Tensor,
                    outdir: str) -> None:
    """Draw ``models_training.png``: the statistics of fresh samples of the model against those
    of the data, and the quadratic biases of the model against the teacher's, before and after
    training.

    Args:
        statistics_data (torch.Tensor): The mean spins and the mean products along the edges of
            the data.
        statistics_before (torch.Tensor): The same for fresh samples of the untrained model.
        statistics_after (torch.Tensor): The same for fresh samples of the trained model.
        quadratic_teacher (torch.Tensor): The quadratic biases of the teacher.
        quadratic_before (torch.Tensor): The initial quadratic biases of the model.
        quadratic_after (torch.Tensor): The quadratic biases of the trained model.
        outdir (str): Directory to write the figure into.
    """
    import figure_style as fs

    fig, (left, right) = fs.new_figure(ncols=2)
    panels = (
        (left, statistics_data, statistics_before, statistics_after),
        (right, quadratic_teacher, quadratic_before, quadratic_after),
    )
    for ax, reference, before, after in panels:
        ax.plot(reference.tolist(), before.tolist(), color=fs.CONTEXT, label="before training",
                **fs.POINTS)
        ax.plot(reference.tolist(), after.tolist(), color=fs.BLUE, label="after training",
                **fs.POINTS)
        fs.style(ax)
        fs.identity_line(ax)
        fs.legend(ax, loc="upper left")
    left.set_xlabel("statistic of the data")
    left.set_ylabel("statistic of fresh samples of the model")
    fs.title(left, "Samples of the trained model have the statistics of the data")
    right.set_xlabel("quadratic bias of the teacher")
    right.set_ylabel("quadratic bias of the model")
    fs.title(right, "The learned quadratic biases recover the teacher's")
    fs.save(fig, outdir, "models_training.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", default=None,
                        help="directory for the figure of the models guide (default: none)")
    args = parser.parse_args()
    run(outdir=args.outdir)
