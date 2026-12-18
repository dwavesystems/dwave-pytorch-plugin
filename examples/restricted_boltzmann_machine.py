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
"""Hidden units: a restricted Boltzmann machine trained on noisy copies of four patterns.

The data are 4000 copies of four random patterns of 12 spins, each spin flipped with probability
0.1. The model is a restricted Boltzmann machine with 12 visible and 6 hidden units: every edge
joins a visible unit to a hidden one, so no two hidden units share an edge and the model sums
them out in closed form. Training is the loop of ``examples/quickstart.py`` with persistent
chains; it needs only the visible columns, of the data and of the samples. The script then draws
fresh samples and measures how far their visible spins are from the nearest pattern, next to the
data and to random spins, and it checks that number against the model's exact probabilities of
all 4096 observations. It also counts how often each pattern occurs, which the distance cannot
see: the model gives one pattern a share of 0.32 where the data have 0.24, and the exact
probabilities show that this is the model and not its sampler. It ends with what else the closed
form gives, the free energy and the expected hidden spins, and with the one change that hidden
units which share an edge require: completing every observation with sampled values of the
hidden units.

The script is the long form of the section "Hidden units" of the models guide,
``dwave/plugins/torch/models/README.md``. With ``--outdir`` it draws the figure of that section,
``models_hidden_units.png``, which needs ``matplotlib``. Offline, a few seconds on a CPU::

    python examples/restricted_boltzmann_machine.py [--outdir docs/media]
"""
import argparse
import itertools

import torch

from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import BlockSampler

ROWS_SHOWN = 12  # rows that the figure shows for each pattern


def run(device: str = "cpu", outdir: str | None = None) -> dict:
    """Fit a restricted Boltzmann machine (a bipartite graph-restricted Boltzmann machine) with a
    two-block Gibbs sampler to noisy copies of four patterns, and check its samples.

    Args:
        device (str): Device on which to train and to sample, e.g. "cpu" or "cuda".
        outdir (str, optional): Directory for the figure, or ``None`` to print only.

    Returns:
        dict: The mean share of the spins of a row that differ from the nearest pattern, for
        fresh samples of the model, for the data, for random spins and exactly for the model;
        and the share of the rows that are nearest to each pattern, for the samples, for the
        data and exactly for the model.
    """
    # Data: 4000 copies of four random patterns of 12 spins, each spin flipped with probability 0.1
    generator = torch.Generator().manual_seed(0)
    patterns = 2.0 * torch.randint(0, 2, (4, 12), generator=generator) - 1
    flips = 1 - 2.0 * (torch.rand(4000, 12, generator=generator) < 0.1)
    data = patterns[torch.randint(0, 4, (4000,), generator=generator)] * flips

    visible = [f"visible{i}" for i in range(12)]
    hidden = [f"hidden{j}" for j in range(6)]
    edges = [(v, u) for v in visible for u in hidden]  # no edge joins two hidden units
    # The one draw of a model, its random initial quadratic biases, takes a generator
    rbm = GraphRestrictedBoltzmannMachine(
        visible + hidden, edges, hidden_nodes=hidden, generator=generator
    )

    # The two layers of a restricted Boltzmann machine are the two blocks of a block-Gibbs sampler:
    # each sweep samples all units of one layer given the other layer, and then the other layer.
    # The sampler finds the two blocks itself, by colouring the graph; the argument
    # colouring=lambda node: node in hidden would name them. The sampler holds the model, so
    # moving the sampler moves the model as well. Its persistent Markov chains provide the
    # negative phase (persistent contrastive divergence).
    sampler = BlockSampler(rbm, num_chains=500, seed=0).to(device)
    patterns, data = patterns.to(device), data.to(device)

    optimizer = torch.optim.SGD(rbm.parameters(), lr=0.05)
    for step in range(500):
        # A batch of the data, shape (500, 12): the visible units only
        batch = data[torch.randint(len(data), (500,), generator=generator)]

        # Negative phase: advance the persistent chains by one sweep, and keep the visible columns
        samples = sampler.sample()[:, rbm.visible_idx]  # (500, 12): the visible columns of all 18

        optimizer.zero_grad()

        # The hidden units of a restricted Boltzmann machine are not adjacent, so the objective
        # sums them out exactly: for the observations (the positive phase) and for the samples.
        # Whole samples, samples=sampler.sample(), give the same expected gradient with a higher
        # variance.
        rbm.quasi_objective(data=batch, samples=samples).backward()
        optimizer.step()

    def differing(spins: torch.Tensor) -> torch.Tensor:
        """Share of the spins of every row that differ from each of the four patterns."""
        return (spins[:, None, :] != patterns).float().mean(-1)

    def distance(spins: torch.Tensor) -> float:
        """Mean share of the spins of a row that differ from the nearest pattern."""
        return float(differing(spins).min(-1).values.mean())

    def shares(spins: torch.Tensor) -> list[float]:
        """Share of the rows that are nearest to each of the four patterns."""
        nearest = differing(spins).argmin(-1)
        return (torch.bincount(nearest, minlength=4) / len(spins)).tolist()

    # Fresh samples: new chains that start from random spins and make 200 sweeps. A sample holds
    # all 18 nodes; rbm.visible_idx holds the positions of the visible nodes among them
    fresh = BlockSampler(rbm, num_chains=2000, seed=1).to(device).sample(sweeps=200)
    fresh_visible = fresh[:, rbm.visible_idx]
    random_spins = (2.0 * torch.randint(0, 2, (2000, 12), generator=generator) - 1).to(device)

    # The same two numbers without sampling: the free energy gives the probability of each of
    # the 2 ** 12 observations, up to the constant that the softmax divides out
    observations = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=12)), device=device)
    with torch.no_grad():
        probabilities = torch.softmax(-rbm.free_energy(observations).double(), 0)
    nearest = differing(observations)
    exact = float((probabilities * nearest.min(-1).values).sum())
    exact_shares = [float(probabilities[nearest.argmin(-1) == k].sum()) for k in range(4)]

    results = dict(samples=distance(fresh_visible), data=distance(data),
                   random=distance(random_spins), exact=exact,
                   shares_samples=shares(fresh_visible), shares_data=shares(data),
                   shares_exact=exact_shares)
    print("Mean share of the spins of a row that differ from the nearest pattern:")
    print(f"  fresh samples of the model {results['samples']:.3f}, data {results['data']:.3f}, "
          f"random spins {results['random']:.3f}")
    print(f"  the model exactly, from its probabilities of all 4096 observations: {exact:.3f}")
    # How often each pattern occurs, which the distance cannot see. Samples that differ from the
    # data here leave two readings: a model that over-weights a pattern, or chains that have not
    # mixed between the patterns. The exact shares of the model decide between the two
    print("Share of the rows that are nearest to each pattern:")
    for name, label in (("data", "data"), ("samples", "fresh samples"), ("exact", "the model")):
        formatted = ", ".join(f"{share:.2f}" for share in results[f"shares_{name}"])
        print(f"  {label}: {formatted}")

    # What else the closed form gives. The free energy of an observation is its energy with the
    # hidden units summed out: the lower it is, the likelier the observation
    with torch.no_grad():
        free_patterns = rbm.free_energy(patterns)
        free_random = rbm.free_energy(random_spins)
    print(f"Free energy: {float(free_patterns.mean()):.1f} on average for the four patterns, "
          f"{float(free_random.mean()):.1f} for random spins")
    # What the hidden units encode. pad_visible marks them as unknown (nan) beside each row, and
    # conditional_expectation replaces every unknown by its expected spin given the row. The six
    # columns that rbm.hidden_idx selects are the nodes of rbm.hidden_nodes, in that order
    codes = rbm.conditional_expectation(rbm.pad_visible(patterns))[:, rbm.hidden_idx]  # (4, 6)
    print("Signs of the expected hidden spins given each of the four patterns:")
    for row in codes.sign().int().tolist():
        print("  " + " ".join(f"{sign:+d}" for sign in row))

    # Hidden units that share an edge cannot be summed out: free_energy raises, and so does
    # quasi_objective when it is given rows of visible spins only. The sampler fills the hidden
    # spins in instead: for every row it starts from random hidden spins and makes the five
    # sweeps that the call states, with the visible spins held fixed. That takes any number of
    # rows and leaves the chains alone.
    connected = GraphRestrictedBoltzmannMachine(
        visible + hidden, edges + [("hidden0", "hidden1")], hidden_nodes=hidden, generator=generator
    )
    sampler = BlockSampler(connected, num_chains=500, seed=0).to(device)
    # Shape (500, 1, 18): each row of the batch with its hidden spins sampled
    completed = sampler.complete(batch, sweeps=5)
    # Whole rows on both sides
    connected.quasi_objective(data=completed, samples=sampler.sample()).backward()
    print(f"With an edge between two hidden units (connected_hidden={connected.connected_hidden}): "
          f"observations completed to shape {tuple(completed.shape)}")

    if outdir is not None:
        render_hidden_units(patterns.cpu(), data.cpu(), fresh_visible.cpu(), outdir)
    return results


def render_hidden_units(patterns: torch.Tensor, data: torch.Tensor, samples: torch.Tensor,
                        outdir: str) -> None:
    """Draw ``models_hidden_units.png``: the four patterns, rows of the data and rows of fresh
    samples of the model, the rows grouped by the pattern they are nearest to.

    Args:
        patterns (torch.Tensor): The four patterns, of shape ``(4, 12)``.
        data (torch.Tensor): The data, of shape ``(rows, 12)``.
        samples (torch.Tensor): The visible spins of fresh samples of the model, of shape
            ``(rows, 12)``.
        outdir (str): Directory to write the figure into.
    """
    from matplotlib.patches import Patch

    import figure_style as fs

    def first_rows(spins: torch.Tensor) -> torch.Tensor:
        """For each pattern in turn, the first ``ROWS_SHOWN`` rows, in the order given, whose
        nearest pattern it is. Nothing is sorted or selected by distance."""
        nearest = (spins[:, None, :] != patterns).float().mean(-1).argmin(-1)
        return torch.cat([spins[nearest == k][:ROWS_SHOWN] for k in range(len(patterns))])

    num_rows = ROWS_SHOWN * len(patterns)
    shown = patterns.repeat_interleave(ROWS_SHOWN, 0)
    pictures = (
        ("The four patterns", shown),
        (f"Data: {ROWS_SHOWN} rows per pattern", first_rows(data)),
        (f"Model samples: {ROWS_SHOWN} rows per pattern", first_rows(samples)),
    )
    # How representative the rows are: their flipped spins, to hold against the numbers above
    flipped = [int((spins != shown).sum()) for _, spins in pictures[1:]]
    print(f"Rows of the figure: {flipped[0]} of {shown.numel()} spins differ from the pattern "
          f"in the rows of the data, {flipped[1]} in the rows of the samples")
    fig, axes = fs.new_figure(ncols=3, height=3.6, sharey=True)
    for ax, (name, spins) in zip(axes, pictures):
        ax.imshow(spins.numpy(), cmap=fs.spin_colormap(), vmin=-1, vmax=1, aspect="auto",
                  interpolation="nearest")
        # A gap in the colour of the page separates the groups of rows
        for boundary in range(ROWS_SHOWN, num_rows, ROWS_SHOWN):
            ax.axhline(boundary - 0.5, color="white", linewidth=2.5)
        fs.style(ax, grid=False)
        fs.title(ax, name)
        ax.set_xticks(range(0, patterns.shape[1], 2))
        ax.set_xlabel("visible unit")
    centres = [ROWS_SHOWN * k + (ROWS_SHOWN - 1) / 2 for k in range(len(patterns))]
    axes[0].set_yticks(centres, labels=[str(k + 1) for k in range(len(patterns))])
    axes[0].set_ylabel("nearest pattern")
    keys = [Patch(facecolor=fs.BLUE, label="spin +1"),
            Patch(facecolor=fs.EMPTY, edgecolor=fs.GRID, label="spin −1")]
    fs.legend(axes[2], handles=keys, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              handlelength=1.0, handleheight=1.0)
    fs.save(fig, outdir, "models_hidden_units.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cpu", help='device to train on (default: "cpu")')
    parser.add_argument("--outdir", default=None,
                        help="directory for the figure of the models guide (default: none)")
    args = parser.parse_args()
    run(device=args.device, outdir=args.outdir)
