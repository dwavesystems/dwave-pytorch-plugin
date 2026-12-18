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
"""Block-Gibbs sampling of a Boltzmann machine on a 4-by-4 grid: the blocks, the sweeps that a
chain needs, and sampling with observed spins held fixed.

The script is the long form of the sections "Block-Gibbs sampling" and "Hold observed spins
fixed" of the samplers guide, ``dwave/plugins/torch/samplers/README.md``. It builds a Boltzmann
machine with random biases on the grid, binds a ``BlockSampler`` to it and shows three things:

* The blocks. The sampler colours the graph and redraws all nodes of one colour at once. No edge
  joins two nodes of one block.
* The sweeps that a chain needs. Chains that start from random spins advance by one sweep per
  call. Their mean energy after each sweep is compared with the exact mean energy of the model,
  which the enumeration of the 65536 configurations gives.
* Sampling with observed spins held fixed. These calls start new chains from random spins and
  take their number of sweeps as the keyword ``sweeps``. The mean of every free spin is compared
  with its exact value given the observation, after 1 sweep and after 30. The method
  ``complete`` then fills in the hidden units of a second model, whose hidden units share edges.

With ``--outdir`` the script draws ``samplers_block_gibbs.png``, the figure of the guide, which
needs ``matplotlib``. Offline, a few seconds on a CPU::

    python examples/block_sampler.py [--outdir docs/media]
"""
import argparse

import networkx as nx
import torch

from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import BlockSampler


def run(num_chains: int = 2000, sweeps: int = 30, seed: int = 0, outdir: str | None = None) -> dict:
    """Sample a Boltzmann machine on a 4-by-4 grid with block-Gibbs chains.

    Args:
        num_chains (int): Number of chains, and of samples per observation.
        sweeps (int): Number of sweeps of the chains that start from random spins.
        seed (int): Seed of the biases and of the samplers.
        outdir (str, optional): Directory for the figure, or ``None`` to print only.

    Returns:
        dict: The blocks as lists of nodes, the mean energy of the chains before the first sweep
        and after each sweep, the exact mean energy, and the largest error of a conditional mean
        per number of sweeps.
    """
    generator = torch.Generator().manual_seed(seed)
    graph = nx.grid_2d_graph(4, 4)  # 16 nodes with labels (i, j), and 24 edges
    model = GraphRestrictedBoltzmannMachine(
        graph.nodes, graph.edges,
        linear=0.3 * torch.randn(16, generator=generator),
        quadratic=0.5 * torch.randn(24, generator=generator),
    )
    print(f"A Boltzmann machine on a 4-by-4 grid: {model.n_nodes} nodes and {model.n_edges} edges")

    # The blocks. Without a `colouring` argument the sampler colours the graph itself. The chains
    # start from random spins
    sampler = BlockSampler(model, num_chains=num_chains, seed=seed)
    blocks = [[model.nodes[k] for k in block.tolist()] for block in sampler.partition]
    print(f"The sampler redraws {len(blocks)} blocks in turn; no edge joins two nodes of a block")
    for k, block in enumerate(blocks):
        print(f"  block {k}: " + ", ".join(str(node) for node in block))

    # The sweeps that a chain needs: every call advances every chain by one sweep and returns
    # the chains, and the next call continues from them
    energies = [model.energy(sampler.state).mean().item()]
    for _ in range(sweeps):
        spins = sampler.sample()  # (num_chains, 16)
        energies.append(model.energy(spins).mean().item())
    standard_error = model.energy(spins).std().item() / num_chains ** 0.5

    # The exact mean energy, from every configuration of the 16 spins
    # Every configuration of the 16 spins, one per row: (65536, 16)
    configurations = torch.cartesian_prod(*[torch.tensor([-1.0, 1.0])] * model.n_nodes)
    with torch.no_grad():
        all_energies = model.energy(configurations).double()
    probabilities = torch.softmax(-all_energies, 0)
    exact = float(probabilities @ all_energies)
    shown = [k for k in (0, 1, 2, 5, 10, 20, 30) if k <= sweeps]
    print(f"Mean energy of {num_chains} chains after " + ", ".join(str(k) for k in shown)
          + " sweeps from random spins: " + ", ".join(f"{energies[k]:.2f}" for k in shown)
          + f" (standard error {standard_error:.2f})")
    print(f"Exact mean energy of the model, from its {len(configurations)} configurations: "
          f"{exact:.2f}")

    # Observed spins held fixed. In `partial`, nan marks the spins to sample: all but the nodes
    # (0, 0) to (0, 3), the top of the figure, which are observed at +1. The 12 free spins start
    # at random and take the sweeps that the call states: adjacent free spins need several
    partial = torch.full((1, model.n_nodes), torch.nan)
    partial[0, :4] = 1.0
    kept = (configurations[:, :4] == 1).all(1)
    exact_means = torch.softmax(-all_energies[kept], 0) @ configurations[kept].double()  # (16,)
    errors = {}
    for conditional_sweeps in (1, 30):
        conditional = BlockSampler(model, seed=seed)
        filled = conditional.sample(partial, num_samples=num_chains, sweeps=conditional_sweeps)
        errors[conditional_sweeps] = float((filled[0].mean(0) - exact_means)[4:].abs().max())
    # A mean of n spins has a standard error of at most 1 / sqrt(n); the largest of 12 errors
    # is about twice that when the samples follow the conditional distribution
    print(f"Largest error among the means of the 12 free spins, given the nodes (0, 0) to (0, 3) "
          f"at +1, from {num_chains} samples: {errors[1]:.2f} after 1 sweep, {errors[30]:.2f} "
          f"after 30 sweeps; one mean has a standard error of up to {num_chains ** -0.5:.3f}")

    # Hidden units that share edges: the four inner nodes of the grid. Their values given an
    # observation have no closed form, so `complete` samples them, here with 5 sweeps
    hidden = [(1, 1), (1, 2), (2, 1), (2, 2)]
    torch.manual_seed(seed)  # a new model starts with random quadratic biases
    latent = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges, hidden_nodes=hidden)
    latent_sampler = BlockSampler(latent, num_chains=500, seed=seed)
    observations = spins[:500, latent.visible_idx]  # stand-in data: the 12 visible columns
    completed = latent_sampler.complete(observations, sweeps=5)  # (500, 1, 16)
    # The sampler is new, so its chains take 30 sweeps before they stand for the model
    latent.quasi_objective(data=completed, samples=latent_sampler.sample(sweeps=30)).backward()
    print(f"Completing {tuple(observations.shape)} observations of a model with "
          f"{latent.n_hidden} hidden units that share edges gives {tuple(completed.shape)} spins; "
          f"the objective's gradient has {latent.quadratic.grad.numel()} entries for the edges")

    # One checkpoint holds the chains together with the model's parameters and its graph
    print("A checkpoint of the sampler holds: " + ", ".join(latent_sampler.state_dict()))

    if outdir is not None:
        render_figure(graph, blocks, energies, exact, num_chains, outdir)
    return dict(blocks=blocks, energies=energies, exact=exact, errors=errors)


def render_figure(graph: nx.Graph, blocks: list, energies: list, exact: float, num_chains: int,
                  outdir: str) -> None:
    """Draw ``samplers_block_gibbs.png``: the blocks on the grid, and the mean energy of the
    chains after each sweep against the exact mean energy.

    Args:
        graph (nx.Graph): The grid, with nodes labelled ``(i, j)``: ``i`` counts from the top
            and ``j`` from the left.
        blocks (list): The blocks of the sampler, each a list of nodes.
        energies (list): The mean energy of the chains before the first sweep and after each.
        exact (float): The exact mean energy of the model.
        num_chains (int): Number of chains that the mean energy is taken over.
        outdir (str): Directory to write the figure into.
    """
    import figure_style as fs

    fig, (left, right) = fs.new_figure(ncols=2, gridspec_kw=dict(width_ratios=[1.0, 1.5]))

    # Left: the grid with the nodes (0, j) at the top, one colour per block
    for (i_a, j_a), (i_b, j_b) in graph.edges:
        left.plot([j_a, j_b], [-i_a, -i_b], color=fs.CONTEXT, linewidth=1.3, zorder=1)
    nodes = {**fs.POINTS, "markersize": 17}
    for k, block in enumerate(blocks):
        left.plot([j for _, j in block], [-i for i, _ in block],
                  color=fs.SERIES[k], label=f"block {k}", zorder=2, **nodes)
    left.set_aspect("equal")
    left.set_xlim(-0.45, 3.45)
    left.set_ylim(-3.95, 0.45)
    left.set_axis_off()
    fs.title(left, "No edge joins two nodes of one block")
    fs.legend(left, loc="lower center", ncol=len(blocks), bbox_to_anchor=(0.5, -0.02),
              markerscale=0.55, handletextpad=0.3)

    # Right: the mean energy of the chains after each sweep
    right.plot(range(len(energies)), energies, color=fs.GREEN, linewidth=2, marker="o",
               markersize=5.5, markeredgecolor="white", markeredgewidth=0.9)
    fs.style(right)
    fs.reference_line(right, exact, f"exact {exact:.2f}".replace("-", "\u2212"), at=0.0,
                      before=True)
    right.set_ylim(bottom=min(energies) - 0.55)
    right.set_xlabel("sweeps since the random start")
    right.set_ylabel(f"mean energy of {num_chains} chains")
    fs.title(right, "Mean energy of the chains after each sweep")
    fs.save(fig, outdir, "samplers_block_gibbs.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", default=None,
                        help="directory for the figure samplers_block_gibbs.png (default: none)")
    args = parser.parse_args()
    run(outdir=args.outdir)
