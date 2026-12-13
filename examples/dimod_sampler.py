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
"""A dimod sampler behind the interface of the plugin's samplers: reads as tensors, and the
temperature of a device.

The script is the long form of the section "A QPU or any dimod sampler" of the samplers guide,
``dwave/plugins/torch/samplers/README.md``. ``dimod`` is D-Wave's library of sampler interfaces,
and the sampler of a quantum processing unit (QPU) is one of its samplers. A device samples at a
temperature of its own, so its reads follow a model only after the model's biases are rescaled.
The script shows the procedure with a classical stand-in for a QPU: the simulated-annealing
sampler of ``dwave-samplers``, set to run its chains at an inverse temperature of 3.

* A ``DimodSampler`` wraps the device and returns its reads as a tensor.
* ``model.estimate_beta(reads)`` measures the inverse temperature of the reads against the
  model's own biases, and dividing the sampler's ``prefactor`` by the estimate corrects it.
* The energies of the reads, before and after the correction, are compared with the energies of
  the model's own samples, which a ``BlockSampler`` draws at inverse temperature 1.
* The submitted model, the clipping ranges and the keyword arguments of a call are shown last.

With ``--outdir`` the script draws ``samplers_device_temperature.png``, the figure of the guide,
which needs ``matplotlib``. The script itself needs ``dwave-samplers``. Offline, a few seconds on
a CPU::

    python examples/dimod_sampler.py [--outdir docs/media]
"""
import argparse

import networkx as nx
import torch

from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import BlockSampler, DimodSampler
from dwave.samplers import SimulatedAnnealingSampler


def run(num_reads: int = 1000, device_beta: float = 3.0, seed: int = 0,
        outdir: str | None = None) -> dict:
    """Sample a Boltzmann machine on a 4-by-4 grid through a dimod sampler at another temperature.

    Args:
        num_reads (int): Number of reads of every submission, and of the model's own samples.
        device_beta (float): The inverse temperature at which the stand-in device samples.
        seed (int): Seed of the biases, of the device and of the block sampler.
        outdir (str, optional): Directory for the figure, or ``None`` to print only.

    Returns:
        dict: The estimates of the inverse temperature of the reads before and after the
        correction, the corrected prefactor, and the energies of the three samples.
    """
    generator = torch.Generator().manual_seed(seed)
    graph = nx.grid_2d_graph(4, 4)  # 16 nodes and 24 edges
    model = GraphRestrictedBoltzmannMachine(
        graph.nodes, graph.edges,
        linear=0.3 * torch.randn(16, generator=generator),
        quadratic=0.5 * torch.randn(24, generator=generator),
    )

    # The stand-in device: with beta_range=[3, 3] the sampler runs its chains at beta = 3, so
    # given biases with energy H it samples exp(-3 H). The seed is for a repeatable example only:
    # it goes with every submission, and in a training loop it would replay the same draws
    device = SimulatedAnnealingSampler()
    sampler = DimodSampler(
        model, device,
        sample_kwargs=dict(num_reads=num_reads, beta_range=[device_beta, device_beta], seed=seed),
    )
    reads = sampler.sample()  # (num_reads, 16), drawn at prefactor 1
    before = model.estimate_beta(reads)
    print(f"{tuple(reads.shape)} reads at prefactor {sampler.prefactor:.2f}: estimated inverse "
          f"temperature {before:.2f} (the device runs at {device_beta:g})")

    # The correction: reads drawn at prefactor p from a device at beta have the estimate
    # beta * p, and the goal is 1
    sampler.prefactor /= before
    corrected = sampler.sample()
    after = model.estimate_beta(corrected)
    print(f"{tuple(corrected.shape)} reads at prefactor {sampler.prefactor:.2f}: estimated "
          f"inverse temperature {after:.2f}")

    # What the reads are compared against: the model's own samples, one chain per row
    own = BlockSampler(model, num_chains=num_reads, schedule=[1.0] * 100, seed=seed).sample()
    with torch.no_grad():
        energies = {
            "the model's own samples": model.energy(own),
            "reads at prefactor 1": model.energy(reads),
            "reads at the corrected prefactor": model.energy(corrected),
        }
    lowest = min(float(energy.min()) for energy in energies.values())
    for name, energy in energies.items():
        at_lowest = float((energy < lowest + 1e-4).float().mean())
        print(f"Energy of {name}: mean {float(energy.mean()):.2f}, standard deviation "
              f"{float(energy.std()):.2f}; share of the rows at the lowest energy seen "
              f"{at_lowest:.2f}")

    # What is submitted: the model's biases times the prefactor, as a dimod model
    bqm = sampler.to_bqm()
    ratio = bqm.get_linear(model.nodes[0]) / model.linear[0].item()
    print(f"The submitted model is a dimod {type(bqm).__name__} of {bqm.num_variables} variables "
          f"and {bqm.num_interactions} interactions; its biases are {ratio:.2f} times the model's")

    # The ranges clip the scaled biases. A clipped bias means reads of another model
    clipping = DimodSampler(model, device, prefactor=sampler.prefactor,
                            quadratic_range=(-0.2, 0.2))
    scaled = sampler.prefactor * model.quadratic.detach()
    submitted = torch.tensor([clipping.to_bqm().get_quadratic(*edge) for edge in model.edges])
    print(f"With quadratic_range=(-0.2, 0.2), {int((submitted != scaled).sum())} of "
          f"{model.n_edges} quadratic biases are clipped")

    # Keyword arguments of a call go to the device for that call and take precedence
    print(f"sampler.sample(num_reads=100) returns {tuple(sampler.sample(num_reads=100).shape)}")

    if outdir is not None:
        render_figure(energies, before, after, device_beta, outdir)
    return dict(before=before, after=after, prefactor=sampler.prefactor, energies=energies)


def render_figure(energies: dict, before: float, after: float, device_beta: float,
                  outdir: str) -> None:
    """Draw ``samplers_device_temperature.png``: the cumulative distribution of the energy of the
    reads, before and after the correction, against that of the model's own samples.

    Args:
        energies (dict): The energies of the model's own samples, of the reads at prefactor 1
            and of the reads at the corrected prefactor, in this order.
        before (float): The estimate of the inverse temperature of the reads at prefactor 1.
        after (float): The estimate for the reads at the corrected prefactor.
        device_beta (float): The inverse temperature of the device.
        outdir (str): Directory to write the figure into.
    """
    import figure_style as fs

    fig, ax = fs.new_figure()
    own, reads, corrected = energies.values()
    series = (
        (own, fs.CONTEXT, 5.0, "the model's own samples (block Gibbs)"),
        (reads, fs.BLUE, 2.0,
         f"reads at prefactor 1: inverse temperature estimated at {before:.1f}"),
        (corrected, fs.VERMILLION, 2.0,
         f"reads at prefactor 1 / {before:.1f}: estimated at {after:.1f}"),
    )
    for energy, color, width, label in series:
        ordered = energy.sort().values
        share = torch.arange(1, len(ordered) + 1) / len(ordered)
        ax.step(ordered.tolist(), share.tolist(), where="post", color=color, linewidth=width,
                label=label)
    fs.style(ax)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel("energy under the model's own biases")
    ax.set_ylabel("share of the rows at or below this energy")
    fs.title(ax, f"Energy of the reads of a device at inverse temperature {device_beta:g}")
    fs.legend(ax, loc="lower right")
    fs.save(fig, outdir, "samplers_device_temperature.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", default=None,
                        help="directory for the figure samplers_device_temperature.png "
                             "(default: none)")
    args = parser.parse_args()
    run(outdir=args.outdir)
