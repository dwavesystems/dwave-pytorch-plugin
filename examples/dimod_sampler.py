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
"""A dimod sampler behind the interface of the plugin's samplers: reads as tensors, the
inverse temperature of a device, and a model that is embedded in a hardware graph.

The script is the long form of two sections of the samplers guide,
``dwave/plugins/torch/samplers/README.md``: "A QPU or any dimod sampler" and "A graph that the
QPU lacks: qubit chains". ``dimod`` is D-Wave's library of sampler interfaces, and the sampler of
a quantum processing unit (QPU) is one of its samplers. Everything here runs offline, on
classical stand-ins for a QPU: the simulated-annealing sampler of ``dwave-samplers``. Nothing ran
on hardware.

The first part is about the inverse temperature. A device samples at an inverse temperature of
its own, so its reads follow a model only after the model's biases are rescaled. The stand-in
runs at an inverse temperature of 3.

* A ``DimodSampler`` wraps the device and returns its reads as a tensor.
* ``fit_inverse_temperature(model, reads)`` measures the inverse temperature of the reads against
  the model's own biases, and dividing the sampler's ``prefactor`` by the estimate corrects it.
* The energies of the reads, before and after the correction, are compared with the energies of
  the model's own samples, which a ``BlockSampler`` draws at inverse temperature 1.
* A device that is too cold gives an infinite estimate, which is no prefactor: the prefactor is
  halved until the estimate is finite.
* The submitted model, the clipping ranges with the count of clipped biases, and the keyword
  arguments of a call are shown last.

The second part is about chains of qubits. A model on a graph that the hardware graph does not
contain is embedded: every node becomes a chain of qubits. D-Wave's composites do this around
the device's sampler, and a ``DimodSampler`` wraps the composition. The stand-in accepts only
problems on a Zephyr graph and samples at inverse temperature 1, so that every departure of the
reads from the model is the work of the chains of qubits. The script measures it at six chain
strengths, and at the two strongest once more with 100 times as many sweeps of the stand-in.

With ``--outdir`` the script draws ``samplers_device_temperature.png`` and
``samplers_chains.png``, the figures of the guide, which needs ``matplotlib``. Offline, about
ten seconds on a CPU::

    python examples/dimod_sampler.py [--outdir docs/media]
"""
import argparse
import math

import dimod
import minorminer
import networkx as nx
import torch
from dwave.graphs import zephyr_graph
from dwave.preprocessing import SpinReversalTransformComposite
from dwave.system import FixedEmbeddingComposite

from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.pseudolikelihood import fit_inverse_temperature
from dwave.plugins.torch.samplers import BlockSampler, DimodSampler
from dwave.samplers import SimulatedAnnealingSampler

# The strengths of the couplings that hold the qubits of a chain together
CHAIN_STRENGTHS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def run(num_reads: int = 1000, device_beta: float = 3.0, seed: int = 0,
        outdir: str | None = None) -> dict:
    """Sample a Boltzmann machine on a 4-by-4 grid through a dimod sampler that runs at another
    inverse temperature.

    Args:
        num_reads (int): Number of reads of every submission, and of the model's own samples.
        device_beta (float): The inverse temperature at which the stand-in device samples.
        seed (int): Seed of the biases, of the device and of the block sampler.
        outdir (str, optional): Directory for the figure, or ``None`` to print only.

    Returns:
        dict: The estimates of the inverse temperature of the reads before and after the
        correction, the corrected prefactor, the energies of the three samples, and the
        estimates of the rounds that calibrate a device too cold to measure.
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
    fit = fit_inverse_temperature(model, reads)
    before = float(fit.beta)
    print(f"{tuple(reads.shape)} reads at prefactor {sampler.prefactor:.2f}: estimated inverse "
          f"temperature {before:.2f} with standard error {float(fit.standard_error):.2f} (the "
          f"device runs at {device_beta:g})")

    # The correction: reads drawn at prefactor p from a device at beta have the estimate
    # beta * p, and the goal is 1. Only a finite, positive estimate is a divisor
    if fit.beta == torch.inf:
        sampler.prefactor /= 2  # too cold to measure: see below
    elif fit.beta > 0:
        sampler.prefactor /= before
    else:  # a negative estimate, usually a sign error upstream, which no prefactor repairs
        raise ValueError("the reads contradict the model's biases")
    corrected = sampler.sample()
    after = float(fit_inverse_temperature(model, corrected).beta)
    print(f"{tuple(corrected.shape)} reads at prefactor {sampler.prefactor:.2f}: estimated "
          f"inverse temperature {after:.2f}")

    # What the reads are compared against: the model's own samples, one chain per row
    own = BlockSampler(model, num_chains=num_reads, seed=seed).sample(sweeps=100)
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

    # A device too cold to measure. At beta = 400 no spin of any read stands against its
    # effective field, so the estimate is infinite and gives no prefactor. Halve the prefactor
    # and measure again. Once the estimate is finite, divide by it, and repeat: an estimate from
    # few excited spins is rough
    cold = DimodSampler(
        model, device, sample_kwargs=dict(num_reads=num_reads, beta_range=[400, 400], seed=seed)
    )
    rounds = []
    for _ in range(6):
        fit = fit_inverse_temperature(model, cold.sample())
        rounds.append(float(fit.beta))
        if fit.beta == torch.inf:
            cold.prefactor /= 2
        elif fit.beta > 0:
            cold.prefactor /= float(fit.beta)
        else:
            raise ValueError("the reads contradict the model's biases")
    print("A device at inverse temperature 400, estimates of six rounds: "
          + ", ".join(f"{estimate:.2f}" for estimate in rounds)
          + f"; the prefactor ends at {cold.prefactor:.5f}, and 1 / 400 is {1 / 400:.5f}")

    # What is submitted: the model's biases times the prefactor, as a dimod model
    bqm = sampler.to_bqm()
    ratio = bqm.get_linear(model.nodes[0]) / model.linear[0].item()
    print(f"The submitted model is a dimod {type(bqm).__name__} of {bqm.num_variables} variables "
          f"and {bqm.num_interactions} interactions; its biases are {ratio:.2f} times the model's")

    # The ranges clip the scaled biases. A clipped bias means reads of another model, and the
    # sampler counts the biases that its latest call clipped
    clipping = DimodSampler(model, device, prefactor=sampler.prefactor,
                            quadratic_range=(-0.2, 0.2))
    clipping.to_bqm()  # counts without a submission
    print(f"With quadratic_range=(-0.2, 0.2), {clipping.num_clipped[1]} of {model.n_edges} "
          f"quadratic biases are clipped; without ranges, {sampler.num_clipped}")

    # Keyword arguments of a call go to the device for that call and take precedence
    print(f"sampler.sample(num_reads=100) returns {tuple(sampler.sample(num_reads=100).shape)}")

    if outdir is not None:
        render_figure(energies, before, after, device_beta, outdir)
    return dict(before=before, after=after, prefactor=sampler.prefactor, energies=energies,
                cold_rounds=rounds)


def run_chains(num_reads: int = 20000, seed: int = 0, outdir: str | None = None) -> dict:
    """Sample a model on a complete graph through an embedding in a Zephyr graph, and measure
    what the chains of qubits do to the reads.

    A classical sampler at inverse temperature 1 that accepts only problems on the hardware
    graph stands in for a QPU. It samples the embedded problem as it is given, so the reads
    differ from the model only through the chains of qubits.

    Args:
        num_reads (int): Number of reads per chain strength.
        seed (int): Seed of the biases, of the embedding and of the stand-in.
        outdir (str, optional): Directory for the figure, or ``None`` to print only.

    Returns:
        dict: The exact mean energy of the model; per chain strength the number and the share
        of reads with a broken chain of qubits, the mean energy of all reads and of the reads
        with intact ones, and the fitted inverse temperature; the mean energy without chains of
        qubits; and the mean energies at the two strongest chains after 100 times as many
        sweeps of the stand-in.
    """
    hardware = zephyr_graph(2)  # 160 qubits of the Zephyr family, the graphs of Advantage2 QPUs
    # The stand-in: a problem with a variable or an interaction outside the hardware graph is
    # refused, as a QPU refuses it. With a QPU, `target` is the DWaveSampler
    target = dimod.StructureComposite(SimulatedAnnealingSampler(), hardware.nodes, hardware.edges)

    graph = nx.complete_graph(6)  # every pair of nodes is an edge: no part of a Zephyr graph
    generator = torch.Generator().manual_seed(seed)
    model = GraphRestrictedBoltzmannMachine(
        graph.nodes, graph.edges,
        linear=0.3 * torch.randn(6, generator=generator),
        quadratic=0.5 * torch.randn(15, generator=generator),
    )
    # Every configuration of the 6 spins, one per row: (64, 6)
    configurations = torch.cartesian_prod(*[torch.tensor([-1.0, 1.0])] * model.n_nodes)
    with torch.no_grad():
        all_energies = model.energy(configurations).double()
    exact = float(torch.softmax(-all_energies, 0) @ all_energies)

    # One embedding for every submission: each node of the model becomes a chain of qubits
    embedding = minorminer.find_embedding(graph.edges, hardware.edges, random_seed=seed)
    lengths = sorted(len(chain) for chain in embedding.values())
    print(f"A model on the complete graph of {model.n_nodes} nodes, embedded in a Zephyr graph "
          f"of {hardware.number_of_nodes()} qubits: chains of {lengths} qubits")
    # The spin-reversal composite flips the signs of random spins before a submission and flips
    # the reads back; the embedding composite maps the model onto the chains and resolves the
    # reads to one spin per node, by a majority vote where the qubits of a chain disagree
    composed = FixedEmbeddingComposite(SpinReversalTransformComposite(target, seed=seed), embedding)
    sampler = DimodSampler(
        model, composed,
        sample_kwargs=dict(num_reads=num_reads, beta_range=[1, 1], num_sweeps=100, seed=seed),
    )

    print(f"{num_reads} reads per chain strength from a stand-in at inverse temperature 1; the "
          f"exact mean energy of the model is {exact:.2f}, and a mean of {num_reads} reads has a "
          f"standard error of {float(all_energies.std()) / math.sqrt(num_reads):.2f} or less")
    results = {}
    for chain_strength in CHAIN_STRENGTHS:
        reads = sampler.sample(chain_strength=chain_strength)  # a keyword for the composite
        # Per read, the share of chains whose qubits disagreed: the composite reports it
        broken = torch.from_numpy(sampler.sample_set.record.chain_break_fraction > 0)
        with torch.no_grad():
            energy = model.energy(reads)
        intact = energy[~broken]
        results[chain_strength] = dict(
            num_broken=int(broken.sum()),
            broken=float(broken.float().mean()),
            energy=float(energy.mean()),
            intact=float(intact.mean()) if intact.numel() >= 100 else math.nan,
            beta=float(fit_inverse_temperature(model, reads).beta),
        )
        row = results[chain_strength]
        print(f"  chain strength {chain_strength:4.2f}: {row['num_broken']} reads, a share of "
              f"{row['broken']:.2f}, have a broken qubit chain; mean energy {row['energy']:.2f}, "
              f"of the reads with intact ones {row['intact']:.2f}; fitted inverse temperature "
              f"{row['beta']:.2f}")

    # The same stand-in on the model's own graph, without chains, for comparison
    plain = DimodSampler(
        model, SimulatedAnnealingSampler(),
        sample_kwargs=dict(num_reads=num_reads, beta_range=[1, 1], num_sweeps=100, seed=seed),
    )
    reads = plain.sample()
    with torch.no_grad():
        unchained = float(model.energy(reads).mean())
    print(f"  without qubit chains, on the model's own graph: mean energy {unchained:.2f}; "
          f"fitted inverse temperature {float(fit_inverse_temperature(model, reads).beta):.2f}")

    # Why the reads at the two strongest chains are far from the model although hardly a chain
    # of qubits breaks: the stand-in flips one qubit at a time, and turning a chain of two
    # around takes a step through a broken one, which a strong chain makes rare. Given 100 times
    # as many sweeps, the stand-in gets there at strength 4 and not at 8
    patient, patient_error = {}, 0.0
    for chain_strength in CHAIN_STRENGTHS[-2:]:
        reads = sampler.sample(chain_strength=chain_strength, num_sweeps=10000, num_reads=2000)
        with torch.no_grad():
            energy = model.energy(reads)
        patient[chain_strength] = float(energy.mean())
        patient_error = max(patient_error, float(energy.std()) / math.sqrt(len(energy)))
    print("  with 10000 sweeps of the stand-in in place of 100, from 2000 reads: mean energy "
          + " and ".join(f"{energy:.2f} at chain strength {strength:g}"
                         for strength, energy in patient.items())
          + f", each with a standard error of {patient_error:.2f}")

    # The same embedding serves the other calls, whose submissions are parts of the graph
    partial = torch.full((2, model.n_nodes), torch.nan)
    partial[0, 0], partial[1, :3] = 1.0, -1.0  # two rows with different unknown spins
    conditional = sampler.sample(partial, num_reads=5, chain_strength=2.0)
    print(f"sample(spins) through the same embedding, for two rows with different unknown "
          f"spins: {tuple(conditional.shape)}")

    if outdir is not None:
        render_chains(results, exact, num_reads, outdir)
    return dict(exact=exact, results=results, unchained=unchained, patient=patient)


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
    fs.title(ax, f"Reads of a classical annealer at inverse temperature {device_beta:g}")
    fs.legend(ax, loc="lower right")
    fs.save(fig, outdir, "samplers_device_temperature.png")


def render_chains(results: dict, exact: float, num_reads: int, outdir: str) -> None:
    """Draw ``samplers_chains.png``: per chain strength, the share of reads with a broken chain,
    and the mean energy of all reads and of the reads with intact chains against the exact one.

    Args:
        results (dict): Per chain strength, the entries ``broken``, ``energy`` and ``intact`` of
            :func:`run_chains`.
        exact (float): The exact mean energy of the model.
        num_reads (int): Number of reads per chain strength.
        outdir (str): Directory to write the figure into.
    """
    import figure_style as fs

    strengths = list(results)
    fig, (left, right) = fs.new_figure(ncols=2)
    line = dict(linewidth=2, marker="o", markersize=6.5, markeredgecolor="white",
                markeredgewidth=0.9)

    # Left: how often a chain breaks
    left.plot(strengths, [results[s]["broken"] for s in strengths], color=fs.BLUE, **line)
    left.set_ylim(-0.03, 1.0)
    left.set_ylabel(f"share of {num_reads} reads with a broken qubit chain")
    fs.title(left, "Weak qubit chains break (classical stand-in)")

    # Right: the mean energy of the reads, all of them and those with intact chains
    right.plot(strengths, [results[s]["energy"] for s in strengths], color=fs.VERMILLION,
               label="all reads", **line)
    kept = [s for s in strengths if not math.isnan(results[s]["intact"])]
    right.plot(kept, [results[s]["intact"] for s in kept], color=fs.GREEN,
               label="reads with intact qubit chains", **{**line, "linestyle": (0, (1, 1.5))})
    right.set_ylabel("mean energy of the reads")
    right.set_ylim(bottom=exact - 0.14)  # room for the name of the exact line
    fs.title(right, "Mean energy of all reads and of the intact ones")
    for ax in (left, right):
        fs.style(ax)
        ax.set_xscale("log")
        ax.set_xticks(strengths, labels=[f"{s:g}" for s in strengths])
        ax.minorticks_off()
        ax.set_xlabel("chain strength")
    fs.reference_line(right, exact, f"exact {exact:.2f}".replace("-", "\u2212"), before=True)
    fs.legend(right, loc="upper center")
    fs.save(fig, outdir, "samplers_chains.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", default=None,
                        help="directory for the figures samplers_device_temperature.png and "
                             "samplers_chains.png (default: none)")
    args = parser.parse_args()
    run(outdir=args.outdir)
    run_chains(outdir=args.outdir)
