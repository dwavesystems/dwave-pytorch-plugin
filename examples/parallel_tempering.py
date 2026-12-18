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
"""Parallel tempering and annealed importance sampling: the samples and the likelihood of a
Boltzmann machine with two modes.

The script plants a restricted Boltzmann machine of 12 visible and 4 hidden units whose spins
all prefer to agree, under a small field on the visible units. Its distribution has two modes,
all spins up and all spins down, of unequal probabilities, and no cheap path between them. Chains
that start in the lighter, less probable mode stay there under block-Gibbs sampling, so their
samples say that the lighter mode is the whole distribution. A ``ParallelTemperingSampler``
started from the same spins finds the probabilities of the two modes, and
``annealed_importance_sampling`` estimates the partition function, with which ``free_energy``
gives the log likelihood of observations. The model is small enough to check both against the
enumeration of the 4096 configurations of its visible units, which ``free_energy`` makes
possible by summing out the hidden units.

The script then checks its own runs, with the recipes of the guide. Two groups of chains that
start far apart must agree on a statistic. The error of an average comes from the spread over
the chains. And a base model at the means of data that lack a mode misleads both methods.
Parallel tempering then reports the mode of the data, with swap rates and round trips that look
better than under the uniform default. The estimate of the partition function either reads that
mode alone, with a smaller standard error, or rests on the few chains that reached the other.

The script is the long form of three sections of the samplers guide,
``dwave/plugins/torch/samplers/README.md``: "Several modes: parallel tempering", "Check a run:
two starts, and standard errors over chains" and "The partition function and the log
likelihood". With ``--outdir`` it draws their figures, ``samplers_parallel_tempering.png`` and
``samplers_partition_function.png``, which needs ``matplotlib``. Offline, about 20 seconds on a
CPU::

    python examples/parallel_tempering.py [--outdir docs/media]
"""
import argparse
import itertools
import math

import torch

from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import (
    BlockSampler,
    ParallelTemperingSampler,
    annealed_importance_sampling,
    tempering_ladder,
)

# Numbers of inverse temperatures at which the estimate of the partition function is repeated
LADDER_SIZES = (5, 10, 20, 50, 100, 200, 500, 1000)
REPEATS = 10  # seeds per number of inverse temperatures
BASE_REPEATS = 12  # seeds of the estimate from a base model at the means of data


def run(num_chains: int = 1000, sweeps: int = 300, seed: int = 0,
        outdir: str | None = None) -> dict:
    """Sample a two-mode restricted Boltzmann machine and estimate its partition function.

    Args:
        num_chains (int): Number of chains of each sampler.
        sweeps (int): Number of sweeps of each sampler.
        seed (int): Seed of the samplers.
        outdir (str, optional): Directory for the two figures, or ``None`` to print only.

    Returns:
        dict: The exact probability of the lighter mode and the shares of the chains of each
        sampler that end in it; the exact and the estimated logarithm of the partition function
        with its standard error and effective sample size; the shares of the two start groups
        under the uniform base and under the base at the means of the data; and the errors and
        effective sample sizes of the estimates from that base.
    """
    visible = [f"v{i}" for i in range(12)]
    hidden = [f"h{j}" for j in range(4)]
    edges = [(v, h) for v in visible for h in hidden]
    # A negative quadratic bias rewards agreement; the positive linear biases of the visible
    # units favour spins down. A mapping names every node, so the hidden units get their zeros
    model = GraphRestrictedBoltzmannMachine(
        visible + hidden, edges, hidden_nodes=hidden,
        linear={**{v: 0.03 for v in visible}, **{h: 0.0 for h in hidden}},
        quadratic={edge: -0.4 for edge in edges},
    )

    # The exact distribution of the visible units: the hidden units are summed out in closed
    # form, so the free energies of the 2^12 observations are all that is needed
    observations = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=len(visible))))
    with torch.no_grad():
        free_energies = model.free_energy(observations).double()
    log_partition = float(torch.logsumexp(-free_energies, 0))
    probabilities = torch.exp(-free_energies - log_partition)
    lighter = float(probabilities[observations.mean(1) > 0].sum())
    print(f"The lighter mode (most visible spins up) has probability {lighter:.3f}")

    def share_up(samples: torch.Tensor) -> float:
        """The share of chains whose visible spins are mostly up."""
        return float((samples[:, model.visible_idx].mean(1) > 0).float().mean())

    def spins_up(samples: torch.Tensor) -> torch.Tensor:
        """The number of visible spins that are up, per chain."""
        return (samples[:, model.visible_idx] > 0).sum(1)

    # Every chain starts with all spins up, i.e. in the lighter mode. Each call below advances
    # the chains by one sweep, so that the share is recorded after every sweep.
    # `gibbs.sample(sweeps=sweeps)` gives the same final chains in one call
    start = torch.ones(num_chains, model.n_nodes)
    gibbs = BlockSampler(model, num_chains=num_chains, initial_states=start, seed=seed)
    trace_gibbs = [share_up(start)]
    for _ in range(sweeps):
        gibbs_samples = gibbs.sample()
        trace_gibbs.append(share_up(gibbs_samples))
    share_gibbs = trace_gibbs[-1]
    print(f"Block-Gibbs sampling, {sweeps} sweeps: {share_gibbs:.3f} of the chains are still there")

    # One replica of the chains at every inverse temperature between 0 (independent spins) and
    # 1 (the model); neighbouring replicas exchange states. The ladder has 12 evenly spaced
    # inverse temperatures and 2 more just above 0: the step away from 0 is the first to stop
    # exchanging states when a model's biases are large. Again one sweep per call, where
    # `tempered.sample(sweeps=sweeps)` gives the same final chains in one call
    tempered = ParallelTemperingSampler(model, betas=tempering_ladder(12, 2),
                                        num_chains=num_chains, initial_states=start, seed=seed)
    trace_tempered = [share_up(start)]
    for _ in range(sweeps):
        samples = tempered.sample()
        trace_tempered.append(share_up(samples))
    share_tempered = trace_tempered[-1]
    rates = tempered.swap_rates
    trips = tempered.round_trips_per_chain  # (num_chains,): the round trips of every chain
    print(f"Parallel tempering, {sweeps} sweeps: {share_tempered:.3f} of the chains are there "
          f"(standard error {math.sqrt(lighter * (1 - lighter) / num_chains):.3f}); "
          f"exchanges accepted at rates {float(rates.min()):.2f} to {float(rates.max()):.2f}, "
          f"{tempered.round_trips / len(tempered.betas):.1f} round trips of the ladder per state")
    print(f"Round trips per chain, summed over its {len(tempered.betas)} states: "
          f"{int(trips.min())} to {int(trips.max())}, mean {tempered.round_trips:.1f}")
    shown = [k for k in (0, 25, 50, 100, 200, 300) if k <= sweeps]
    print("Share of the chains in the lighter mode after " + ", ".join(str(k) for k in shown)
          + " sweeps: block Gibbs " + ", ".join(f"{trace_gibbs[k]:.2f}" for k in shown)
          + "; parallel tempering " + ", ".join(f"{trace_tempered[k]:.2f}" for k in shown))

    # Where the chains are in the end: the distribution of the number of visible spins up
    counts = range(len(visible) + 1)
    exact_counts = torch.zeros(len(counts), dtype=torch.float64).index_add_(
        0, (observations > 0).sum(1), probabilities
    )
    count_shares = {
        name: torch.bincount(spins_up(rows), minlength=len(counts)).double() / num_chains
        for name, rows in (("block Gibbs", gibbs_samples), ("parallel tempering", samples))
    }

    # Check 1, two starts. Two groups of chains start far apart, from spins that use no data:
    # all spins up, and all spins down. Chains that have forgotten their start agree on any
    # statistic, here the share of the lighter mode. Agreement is evidence and no proof;
    # disagreement shows that the chains ran too short
    group = num_chains // 4  # chains per start
    starts = torch.cat([torch.ones(group, model.n_nodes), -torch.ones(group, model.n_nodes)])
    ladder = tempering_ladder(12, 2)

    def by_start(samples: torch.Tensor) -> tuple[float, float]:
        """The share of the lighter mode among the chains of each start."""
        return share_up(samples[:group]), share_up(samples[group:])

    check = ParallelTemperingSampler(model, betas=ladder, num_chains=2 * group,
                                     initial_states=starts, seed=seed)
    two_starts = by_start(check.sample(sweeps=sweeps))
    gibbs_check = BlockSampler(model, num_chains=2 * group, initial_states=starts, seed=seed)
    two_starts_gibbs = by_start(gibbs_check.sample(sweeps=sweeps))
    group_error = math.sqrt(lighter * (1 - lighter) / group)
    print(f"Two starts, {group} chains from all spins up and {group} from all spins down, "
          f"{sweeps} sweeps: parallel tempering {two_starts[0]:.2f} and {two_starts[1]:.2f} "
          f"(standard error {group_error:.2f} each), block Gibbs {two_starts_gibbs[0]:.2f} and "
          f"{two_starts_gibbs[1]:.2f}")

    # Check 2, standard errors over chains. The chains are independent of each other; the
    # successive samples of one chain are not. `torch.stack` keeps the chain dimension, and the
    # standard error of an average is the spread of the chains' own averages. The statistics of
    # the ladder accumulate, so they are reset before the sweeps that they are to describe
    round_trips_before = tempered.round_trips
    tempered.reset_statistics()
    series = torch.stack([tempered.sample(sweeps=5) for _ in range(20)])  # (20, chains, 16)
    up = (series[..., model.visible_idx].mean(-1) > 0).float()  # (20, chains)
    per_chain = up.mean(0)
    over_chains = float(per_chain.std()) / math.sqrt(num_chains)
    pooled = math.sqrt(float(up.mean()) * (1 - float(up.mean())) / up.numel())
    print(f"Share of the lighter mode over 20 samples of {num_chains} chains, 5 sweeps apart: "
          f"{float(per_chain.mean()):.3f}, standard error {over_chains:.3f} from the spread "
          f"over the chains; the {up.numel()} rows pooled as if independent would claim "
          f"{pooled:.3f}")
    # A short window completes fewer round trips per sweep: compare windows of equal length
    states = len(tempered.betas)  # the states that the replicas of one chain pass among themselves
    print(f"In these 100 sweeps alone: lowest swap rate {float(tempered.swap_rates.min()):.2f}, "
          f"{tempered.round_trips / states:.2f} round trips per state; the {sweeps} sweeps before "
          f"made {round_trips_before / states * 100 / sweeps:.2f} per 100 sweeps")

    # The left panel of the figure, one bar against its exact dot. After the first sweeps the
    # bar at 11 visible spins up is the furthest from its dot; the 20 later samples of the same
    # chains show whether that was a draw
    eleven = (spins_up(series.flatten(0, 1)).view(20, num_chains) == 11).float().mean(0)
    exact_eleven = float(exact_counts[11])
    print(f"Share of the chains with 11 visible spins up: "
          f"{float(count_shares['parallel tempering'][11]):.3f} after {sweeps} sweeps, exact "
          f"{exact_eleven:.4f} with a standard error of "
          f"{math.sqrt(exact_eleven * (1 - exact_eleven) / num_chains):.4f} for {num_chains} "
          f"chains; over the 20 later samples {float(eleven.mean()):.4f}, standard error "
          f"{float(eleven.std()) / math.sqrt(num_chains):.4f}")

    # The partition function, and with it the log likelihood of observations. The estimate
    # carries its own error: the standard error from the spread of the weights, and the
    # effective number of chains that the estimate rests on
    estimate = annealed_importance_sampling(
        model, betas=torch.linspace(0, 1, 500), num_chains=500, seed=seed
    )
    print(f"Logarithm of the partition function: {float(estimate.log_partition):.3f} by annealed "
          f"importance sampling, {log_partition:.3f} by enumeration")
    print(f"Its standard error is {float(estimate.standard_error):.3f}, and its "
          f"{estimate.log_weights.numel()} importance weights have an effective sample size of "
          f"{float(estimate.effective_sample_size):.0f}")
    # What every step between two inverse temperatures added to the logarithms of the weights:
    # the spread of a row over the chains shows where along the path the weights come apart
    step_spread = estimate.log_weight_increments.std(1)  # (499,)
    widest = int(step_spread.argmax())
    print(f"The step that spreads the weights most is the one to inverse temperature "
          f"{float(estimate.betas[widest + 1]):.2f}, where the two modes separate")
    with torch.no_grad():
        log_likelihood = -model.free_energy(samples[:, model.visible_idx]) - estimate.log_partition
    # Samples of the model have, on average, a log likelihood of minus the model's entropy
    entropy = -float((probabilities * probabilities.log()).sum())
    standard_error = float(log_likelihood.std()) / math.sqrt(num_chains)
    print(f"Mean log likelihood of the tempered samples: {float(log_likelihood.mean()):.3f} "
          f"(standard error {standard_error:.3f}); minus the entropy of the model: "
          f"{-entropy:.3f}")

    # The estimate against the number of inverse temperatures, repeated with several seeds: with
    # few of them the estimates scatter and tend to fall below the exact value
    estimates = {}
    print(f"Estimates of the logarithm of the partition function from {REPEATS} seeds, lowest to "
          f"highest, and their mean minus the exact {log_partition:.2f} with its standard error, "
          "by number of inverse temperatures:")
    for size in LADDER_SIZES:
        estimates[size] = [
            float(annealed_importance_sampling(
                model, betas=torch.linspace(0, 1, size), num_chains=500, seed=repeat
            ).log_partition)
            for repeat in range(seed, seed + REPEATS)
        ]
        shortfall = sum(estimates[size]) / REPEATS - log_partition
        spread = float(torch.tensor(estimates[size]).std()) / math.sqrt(REPEATS)
        print(f"  {size:5d}: {min(estimates[size]):.2f} to {max(estimates[size]):.2f}, "
              f"{shortfall:+.3f} ({spread:.3f})")

    # A base model at the means of data. The block-Gibbs samples hold the lighter mode alone:
    # they stand in for data that lack a mode of the model. The replica at inverse temperature 0
    # then draws spins of the data's mode, hardly ever of the other, and so does the start
    # of every chain of annealed importance sampling
    means = gibbs_samples[:, model.visible_idx].mean(0)
    base = -torch.atanh(means.clamp(-0.98, 0.98))  # independent spins with these means
    based = ParallelTemperingSampler(model, betas=ladder, base=base, num_chains=2 * group,
                                     seed=seed)
    share_based = share_up(based.sample(sweeps=sweeps))
    print(f"Base model at the means of data that lack the heavier mode (means "
          f"{float(means.min()):.2f} to {float(means.max()):.2f}), {sweeps} sweeps: "
          f"{share_based:.2f} of the chains are in the lighter mode, exact {lighter:.2f}; lowest "
          f"swap rate {float(based.swap_rates.min()):.2f}, {based.round_trips:.0f} round trips "
          f"per chain, both better than under the uniform base")
    based = ParallelTemperingSampler(model, betas=ladder, base=base, num_chains=2 * group,
                                     initial_states=starts, seed=seed)
    two_starts_based = by_start(based.sample(sweeps=sweeps))
    print(f"The two starts expose it: {two_starts_based[0]:.2f} and {two_starts_based[1]:.2f}")

    # The estimate of the partition function from that base. If no chain reaches the mode that
    # the data lack, the estimate is the logarithm of the other mode's share of the partition
    # function, with weights that agree: a smaller standard error than under the uniform base,
    # and a wrong value. If a few chains reach it, their weights dominate
    print(f"Logarithm of the partition function from that base, {BASE_REPEATS} seeds (error, "
          f"standard error, effective sample size of 500 chains); the lighter mode alone would "
          f"give an error of {math.log(lighter):.2f}:")
    based_estimates = []
    for repeat in range(seed, seed + BASE_REPEATS):
        result = annealed_importance_sampling(
            model, betas=torch.linspace(0, 1, 500), base=base, num_chains=500, seed=repeat
        )
        based_estimates.append((float(result.log_partition) - log_partition,
                                float(result.standard_error),
                                float(result.effective_sample_size)))
        print(f"  seed {repeat:2d}: {based_estimates[-1][0]:+.2f}, {based_estimates[-1][1]:.3f}, "
              f"{based_estimates[-1][2]:.0f}")
    quiet = [row for row in based_estimates if row[2] > 250]
    loud = [row for row in based_estimates if row[2] <= 250]
    print(f"In {len(quiet)} of the {BASE_REPEATS} runs most chains carry the estimate, which "
          f"then reads the lighter mode alone" + (
              f"; in the other {len(loud)} a few weights dominate, with effective sample sizes "
              f"of {min(row[2] for row in loud):.0f} to {max(row[2] for row in loud):.0f} and "
              f"errors of {min(row[0] for row in loud):+.2f} to {max(row[0] for row in loud):+.2f}"
              if loud else ""))

    if outdir is not None:
        render_tempering(trace_gibbs, trace_tempered, lighter, exact_counts, count_shares, outdir)
        render_partition(estimates, log_partition, outdir)
    return dict(lighter=lighter, gibbs=share_gibbs, tempered=share_tempered,
                log_partition=log_partition, estimate=float(estimate.log_partition),
                standard_error=float(estimate.standard_error),
                effective_sample_size=float(estimate.effective_sample_size),
                two_starts=two_starts, two_starts_gibbs=two_starts_gibbs,
                two_starts_based=two_starts_based, based_estimates=based_estimates)


def render_tempering(trace_gibbs: list, trace_tempered: list, lighter: float,
                     exact_counts: torch.Tensor, count_shares: dict, outdir: str) -> None:
    """Draw ``samplers_parallel_tempering.png``: where the chains of each sampler are in the
    end, and the share of the chains in the lighter mode after each sweep.

    Args:
        trace_gibbs (list): The share of the block-Gibbs chains in the lighter mode, before the
            first sweep and after each sweep.
        trace_tempered (list): The same for the chains of the parallel-tempering sampler.
        lighter (float): The exact probability of the lighter mode.
        exact_counts (torch.Tensor): The exact distribution of the number of visible spins up.
        count_shares (dict): Per sampler, the share of its chains at each number of visible
            spins up.
        outdir (str): Directory to write the figure into.
    """
    import figure_style as fs

    sweeps = len(trace_gibbs) - 1
    fig, (left, right) = fs.new_figure(ncols=2)
    counts = range(len(exact_counts))

    # Left: the final samples by their number of visible spins up, against the exact distribution
    for (name, shares), color, offset in zip(count_shares.items(), fs.SERIES, (-0.2, 0.2)):
        left.bar([count + offset for count in counts], shares.tolist(), width=0.36, color=color,
                 label=name, zorder=2)
    left.plot(counts, exact_counts.tolist(), color=fs.CONTEXT, label="exact", zorder=3,
              **fs.POINTS)
    fs.style(left)
    left.grid(False, axis="x")
    left.set_xticks(list(counts))
    left.set_xlabel(f"number of visible spins at +1, of {len(counts) - 1}")
    left.set_ylabel("share of the chains")
    fs.title(left, f"Where the chains are after {sweeps} sweeps")
    handles, labels = left.get_legend_handles_labels()
    fs.legend(left, handles=handles[1:] + handles[:1], labels=labels[1:] + labels[:1],
              loc="upper center")

    # Right: the share of the chains in the lighter mode after each sweep
    for trace, color, name, offset in ((trace_gibbs, fs.BLUE, "block Gibbs", -12),
                                       (trace_tempered, fs.VERMILLION, "parallel tempering", 14)):
        right.plot(range(sweeps + 1), trace, color=color, linewidth=2)
        right.annotate(f"{name}: {trace[-1]:.2f}", xy=(sweeps, trace[-1]), xytext=(0, offset),
                       textcoords="offset points", ha="right", va="center", fontsize=9,
                       color=fs.INK)
    fs.style(right)
    fs.reference_line(right, lighter, f"exact {lighter:.2f}", at=0.0, before=True)
    right.set_ylim(0.0, 1.06)
    right.set_xlabel("sweeps")
    right.set_ylabel("share of the chains with most visible spins at +1")
    fs.title(right, "Share of chains in the lighter mode after each sweep")
    fs.save(fig, outdir, "samplers_parallel_tempering.png")


def render_partition(estimates: dict, log_partition: float, outdir: str) -> None:
    """Draw ``samplers_partition_function.png``: the estimates of the logarithm of the partition
    function against the number of inverse temperatures, with the exact value.

    Args:
        estimates (dict): Per number of inverse temperatures, the estimates of the seeds.
        log_partition (float): The exact logarithm of the partition function.
        outdir (str): Directory to write the figure into.
    """
    import figure_style as fs

    fig, ax = fs.new_figure()
    for size, values in estimates.items():
        ax.plot([size] * len(values), values, color=fs.BLUE, **fs.POINTS)
    fs.style(ax)
    ax.set_xscale("log")
    ax.set_xlim(min(estimates) / 1.5, max(estimates) * 3.0)  # room for the name of the line
    ax.set_xticks(list(estimates), labels=[str(size) for size in estimates])
    ax.minorticks_off()
    fs.reference_line(ax, log_partition, f"exact {log_partition:.2f}")
    ax.set_xlabel("number of inverse temperatures from 0 to 1")
    ax.set_ylabel("estimate of the log partition function")
    repeats = len(next(iter(estimates.values())))
    fs.title(ax, f"Estimates of the log partition function, {repeats} seeds per setting")
    fs.save(fig, outdir, "samplers_partition_function.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--outdir", default=None,
                        help="directory for the two figures of the samplers guide (default: none)")
    args = parser.parse_args()
    run(outdir=args.outdir)
