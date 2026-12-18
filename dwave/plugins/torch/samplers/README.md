# Samplers: block Gibbs, parallel tempering and dimod samplers

A sampler draws *spins*, values `-1` and `+1`, one per node of a Boltzmann machine, the package's
model of binary data on a graph. You need one to train a model by maximum likelihood and to
generate new data. Start with `BlockSampler`, which runs Markov chains on a CPU or GPU.
`ParallelTemperingSampler` is for distributions with several *modes*, separate regions of high
probability. `DimodSampler` wraps a sampler with the interface of `dimod`, D-Wave's library of
sampler interfaces, such as the sampler of a quantum processing unit (QPU). A QPU is no drop-in
replacement: its model lives on the QPU's graph, and correcting its samples matches their
[inverse temperature](../models/README.md#conventions) to the model's, not their distribution.
No number on this page comes from a QPU.
The comment beside an expression states its value in one seeded run on a CPU: print the
expression to see yours.

[Block-Gibbs sampling](#block-gibbs-sampling) ·
[Hold observed spins fixed](#hold-observed-spins-fixed) ·
[Several modes](#several-modes-parallel-tempering) ·
[Check a run](#check-a-run-two-starts-and-standard-errors-over-chains) ·
[The partition function](#the-partition-function-and-the-log-likelihood) ·
[A dimod sampler](#a-qpu-or-any-dimod-sampler) ·
[Qubit chains](#a-graph-that-the-qpu-lacks-qubit-chains) ·
[Reference](#reference)

## Block-Gibbs sampling

Bind a `BlockSampler` to a model and call `sample()`. By default, every call advances
`num_chains` Markov chains by one *sweep*, an update of every spin, and returns one row per
chain. A sweep redraws the spins one *block* at a time, each spin from its distribution given
the rest (Gibbs sampling). A block is a set of nodes no two of which share an edge, so its spins
are drawn at once.

```python
import networkx as nx
import torch
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import BlockSampler

generator = torch.Generator().manual_seed(0)
graph = nx.grid_2d_graph(4, 4)  # 16 nodes with labels (i, j), and 24 edges
# "Graph-restricted": the interactions are the edges of a graph that you choose. For a linear
# bias h per node and a quadratic bias J per edge, the energy of spins s adds h_i s_i over nodes
# and J_ij s_i s_j over edges, and P(s) is proportional to exp(-energy)
model = GraphRestrictedBoltzmannMachine(
    graph.nodes, graph.edges, linear=0.3 * torch.randn(16, generator=generator),
    quadratic=0.5 * torch.randn(24, generator=generator),
)

sampler = BlockSampler(model, num_chains=2000, seed=0)  # 2000 chains, started from random spins
# sampler.to("cuda") would move the model and its chains to a GPU together
# `partition` holds the blocks, a split of the nodes, not the partition function of a later section
[block.tolist() for block in sampler.partition]  # two sets of 8 node indices

energies = [model.energy(sampler.state).mean().item()]  # the random start: -0.14
for sweep in range(30):
    samples = sampler.sample()  # (2000, 16): a row per chain, a column per node of model.nodes
    energies.append(model.energy(samples).mean().item())
energies[1], energies[10], energies[30]  # -5.35, -6.47, -6.59, each with standard error 0.05

configurations = torch.cartesian_prod(*[torch.tensor([-1.0, 1.0])] * 16)  # all 2 ** 16 of them
all_energies = model.energy(configurations).detach()
(torch.softmax(-all_energies, 0) * all_energies).sum()  # -6.52: the exact mean energy
```

![Left: a 4-by-4 grid whose nodes alternate between two colours like a checkerboard. Right: the mean energy of 2000 chains falls from about 0 to a dashed line at -6.52 within about ten sweeps and stays there.](../../../../docs/media/samplers_block_gibbs.png)

*Left: the sampler's two blocks on this grid. Right: on this model, chains that start from
random spins need about ten sweeps before their mean energy reaches the exact value, -6.52, up
to the noise of 2000 chains. Drawn by
[`examples/block_sampler.py`](../../../../examples/block_sampler.py).*

**Good to know**

- The chains are *persistent*: each call continues the last. Training this way is called
  persistent contrastive divergence, and the chains lag behind the changing model
  ([training](../models/README.md#train-a-model-on-data)).
- `sample(sweeps=100)` advances the chains by 100 sweeps. The sampler has one *inverse
  temperature*, set when it is built, as in `BlockSampler(model, beta=0.5)`, and 1 by default. A
  sweep at $\beta$ targets $e^{-\beta E}$, with $E$ the
  [energy](../models/README.md#conventions), so the sampler samples the model only at 1
  ([`BlockSampler`](block_spin_sampler.py)).
- How many sweeps chains need is not known in advance, and between well-separated modes
  hundreds do not suffice ([Several modes](#several-modes-parallel-tempering)).

## Hold observed spins fixed

Mark the spins you do not know with `nan`. `sample(spins, num_samples=..., sweeps=...)` draws
them given the others, and `complete(observations, sweeps=...)` does it for *hidden units*,
nodes that the data do not contain; the other nodes are *visible*. Both return a tensor of shape
`(rows, num_samples, nodes)`: `num_samples` draws for every row, one by default. `sweeps` is
always the number of sweeps of the call: `sample(sweeps=n)` advances the persistent chains, by
one sweep when left out, and these two calls, which start new chains from random spins, require
it. This code continues with `graph`, `model` and `samples`.

```python
partial = torch.full((1, 16), torch.nan)  # one row; nan marks a spin to draw
partial[0, :4] = 1.0  # observed: nodes (0, 0) to (0, 3), the top row of the grid
conditional = BlockSampler(model, seed=0)  # the next call does not use its persistent chain
filled = conditional.sample(partial, num_samples=2000, sweeps=30)  # (1, 2000, 16)
filled[0].mean(0)  # (16,): 1.0 for the four observed spins, then the means of the 12 others

torch.manual_seed(0)  # a new model starts with random quadratic biases
inner = [(1, 1), (1, 2), (2, 1), (2, 2)]  # the four inner nodes of the grid, which share edges
latent = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges, hidden_nodes=inner)
latent_sampler = BlockSampler(latent, num_chains=500, seed=0)
observations = samples[:500, latent.visible_idx]  # stand-in data, (500, 12): visible columns
completed = latent_sampler.complete(observations, sweeps=5)  # (500, 1, 16): hidden spins drawn
# The gradients of one training step. quasi_objective, the model's training objective, takes
# two tensors: the completed data, unchanged, and samples of the model, of shape (500, 16).
# The sampler is new, so its chains take 30 sweeps first; in a loop, each step continues them
fresh = latent_sampler.sample(sweeps=30)
latent.quasi_objective(data=completed, samples=fresh).backward()
```

A third call, `sample_biases(linear, quadratic, sweeps=30)`, draws spins from biases that you
pass in place of the model's own, as [the `Ising` layer](../nn/README.md#the-ising-layer) does.
It starts new chains from random spins too, and requires `sweeps`.

**Good to know**

- Give unknown spins on neighbouring nodes several sweeps. `examples/block_sampler.py` compares
  the 12 means above with their exact values: the largest error is 0.50 after one sweep and
  0.04 after 30, where one mean has a standard error of up to 0.022.
- Many more `sweeps` may still not show a mode that the chains missed. Every chain of these
  three calls starts from random spins, and you cannot pass a start: between well-separated
  modes, a statistic can stop changing at a wrong value
  ([`BlockSampler`](block_spin_sampler.py)).
- One sweep is exact when no two unknown spins of a row are neighbours. For
  [hidden units](../models/README.md#hidden-units) with no edge between them, you can skip
  `complete`: `quasi_objective` then sums them out ([`BlockSampler.sample`](block_spin_sampler.py)).

## Several modes: parallel tempering

When a distribution has well-separated modes, draw the model's samples with a
`ParallelTemperingSampler`. It runs one *replica* of the chains at each inverse temperature of a
*ladder* from 0 to 1. At 0 every sweep draws new, independent spins; at 1 the replica samples the
model. Neighbouring replicas exchange their spins chain by chain, which carries new spins up to
the model. The model below has two modes, all spins `+1` and all spins `-1`, and every chain
starts in the *lighter*, less probable one. This code reuses the imports above.

```python
from dwave.plugins.torch.samplers import ParallelTemperingSampler, tempering_ladder

# 12 visible and 4 hidden units. Negative quadratic biases make all spins prefer to agree, and
# small positive linear biases make -1 slightly likelier
visible_units = [f"v{i}" for i in range(12)]
hidden_units = [f"h{j}" for j in range(4)]
pairs = [(v, h) for v in visible_units for h in hidden_units]
two_mode = GraphRestrictedBoltzmannMachine(
    visible_units + hidden_units, pairs, hidden_nodes=hidden_units,
    linear={**{v: 0.03 for v in visible_units}, **{h: 0.0 for h in hidden_units}},
    quadratic={pair: -0.4 for pair in pairs},
)

def share_up(rows):
    """Share of the rows whose visible spins are mostly +1: the lighter mode."""
    return (rows[:, two_mode.visible_idx].mean(1) > 0).float().mean()

all_up = torch.ones(1000, two_mode.n_nodes)  # every chain starts with all spins +1
gibbs = BlockSampler(two_mode, num_chains=1000, initial_states=all_up, seed=0)
gibbs_samples = gibbs.sample(sweeps=300)
share_up(gibbs_samples)  # 0.991: after 300 sweeps almost every chain is still there

# `betas` is the ladder: one replica per entry, all of them swept at every sweep. Here 12
# evenly spaced inverse temperatures from 0 to 1 and 2 more just above 0
ladder = tempering_ladder(12, 2)
tempered = ParallelTemperingSampler(
    two_mode, betas=ladder, num_chains=1000, initial_states=all_up, seed=0
)
tempered_samples = tempered.sample(sweeps=300)  # (1000, 16): the chains of the replica at 1
share_up(tempered_samples)  # 0.356, standard error 0.015; exact 0.340, computed two sections on
tempered.swap_rates  # (13,): neighbouring replicas exchanged in 0.73 to 1.00 of their tries
# A round trip takes a set of spins from the replica at 0 or at 1 to the other and back. The
# exchanges are chain by chain, so 14 sets of spins, one per replica, trade places with one
# another. `round_trips`, a float, counts their round trips and averages over the 1000 chains
tempered.round_trips / len(ladder)  # 38.5 / 14 = 2.75 round trips per set of spins
```

![Left: bars of the share of chains by number of visible spins at +1. Block Gibbs has almost all its chains at 9 to 12, and parallel tempering is close to the exact dots at both ends. Right: the share of chains in the lighter mode stays near 1 under block Gibbs; under parallel tempering it falls to the exact 0.34 and then fluctuates around it.](../../../../docs/media/samplers_parallel_tempering.png)

*Left: after 300 sweeps the block-Gibbs chains still hold the mode they started in, while the
chains of parallel tempering spread over both modes like the exact dots. Their bar at 11 spins
is the furthest off: 0.132 against the exact 0.106, where 1000 chains have a standard error of
0.010. Over the 20 later samples of the next section it averages 0.1025, with standard error
0.0024. Right: under block Gibbs the share of chains in the lighter mode falls from 1.00 to
0.99. Under parallel tempering, whose sweep updates all 14 replicas, it reaches the exact 0.34
within about 100 sweeps and ends at 0.36, one standard error (0.015) above. Drawn by
[`examples/parallel_tempering.py`](../../../../examples/parallel_tempering.py).*

`sample(sweeps=n)` is the same call for both samplers: in a training loop,
`tempered.sample(sweeps=5)` takes the place of the block sampler's `sample(sweeps=5)`. Every
call reads the model's current biases, and `tempered.state` holds the chains of the model.
Tempering cannot hold spins fixed or take biases from a call: `sample(spins)`,
`complete` and `sample_biases` raise `NotImplementedError`, and `tempered.block_sampler`, a
block sampler on the same model, serves them.

**Good to know**

- A pair of neighbouring replicas with a swap rate near zero cuts the ladder in two: add
  inverse temperatures between the two. Round trips near zero mean that new spins rarely reach
  the model's replica ([`ParallelTemperingSampler`](tempering.py)).
- Swap rates and round trips count from the last `tempered.reset_statistics()`: call it just
  before the sweeps that you want them to describe. Compare round trips over windows of equal
  length, because a short one completes fewer per sweep. `examples/parallel_tempering.py` counts
  0.63 round trips per set of spins in the 100 sweeps after a reset, and 0.92 per 100 sweeps in
  the 300 before ([`reset_statistics`](tempering.py)).
- Good swap rates and round trips rule out a broken ladder, nothing more: no diagnostic proves
  that a run was long enough. The next section has the check that does not rest on the ladder.

## Check a run: two starts, and standard errors over chains

Start two groups of chains far apart, here all spins `+1` and all spins `-1`, and compare a
statistic between the groups: if they disagree, the chains still remember their start. Then
take a standard error from the spread over chains, not over all rows. This code continues with
`two_mode`, `share_up`, `ladder` and `tempered`.

```python
# Two groups of 250 chains: all spins +1, and all spins -1
two_starts = torch.cat([torch.ones(250, two_mode.n_nodes), -torch.ones(250, two_mode.n_nodes)])
check = ParallelTemperingSampler(
    two_mode, betas=ladder, num_chains=500, initial_states=two_starts, seed=0
)
checked = check.sample(sweeps=300)
share_up(checked[:250]), share_up(checked[250:])  # 0.32 and 0.35: the two groups agree
gibbs_check = BlockSampler(two_mode, num_chains=500, initial_states=two_starts, seed=0)
gibbs_checked = gibbs_check.sample(sweeps=300)
share_up(gibbs_checked[:250]), share_up(gibbs_checked[250:])  # 0.99 and 0.00: they do not

# A standard error: keep the chain dimension with torch.stack, and average each chain first
series = torch.stack([tempered.sample(sweeps=5) for _ in range(20)])  # (20, 1000, 16)
in_lighter = (series[..., two_mode.visible_idx].mean(-1) > 0).float()  # (20, 1000)
per_chain = in_lighter.mean(0)  # (1000,): the average of each chain over its 20 samples
per_chain.mean(), per_chain.std() / 1000 ** 0.5  # 0.336, with standard error 0.005
```

**Good to know**

- The tempered shares, 0.32 and 0.35, each have a standard error of 0.03. Agreement is
  evidence, not proof: both groups can miss a mode that neither start is near. Disagreement
  shows that the chains remember their start ([`ParallelTemperingSampler`](tempering.py)).
- Successive samples of one chain are correlated. Pooling the 20,000 rows as if they were
  independent would claim a standard error of 0.003 where the averages of the chains give 0.005
  ([`ParallelTemperingSampler.sample`](tempering.py)).
- `ParallelTemperingSampler` takes `base=`: independent spins with means of your choice at
  inverse temperature 0, in place of uniform ones. Keep the default until two starts have
  cleared the alternative. `examples/parallel_tempering.py` takes the means of the block-Gibbs
  samples above, as data that hold the lighter mode alone. Its share of that mode is then 0.94
  for the exact 0.34, with higher swap rates and more round trips. Two starts expose it: 0.94
  against 0.02 ([`base`](tempering.py)).

## The partition function and the log likelihood

Call `annealed_importance_sampling` for an estimate of $\log Z$ with its standard error. $Z$ is
the *partition function*, the constant that normalizes the model's probabilities. When no two
hidden units share an edge, `free_energy` sums the hidden units out of the energy, and
`-model.free_energy(data) - estimate.log_partition` is the log likelihood of data. This code
continues with `two_mode` and `tempered_samples`.

```python
from dwave.plugins.torch.samplers import annealed_importance_sampling

# Exact values, from all 2 ** 12 configurations of the visible units
visible_configurations = torch.cartesian_prod(*[torch.tensor([-1.0, 1.0])] * 12)
free_energies = two_mode.free_energy(visible_configurations).detach()
exact_log_z = torch.logsumexp(-free_energies, 0)  # 20.429
torch.exp(-free_energies - exact_log_z)[visible_configurations.mean(1) > 0].sum()  # 0.340

# `betas` is the path: every chain visits the 500 inverse temperatures once, from 0 to 1
estimate = annealed_importance_sampling(
    two_mode, betas=torch.linspace(0, 1, 500), num_chains=500, seed=0
)
estimate.log_partition          # 20.409: 0.020 below the exact value
estimate.standard_error         # 0.012: so 0.020 is 1.7 standard errors
estimate.effective_sample_size  # 466 of 500: the chains carry nearly equal weights
# The mean log likelihood of data: here of the tempered samples, as stand-in data
unnormalized = -two_mode.free_energy(tempered_samples[:, two_mode.visible_idx])
(unnormalized - estimate.log_partition).mean()  # -2.71: 0.020 too high, as log Z is too low
```

![Dots of ten estimates of the log partition function at each of eight numbers of inverse temperatures, from 5 to 1000. For 5 and 10 inverse temperatures the dots scatter widely and mostly below the dashed exact line at 20.43, and they close in on the line as the number grows.](../../../../docs/media/samplers_partition_function.png)

*Each dot is one estimate from 500 chains with its own seed. With 5 inverse temperatures the
ten estimates scatter from 20.18 to 20.60 and average 0.125 below the exact 20.43, with standard
error 0.04; with 500 they lie between 20.41 and 20.46. Drawn by
[`examples/parallel_tempering.py`](../../../../examples/parallel_tempering.py).*

**Good to know**

- Every chain carries a weight, and the estimate is the logarithm of their mean. With too few
  inverse temperatures it falls below $\log Z$ on average, as in the figure, and a log
  likelihood computed with it comes out too high. From 20 on, the mean of the ten estimates
  lies within its standard error of the exact value ([`PartitionEstimate`](tempering.py)).
- `effective_sample_size` is the number of chains that the estimate rests on. When it is small,
  a few weights dominate and the standard error cannot be trusted: use more inverse
  temperatures ([`PartitionEstimate`](tempering.py)).
- No standard error covers a mode that no chain reached. `annealed_importance_sampling` takes
  `base=` too. `examples/parallel_tempering.py` gives it the means of the block-Gibbs samples
  of the tempering section, data that hold the lighter mode alone. Then 3 of 12 seeded runs
  estimate only the mode that the data hold: 1.07 to 1.08 too low, with standard errors of
  0.002 to 0.007. The other 9 had effective sample sizes of 2 to 12. Keep the uniform default
  ([`annealed_importance_sampling`](tempering.py)).

## A QPU or any dimod sampler

Wrap a sampler of `dimod`, D-Wave's library of sampler interfaces, in a `DimodSampler`. Then
measure the inverse temperature of its *reads*, the samples it returns, and divide `prefactor`
by the estimate: the prefactor multiplies every bias before submission and is 1 by default. No
QPU ran for this section. The wrapped sampler is a classical simulated-annealing sampler that
runs at inverse temperature 3, so rescaling the biases is the right correction for it. This
code continues with `model` and `all_energies` of the first section.

```python
from dwave.samplers import SimulatedAnnealingSampler  # dwave-samplers: not required by this package
from dwave.plugins.torch.pseudolikelihood import fit_inverse_temperature
from dwave.plugins.torch.samplers import DimodSampler

annealer = SimulatedAnnealingSampler()  # with beta_range=[3, 3] it runs at inverse temperature 3
# `sample_kwargs` go to the wrapped sampler with every submission. seed=0 is for a repeatable
# example only: in a training loop it would replay the same draws
dimod_sampler = DimodSampler(
    model, annealer, sample_kwargs=dict(num_reads=1000, beta_range=[3, 3], seed=0)
)
reads = dimod_sampler.sample()               # (1000, 16): one row per read
fit = fit_inverse_temperature(model, reads)  # fit.beta is 2.94, fit.standard_error 0.06
if fit.beta == torch.inf:  # reads too cold, at too high an inverse temperature, to measure
    dimod_sampler.prefactor /= 2             # halve, then sample and fit anew
elif fit.beta > 0:
    dimod_sampler.prefactor /= float(fit.beta)  # now 0.34, so the reads will be at 3 * 0.34 = 1.02
else:
    raise ValueError("the reads contradict the model's biases")  # see the notes below
corrected = dimod_sampler.sample()           # (1000, 16), drawn at the new prefactor
fit_inverse_temperature(model, corrected).beta  # 1.03, standard error 0.02; the model is at 1
dimod_sampler.sample(num_reads=100).shape    # (100, 16): a keyword of a call takes precedence

# The model's own samples to compare with: 1000 block-Gibbs chains after 100 sweeps
own = BlockSampler(model, num_chains=1000, seed=0).sample(sweeps=100)
[model.energy(rows).mean().item() for rows in (own, reads, corrected)]  # -6.47, -9.91, -6.61
# Their standard errors are 0.07, 0.02 and 0.07. The exact mean energy is -6.52 at inverse
# temperature 1 and -6.61 at 1.02: the 2% that the first fit was off stay in the corrected reads
(torch.softmax(-1.02 * all_energies, 0) * all_energies).sum()  # -6.61
```

![Three cumulative curves of the energy of 1000 rows. The curve of the reads at prefactor 1 jumps to 0.41 at the lowest energy and reaches 0.99 near -8. The curve of the reads at the corrected prefactor follows the thick grey curve of the model's own samples, which rises gradually from -10.5 to 0, and lies slightly above it between about -7 and -3.5.](../../../../docs/media/samplers_device_temperature.png)

*Each curve gives the share of 1000 rows at or below an energy. The reads come from a classical
annealer set exactly to inverse temperature 3, not from a QPU. At prefactor 1 they are too
cold, that is, at a higher inverse temperature than the model: 0.41 of them sit at the lowest
energy, against 0.02 of the model's own samples. After the correction their curve follows the
model's and lies up to 0.05 above it between energies of about -7 and -3.5. Their mean energy is
0.14 lower: 0.09 from the remaining 2%, and 0.05 because the model's 1000 samples came out above
the exact -6.52, within their standard error of 0.07. Drawn by
[`examples/dimod_sampler.py`](../../../../examples/dimod_sampler.py).*

With a QPU, the wrapped sampler is a `DWaveSampler`. The model lives on the QPU's own graph,
because a `DimodSampler` submits the model as it is: its nodes are *qubits*, the QPU's physical
spins, and its edges are couplers, the links between them. `linear_range` and `quadratic_range`
clip the scaled biases to the ranges that the QPU accepts. `answer_mode="raw"` keeps the reads
in the order taken, and `auto_scale=False` stops the QPU from rescaling the biases, which would
undo the prefactor. This code needs a QPU: here it was checked for syntax, never run.

```python
from dwave.system import DWaveSampler  # from dwave-system, installed with this package

qpu = DWaveSampler()
qpu_graph = qpu.to_networkx_graph()  # the working qubits and couplers of this QPU
qpu_model = GraphRestrictedBoltzmannMachine(qpu_graph.nodes, qpu_graph.edges)
qpu_sampler = DimodSampler(
    qpu_model, qpu,
    linear_range=qpu.properties["h_range"], quadratic_range=qpu.properties["j_range"],
    sample_kwargs=dict(num_reads=1000, answer_mode="raw", auto_scale=False),
)
qpu_reads = qpu_sampler.sample()  # (1000, number of qubits)
qpu_sampler.num_clipped  # (linear, quadratic) counts of clipped biases, a warning when above 0:
# the reads then come from another model than yours
fit_inverse_temperature(qpu_model, qpu_reads).beta  # then correct the prefactor as above
```

**Good to know**

- A QPU's reads need not follow $e^{-\beta E}$ for any $\beta$, so the estimate is an *effective*
  inverse temperature. At 1 the reads have the model's inverse temperature, not its
  distribution, and a gradient from them is approximate beyond Monte Carlo noise
  ([`DimodSampler`](dimod_sampler.py)).
- Divide only by a finite, positive estimate, and fit at every training step: the fit uses the
  reads that you already have. An infinite estimate means reads too cold to measure. A
  negative one means reads that contradict the biases, usually a sign error upstream, which no
  prefactor repairs ([`fit_inverse_temperature`](../pseudolikelihood.py)).
- `sample(spins)` and `complete` work as for a block sampler, with the keywords of the wrapped
  sampler in place of `sweeps` and `num_samples`. They make one submission per row of data
  ([`DimodSampler`](dimod_sampler.py)).

## A graph that the QPU lacks: qubit chains

To sample a model whose graph the QPU's graph does not contain, *embed* it: every node becomes a
*chain of qubits*, held together by a negative coupling of size `chain_strength`. D-Wave's
*composites*, samplers that wrap another sampler, do this, and a `DimodSampler` wraps the
result. Nothing in this section ran on hardware: a classical sampler at inverse temperature 1
that accepts only problems on a hardware graph plays the QPU. This code reuses the imports of
the sections above.

```python
import dimod
import minorminer  # finds embeddings; installed with dwave-system
from dwave.graphs import zephyr_graph  # dwave-graphs: not required by this package either
from dwave.preprocessing import SpinReversalTransformComposite  # installed with dwave-system
from dwave.system import FixedEmbeddingComposite

hardware = zephyr_graph(2)  # 160 qubits of the Zephyr family, the graphs of Advantage2 QPUs
# The stand-in for the QPU, which refuses a problem that is not on the hardware graph. With a
# QPU, `target` is the DWaveSampler and `hardware` its graph
target = dimod.StructureComposite(SimulatedAnnealingSampler(), hardware.nodes, hardware.edges)

clique = nx.complete_graph(6)  # every pair of 6 nodes is an edge: not a part of `hardware`
seeded = torch.Generator().manual_seed(0)
dense = GraphRestrictedBoltzmannMachine(
    clique.nodes, clique.edges, linear=0.3 * torch.randn(6, generator=seeded),
    quadratic=0.5 * torch.randn(15, generator=seeded),
)
embedding = minorminer.find_embedding(clique.edges, hardware.edges, random_seed=0)
sorted(len(qubits) for qubits in embedding.values())  # [1, 1, 1, 2, 2, 2] qubits per node

# One embedding of the whole graph serves every submission, those of sample(spins) and complete
# too. The inner composite flips the signs of random spins and flips the reads back
composed = FixedEmbeddingComposite(SpinReversalTransformComposite(target, seed=0), embedding)
# beta_range, num_sweeps and seed are keywords of the stand-in: a QPU takes its own (see above)
embedded_sampler = DimodSampler(dense, composed, sample_kwargs=dict(
    num_reads=4000, chain_strength=2.0, beta_range=[1, 1], num_sweeps=100, seed=0,
))
embedded_reads = embedded_sampler.sample()  # (4000, 6): one column per node of the model
# Per read, the composite reports the share of chains of qubits whose qubits disagree
broken = torch.from_numpy(embedded_sampler.sample_set.record.chain_break_fraction > 0)
broken.float().mean()                         # 0.05 of the reads have a broken chain of qubits
dense.energy(embedded_reads[~broken]).mean()  # -2.71, standard error 0.02; the exact mean is -2.69
dense.energy(embedded_reads[broken]).mean()   # -2.02, standard error 0.09: far above it
```

![Left: the share of reads with a broken qubit chain falls from 0.74 at chain strength 0.25 to about 0 at 4 and 8. Right: the mean energy of all reads falls from -1.98 at chain strength 0.25 to -2.67 at 2, next to the dashed exact line at -2.69, and rises to -1.69 at 8. The mean energy of the reads with intact qubit chains lies on the exact line up to chain strength 2.](../../../../docs/media/samplers_chains.png)

*Each point is a separate run of 20,000 reads of the classical stand-in at one value of
`chain_strength`; no QPU ran. Left: weak chains of qubits break in most reads. Right: below 2,
the mean energy of all reads lies far above the exact -2.69, while that of the reads with
intact chains of qubits stays within 0.03 of it. So the reads with a broken one are too hot:
their energies lie above the model's. At 4 and 8 hardly any chain of qubits breaks, in 19 reads
and in none, and the reads are too hot all the same. The cause is the stand-in, which flips one
qubit at a time and seldom turns a strong chain of qubits around. Drawn by
[`examples/dimod_sampler.py`](../../../../examples/dimod_sampler.py).*

**Good to know**

- A read with a broken chain of qubits no longer follows the model. The composite settles the
  node by a majority vote in which a tie goes to `+1`, so a broken chain of two qubits always
  reads `+1` ([`DimodSampler`](dimod_sampler.py)).
- Intact chains of qubits are necessary, not sufficient. Given 100 times as many sweeps, 2000
  reads of the stand-in return to the model at chain strength 4 (-2.73) and not at 8 (-1.69),
  each with standard error 0.03. Reads with intact chains of qubits follow the model if the
  sampler draws the qubits from the embedded problem's own distribution at inverse temperature 1.
  A QPU does not promise that distribution: compare its reads with the model's own samples.
- Fit the inverse temperature on a model of the sampler's own graph, as in the section above,
  and set `prefactor` from that. Through chains of qubits the fit moves with their strength.
  On this stand-in at inverse temperature 1, `examples/dimod_sampler.py` fits 0.69 at chain
  strength 0.25, 1.00 at 2, 0.67 at 8, and 1.00 without them. `prefactor` does not scale
  `chain_strength`: choose the chain strength against the scaled biases.

## Reference

The docstrings are the reference: what each call computes, when it is exact, and what it raises.
A sampler reads `linear` and `quadratic` from the module it is bound to. So it also samples a
module of your own that holds the two tensors and derives from [`GraphIndex`](../graph.py), the
package's base class of modules on a graph. Only `complete` needs the model class, which says
which nodes are hidden. With `--outdir docs/media` and `matplotlib`, the three sampler examples
draw this page's figures.
[`examples/boltzmann_machine.py`](../../../../examples/boltzmann_machine.py) is the training loop
through a `DimodSampler` on a Zephyr graph. It prints the effective inverse temperature at every
step, and its `run` function takes `use_qpu=True`.

| Topic | Exact statements in | Example | Tests |
|---|---|---|---|
| The calls of a sampler; `model_biases`, `validate_partial_spins` and `validate_chains`, the three methods for a sampler of your own; CPU, GPU and checkpoints | `TorchSampler` in [`base.py`](base.py) | all below | [`test_base.py`](../../../../tests/test_samplers/test_base.py) |
| Blocks, sweeps, `beta`, seeds, observed spins; the Metropolis update, an alternative to the Gibbs update that this page leaves out | `BlockSampler` in [`block_spin_sampler.py`](block_spin_sampler.py) | [`block_sampler.py`](../../../../examples/block_sampler.py) | [`test_block_sampler.py`](../../../../tests/test_block_sampler.py) |
| One block-Gibbs sweep on plain tensors, which `BlockSampler`, `ParallelTemperingSampler` and `annealed_importance_sampling` call | `block_gibbs_sweep_` in [`functional.py`](../functional.py) | | [`test_ising_functional.py`](../../../../tests/test_ising_functional.py) |
| The path of distributions from inverse temperature 0 to 1, the ladder, exchanges, diagnostics, the base model | the module docstring, `tempering_ladder` and `ParallelTemperingSampler` in [`tempering.py`](tempering.py) | [`parallel_tempering.py`](../../../../examples/parallel_tempering.py) | [`test_tempering.py`](../../../../tests/test_samplers/test_tempering.py) |
| The estimator of the partition function, its importance weights, its standard error and its bias | `annealed_importance_sampling` and `PartitionEstimate` in [`tempering.py`](tempering.py) | [`parallel_tempering.py`](../../../../examples/parallel_tempering.py) | [`test_tempering.py`](../../../../tests/test_samplers/test_tempering.py) |
| Scaling, clipping and submissions; embedding composites; conversion to and from `dimod` | `DimodSampler`, `to_bqm` and `sampleset_to_tensor` in [`dimod_sampler.py`](dimod_sampler.py) | [`dimod_sampler.py`](../../../../examples/dimod_sampler.py), [`boltzmann_machine.py`](../../../../examples/boltzmann_machine.py) | [`test_dimod_sampler.py`](../../../../tests/test_samplers/test_dimod_sampler.py), [`test_utils.py`](../../../../tests/test_utils.py) |
| The estimate of the inverse temperature, with its infinite and negative values; the free energy and the objective | `fit_inverse_temperature` in [`pseudolikelihood.py`](../pseudolikelihood.py); `free_energy` and `quasi_objective` in [`boltzmann_machine.py`](../models/boltzmann_machine.py) | [`dimod_sampler.py`](../../../../examples/dimod_sampler.py) | [`test_pseudolikelihood.py`](../../../../tests/test_pseudolikelihood.py), [`test_boltzmann_machine.py`](../../../../tests/test_boltzmann_machine.py) |

See also: [fit a model without a sampler](../models/README.md#fit-without-a-sampler) and
[score samples against held-out data](../evaluation/README.md#score-samples-against-held-out-data).
