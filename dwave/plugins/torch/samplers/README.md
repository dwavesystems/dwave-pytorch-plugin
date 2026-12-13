# Samplers: block Gibbs, parallel tempering and D-Wave hardware

A sampler draws configurations of *spins*, variables with the values `-1` and `+1`, from a
Boltzmann machine, the package's model of binary data on a graph. You need one to train a model
by maximum likelihood and to generate new data. Start with `BlockSampler`, which runs Markov
chains on a CPU or GPU. `ParallelTemperingSampler` is for distributions with several modes, and
`DimodSampler` wraps a D-Wave quantum processing unit (QPU) or any other sampler of D-Wave's
`dimod` library. The function `annealed_importance_sampling` estimates the normalizing constant.

Each sampler is a `torch.nn.Module` bound to a model at construction, and all three share the
calls `sample()`, `sample(x)`, `complete(observations)` and `sample_biases(linear, quadratic)`.
`sample()` returns spins as a floating-point tensor: one column per node, in the order of
`model.nodes`, and one row per Markov chain or per *read*, a sample that a wrapped sampler
returns. Any of the three fits the same [training loop](../models/README.md#train-a-model-on-data).
They differ in what one `sample()` does, counted in *sweeps*, updates of every spin:

| Sampler | One call of `sample()` | Rows returned |
|---|---|---|
| `BlockSampler` | one sweep per entry of `schedule`, an argument of the constructor; by default one sweep | `num_chains` |
| `ParallelTemperingSampler` | `sample(sweeps=n)` makes `n` sweeps; by default one sweep | `num_chains` |
| `DimodSampler` | one submission to the wrapped sampler | its reads: `num_reads` for D-Wave's samplers |

The model class is `GraphRestrictedBoltzmannMachine`: "graph-restricted" means interactions
restricted to the edges of a graph you choose, not the "restricted" of a restricted Boltzmann
machine. Its parameters are one *linear bias* per node (`linear=`) and one *quadratic bias* per
edge (`quadratic=`). Low energy $E(s)$ means high probability $e^{-E(s)} / Z$ of a configuration
$s$, so a negative quadratic bias makes the two spins of its edge likelier to agree, and a
positive linear bias makes `-1` likelier ([Conventions](../models/README.md#conventions)). The
code is seeded, and its comments state what one run on a CPU gave; yours may differ slightly.

On this page:

- [Block-Gibbs sampling](#block-gibbs-sampling): `sample()`, and the sweeps that chains need
- [Hold observed spins fixed](#hold-observed-spins-fixed): `sample(x)` for the other spins, `complete` for hidden units
- [Several modes: parallel tempering](#several-modes-parallel-tempering): when chains stay in one mode
- [The partition function and the log likelihood](#the-partition-function-and-the-log-likelihood): annealed importance sampling
- [A QPU or any dimod sampler](#a-qpu-or-any-dimod-sampler): hardware behind the same calls, and its temperature
- [Reference](#reference): where the exact statements are

## Block-Gibbs sampling

Gibbs sampling redraws one spin at a time from its distribution given the others. Block-Gibbs
sampling splits the nodes into blocks such that no edge joins two nodes of one block. The spins of
a block are then independent given the rest, so the sampler redraws a whole block at once. One
sweep redraws every block once. A `BlockSampler` finds the blocks by colouring the graph and
keeps `num_chains` Markov chains, independent runs that every call of `sample()` advances.

```python
import networkx as nx
import torch
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import BlockSampler

generator = torch.Generator().manual_seed(0)
graph = nx.grid_2d_graph(4, 4)  # 16 nodes with labels (i, j), and 24 edges
model = GraphRestrictedBoltzmannMachine(
    graph.nodes, graph.edges, linear=0.3 * torch.randn(16, generator=generator),
    quadratic=0.5 * torch.randn(24, generator=generator),
)

sampler = BlockSampler(model, num_chains=2000, seed=0)  # 2000 chains, started from random spins
[block.tolist() for block in sampler.partition]  # two blocks of 8 node indices each

energies = [model.energy(sampler.state).mean().item()]  # the random start: -0.14
for sweep in range(30):
    spins = sampler.sample()  # (2000, 16): every chain advanced by one sweep
    energies.append(model.energy(spins).mean().item())
energies[1], energies[10], energies[30]  # -5.35, -6.47, -6.59, each with standard error 0.05

states = torch.cartesian_prod(*[torch.tensor([-1.0, 1.0])] * 16)  # all 2 ** 16 configurations
state_energies = model.energy(states).detach()
(torch.softmax(-state_energies, 0) * state_energies).sum()  # -6.52: the exact mean energy
```

![Left: a 4-by-4 grid whose nodes alternate between two colours like a checkerboard. Right: the mean energy of 2000 chains falls from about 0 to a dashed line at -6.52 within about ten sweeps and stays there.](../../../../docs/media/samplers_block_gibbs.png)

*Left: the sampler's two blocks. Right: chains that start from random spins need about ten sweeps
before their mean energy reaches the exact value, -6.52, up to the noise of 2000 chains. Drawn by
[`examples/block_sampler.py`](../../../../examples/block_sampler.py).*

Other arguments and calls of a `BlockSampler`:

- `schedule=[1.0] * 100` makes every call 100 sweeps. Its entries are *inverse temperatures*: at
  $\beta$ a sweep targets $e^{-\beta E}$, and the model itself is at 1.
- `initial_states=` sets where the chains start, and `colouring=` maps a node to its block.
- `sampler.to("cuda")` moves the model and the chains to a GPU, and `sampler.state_dict()` holds
  both, so one checkpoint resumes training.
- `sample_biases` serves the `Ising` layer: see [The Ising layer](../nn/README.md#the-ising-layer).

**Good to know**

- The chains are *persistent*: the rows of one call come from different chains, but each call
  continues the last. Training this way is called persistent contrastive divergence, and the
  chains lag behind the changing model ([training](../models/README.md#train-a-model-on-data)).
- How many sweeps the chains need is not known in advance; for samples that do not depend on
  the start, give one call many sweeps ([`BlockSampler`](block_spin_sampler.py)).

## Hold observed spins fixed

In a call `sample(x)`, the `nan` entries of `x` are the spins to sample: the sampler draws them
given the other entries of the same row and returns those unchanged. The method `complete` does
the same for *hidden units*, the nodes whose spins the data do not contain; the other nodes are
*visible*. You need it when [hidden units share edges](../models/README.md#hidden-units).
This code continues with `graph`, `model` and `spins`.

```python
x = torch.full((1, 16), torch.nan)  # one configuration; nan marks a spin to sample
x[0, :4] = 1.0                      # observed: nodes (0, 0) to (0, 3), the top of the figure
conditional = BlockSampler(model, schedule=[1.0] * 30, seed=0)  # 30 sweeps per call
filled = conditional.sample(x, num_samples=2000)  # (1, 2000, 16): 2000 samples for the one x
filled[0].mean(0)  # (16,): 1.0 for the four observed spins, then the means of the 12 free spins

torch.manual_seed(0)  # a new model starts with random quadratic biases
hidden = [(1, 1), (1, 2), (2, 1), (2, 2)]  # the four inner nodes of the grid, which share edges
latent = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges, hidden_nodes=hidden)
latent.connected_hidden  # True: the hidden units cannot be summed out in closed form
latent_sampler = BlockSampler(latent, num_chains=500, schedule=[1.0] * 5, seed=0)
observations = spins[:500, latent.visible_idx]  # stand-in data, (500, 12): the visible columns
completed = latent_sampler.complete(observations)  # (500, 1, 16): 1 sample per observation
# quasi_objective(data, model samples) averages each over its configurations: sizes may differ
latent.quasi_objective(completed, latent_sampler.sample()).backward()  # one training step
```

**Good to know**

- The free spins start at random and run through the sampler's `schedule`, so give it several
  sweeps. `examples/block_sampler.py` prints the largest error among the means of the 12 free
  spins: 0.50 after one sweep and 0.04 after 30. One mean has a standard error of up to 0.022,
  so 0.04 is the noise of the largest of twelve ([`BlockSampler.sample`](block_spin_sampler.py)).
- When no two hidden units share an edge, skip `complete` and pass the observations themselves:
  `quasi_objective` then sums the hidden units out in closed form. Completed observations make
  the data's side of the gradient a Monte Carlo estimate ([`TorchSampler.complete`](base.py)).

## Several modes: parallel tempering

Block-Gibbs chains rarely cross between well-separated *modes*, the regions where a distribution
puts its probability, so their samples misstate how probable each mode is. A
`ParallelTemperingSampler` runs *replicas* of the chains at a *ladder* of inverse temperatures
from 0 to 1, where a replica at $\beta$ samples $e^{-\beta E}$. At 0 the spins are independent and
every sweep yields a new state; at 1 the replica samples the model. Neighbouring replicas exchange
states, which carries new states up to the model. The example builds a model with two modes, all
spins `+1` and all spins `-1`, and starts every chain in the *lighter*, less probable one.

```python
import torch
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import BlockSampler, ParallelTemperingSampler, tempering_ladder

# 12 visible and 4 hidden units. Negative quadratic biases make all spins prefer to agree, and
# small positive linear biases make -1 slightly likelier. Nodes left out of `linear` keep 0
visible = [f"v{i}" for i in range(12)]
hidden = [f"h{j}" for j in range(4)]
edges = [(v, h) for v in visible for h in hidden]
model = GraphRestrictedBoltzmannMachine(
    visible + hidden, edges, hidden_nodes=hidden,
    linear={v: 0.03 for v in visible}, quadratic={edge: -0.4 for edge in edges},
)

def share_up(samples):
    """Share of the chains whose visible spins are mostly +1."""
    visible_spins = samples[:, model.visible_idx]  # the columns of the visible nodes
    return (visible_spins.mean(1) > 0).float().mean()

start = torch.ones(1000, model.n_nodes)  # every chain starts with all spins +1
gibbs = BlockSampler(model, num_chains=1000, schedule=[1.0] * 300, initial_states=start, seed=0)
share_up(gibbs.sample())  # 0.991: after 300 sweeps almost every chain is still there

# 12 evenly spaced inverse temperatures from 0 to 1 and 2 more just above 0: 14 replicas. The
# step away from 0 is the first to stop exchanging states when a model's biases are large
tempered = ParallelTemperingSampler(
    model, betas=tempering_ladder(12, 2), num_chains=1000, initial_states=start, seed=0
)
samples = tempered.sample(sweeps=300)  # (1000, 16): the chains of the replica at beta = 1
share_up(samples)     # 0.356; exact 0.340 (next section); standard error of 1000 chains 0.015
tempered.swap_rates   # shape (13,), from 0.73 to 1.00: neighbouring replicas exchange readily
tempered.round_trips  # 38.5 in these 300 sweeps: 2.7 for each of the 14 states of a chain
```

![Left: bars of the share of chains by number of visible spins at +1. Block Gibbs has almost all its chains at 9 to 12, and parallel tempering is close to the exact dots at both ends. Right: the share of chains in the lighter mode stays near 1 under block Gibbs; under parallel tempering it falls to the exact 0.34 and then fluctuates around it.](../../../../docs/media/samplers_parallel_tempering.png)

*Left: after 300 sweeps the block-Gibbs chains still hold the mode they started in, while the
chains of parallel tempering follow the exact distribution up to sampling noise. Right: the share
of chains in the lighter mode stays at 0.99 under block Gibbs. Under parallel tempering it falls
to the exact 0.34 within about 100 sweeps and ends at 0.36, one standard error (0.015) above it.
Drawn by [`examples/parallel_tempering.py`](../../../../examples/parallel_tempering.py).*

A `ParallelTemperingSampler` can replace a `BlockSampler` in a training loop, because every call
reads the model's current biases; give each step its sweeps, as in `tempered.sample(sweeps=5)`.
The ladder can also start from independent spins at the means of your data, closer to the model
than uniformly random spins: see `base=` in [`ParallelTemperingSampler`](tempering.py).

**Good to know**

- `tempered.swap_rates` holds, per pair of neighbouring replicas, the share of proposed exchanges
  that were accepted: a pair near zero cuts the ladder in two, so add inverse temperatures
  between the two ([`swap_rates`](tempering.py)).
- `tempered.round_trips` counts the journeys of a state from the lowest inverse temperature to
  the model's and back, since construction or the last `tempered.reset_statistics()`. It sums
  the 14 states that the replicas of one chain pass around and averages over the chains; near
  zero, the model's replica receives no new states ([`round_trips`](tempering.py)).
- Good swap rates and round trips rule out a broken ladder, nothing more: no diagnostic proves
  that a run was long enough ([`ParallelTemperingSampler`](tempering.py)).

## The partition function and the log likelihood

The normalizing constant $Z$, called the *partition function*, is a sum over all configurations,
which only a small model can enumerate. The function `annealed_importance_sampling` estimates its
logarithm: it walks chains from inverse temperature 0 to 1 and gives each chain an importance
weight. The *free energy* $F(v)$ is the energy of an observation $v$ with the hidden units summed
out, which needs hidden units that share no edge. With the estimate it gives a log likelihood:
$\log P(v) = -F(v) - \log Z$. This code continues with `model` and `samples` from above.

```python
import itertools
from dwave.plugins.torch.samplers import annealed_importance_sampling

# Exact values, from the 2 ** 12 observations of the visible units
observations = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=12)))
free_energies = model.free_energy(observations).detach()
exact_log_z = torch.logsumexp(-free_energies, 0)  # 20.429
torch.exp(-free_energies - exact_log_z)[observations.mean(1) > 0].sum()  # 0.340

estimate = annealed_importance_sampling(
    model, betas=torch.linspace(0, 1, 500), num_chains=500, seed=0
)
estimate.log_partition      # 20.409: 0.020 below the exact value
estimate.log_weights.std()  # 0.27; divided by 500 ** 0.5, the estimate's standard error: 0.012
# An estimate of the log likelihood of observations: here, of the tempered samples
log_likelihood = -model.free_energy(samples[:, model.visible_idx]) - estimate.log_partition
log_likelihood.mean()       # -2.71 over the 1000 samples, standard error 0.07; exact -2.61
```

![Dots of ten estimates of the log partition function at each of eight numbers of inverse temperatures, from 5 to 1000. For 5 and 10 inverse temperatures the dots scatter widely and mostly below the dashed exact line at 20.43, and they close in on the line as the number grows.](../../../../docs/media/samplers_partition_function.png)

*Each dot is one estimate from 500 chains with its own seed. With 5 inverse temperatures they
scatter from 20.18 to 20.60, mostly below the exact 20.43; with 500 they lie between 20.41 and
20.46. Drawn by [`examples/parallel_tempering.py`](../../../../examples/parallel_tempering.py).*

**Good to know**

- The estimate is the logarithm of a mean of weights, so it tends to fall below $\log Z$, and a
  log likelihood computed with it tends to come out too high ([`PartitionEstimate`](tempering.py)).
- `estimate.log_weights` holds the logarithms of the weights, one per chain: when a few weights
  dominate, use more inverse temperatures ([`PartitionEstimate`](tempering.py)).

## A QPU or any dimod sampler

A `DimodSampler` wraps a *device*: a QPU, or any other sampler of `dimod`, D-Wave's library of
sampler interfaces. It returns the device's reads as a tensor and has the four calls of every
sampler here. But a device has a temperature of its own: given biases with energy $E$, it samples
approximately from $e^{-\beta E}$, at an inverse temperature $\beta$ that you do not know in
advance. So you measure it and rescale the biases, here with a classical sampler at $\beta = 3$.

- `model.estimate_beta(reads)` measures the inverse temperature of reads against the model's own
  biases; the goal is 1.
- `prefactor` multiplies every bias before submission; its default is 1. Divide it by the estimate.
- `linear_range` and `quadratic_range` clip the scaled biases to the ranges the device accepts. A
  clipped bias means that the reads come from another model than yours.
- `sample_kwargs` goes to the device with every submission; keyword arguments of a call, as in
  `sampler.sample(num_reads=100)`, take precedence.

```python
import networkx as nx
import torch
from dwave.samplers import SimulatedAnnealingSampler  # from the package dwave-samplers
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import BlockSampler, DimodSampler

generator = torch.Generator().manual_seed(0)
graph = nx.grid_2d_graph(4, 4)
model = GraphRestrictedBoltzmannMachine(
    graph.nodes, graph.edges, linear=0.3 * torch.randn(16, generator=generator),
    quadratic=0.5 * torch.randn(24, generator=generator),
)

device = SimulatedAnnealingSampler()  # with beta_range=[3, 3] it runs its chains at beta = 3
# seed=0 is for a repeatable example only: in a training loop it would replay the same draws
sampler = DimodSampler(model, device, sample_kwargs=dict(num_reads=1000, beta_range=[3, 3], seed=0))
reads = sampler.sample()               # shape (1000, 16), drawn at prefactor 1
b = model.estimate_beta(reads)         # 2.94: the device's inverse temperature, set to 3
sampler.prefactor /= b                 # the prefactor is now 0.34, close to 1 / 3
corrected = sampler.sample()           # shape (1000, 16), drawn at the new prefactor
model.estimate_beta(corrected)         # 1.03: the reads have the model's temperature
sampler.to_bqm()                       # the dimod.BinaryQuadraticModel that is submitted

# The model's own samples to compare with: 1000 block-Gibbs chains at inverse temperature 1
own = BlockSampler(model, num_chains=1000, schedule=[1.0] * 100, seed=0).sample()
[model.energy(rows).mean().item() for rows in (own, reads, corrected)]  # -6.47, -9.91, -6.61
# The exact mean energy is -6.52, and such a mean over 1000 rows has a standard error of 0.07
```

![Three cumulative curves of the energy of 1000 rows. The curve of the reads at prefactor 1 jumps to 0.41 at the lowest energy and reaches 1 near -8. The curve of the reads at the corrected prefactor lies on the thick grey curve of the model's own samples, which rises gradually from -10.5 to 0.](../../../../docs/media/samplers_device_temperature.png)

*Each curve gives the share of 1000 rows at or below an energy. At prefactor 1 the reads are too
cold: 0.41 of them sit at the lowest energy, against 0.02 of the model's own samples. After the
correction the curve of the reads lies on the model's, up to sampling noise. Drawn by
[`examples/dimod_sampler.py`](../../../../examples/dimod_sampler.py).*

With a QPU, three things change. The wrapped sampler is a `DWaveSampler`. The model lives on the
QPU's own graph, with qubits as its nodes and couplers, the physical links between qubits, as its
edges. A `DimodSampler` submits the model as it is and maps nothing onto another graph. And the
arguments change: the ranges are the QPU's own, `answer_mode="raw"` returns every read, and
`auto_scale=False` stops the QPU from rescaling the biases, which would undo the prefactor.
This code reuses the imports above and needs a QPU; `tests/test_documentation.py` only compiles it.

```python
import math
from dwave.system import DWaveSampler  # from dwave-system, installed with this package

qpu = DWaveSampler()
qpu_graph = qpu.to_networkx_graph()  # the working qubits and couplers of this QPU
qpu_model = GraphRestrictedBoltzmannMachine(qpu_graph.nodes, qpu_graph.edges)
qpu_sampler = DimodSampler(
    qpu_model,
    qpu,
    linear_range=qpu.properties["h_range"],
    quadratic_range=qpu.properties["j_range"],
    # answer_mode="raw": the reads are not aggregated; auto_scale=False: the QPU must not
    # rescale the biases itself
    sample_kwargs=dict(num_reads=1000, answer_mode="raw", auto_scale=False),
)
qpu_reads = qpu_sampler.sample()  # shape (1000, number of qubits)
qpu_b = qpu_model.estimate_beta(qpu_reads)
if math.isfinite(qpu_b) and qpu_b > 0:  # otherwise do not divide: see below
    qpu_sampler.prefactor /= qpu_b
    qpu_model.estimate_beta(qpu_sampler.sample())  # measure again, as above: the goal is 1
```

**Good to know**

- A QPU's reads need not follow $e^{-\beta E}$ for any $\beta$, so the estimate is an *effective*
  inverse temperature. At 1 the reads have the model's temperature, not its distribution, and a
  gradient from them is approximate beyond Monte Carlo noise ([`DimodSampler`](dimod_sampler.py)).
- Divide only by a finite, positive estimate. An infinite one means that every spin of every read
  has the likelier of its two values given the others: the reads are too cold to measure, so halve
  `prefactor` and measure again. A negative one means reads that contradict the model's biases,
  usually a sign error upstream ([`fit_inverse_temperature`](../pseudolikelihood.py)).
- The estimate is cheap, so monitor it at every training step. `sample(x)` and `complete` are
  not: they make one submission per row of data ([`DimodSampler`](dimod_sampler.py)).

## Reference

The docstrings are the reference: what each call computes, when it is exact, and what it raises.
With `--outdir docs/media` and `matplotlib`, the three sampler examples draw this page's figures.
[`examples/boltzmann_machine.py`](../../../../examples/boltzmann_machine.py) is the training loop
through a `DimodSampler` on a Zephyr graph, one of the graph families of D-Wave's QPUs. It prints
the effective inverse temperature at every step; its `run` function takes `use_qpu=True`.

| Topic | Exact statements in | Example | Tests |
|---|---|---|---|
| The calls that every sampler shares; CPU, GPU and checkpoints | `TorchSampler` in [`base.py`](base.py) | all below | [`test_base.py`](../../../../tests/test_samplers/test_base.py) |
| Blocks, sweeps, the schedule, seeds, observed spins; the Metropolis update, an alternative to the Gibbs update that this page leaves out | `BlockSampler` in [`block_spin_sampler.py`](block_spin_sampler.py) | [`block_sampler.py`](../../../../examples/block_sampler.py) | [`test_block_sampler.py`](../../../../tests/test_block_sampler.py) |
| The path of distributions from inverse temperature 0 to 1, the ladder, exchanges, diagnostics | the module docstring, `tempering_ladder` and `ParallelTemperingSampler` in [`tempering.py`](tempering.py) | [`parallel_tempering.py`](../../../../examples/parallel_tempering.py) | [`test_tempering.py`](../../../../tests/test_samplers/test_tempering.py) |
| The estimator of the partition function, its importance weights and its bias | `annealed_importance_sampling` and `PartitionEstimate` in [`tempering.py`](tempering.py) | [`parallel_tempering.py`](../../../../examples/parallel_tempering.py) | [`test_tempering.py`](../../../../tests/test_samplers/test_tempering.py) |
| Scaling, clipping and submissions; conversion to and from `dimod` | `DimodSampler` in [`dimod_sampler.py`](dimod_sampler.py); `to_bqm` and `sampleset_to_tensor` in [`utils.py`](../utils.py) | [`dimod_sampler.py`](../../../../examples/dimod_sampler.py), [`boltzmann_machine.py`](../../../../examples/boltzmann_machine.py) | [`test_dimod_sampler.py`](../../../../tests/test_samplers/test_dimod_sampler.py), [`test_utils.py`](../../../../tests/test_utils.py) |
| The temperature estimate, with its infinite and negative values; the free energy and the objective | `estimate_beta`, `free_energy` and `quasi_objective` in [`boltzmann_machine.py`](../models/boltzmann_machine.py); `fit_inverse_temperature` in [`pseudolikelihood.py`](../pseudolikelihood.py) | [`dimod_sampler.py`](../../../../examples/dimod_sampler.py) | [`test_pseudolikelihood.py`](../../../../tests/test_pseudolikelihood.py), [`test_boltzmann_machine.py`](../../../../tests/test_boltzmann_machine.py) |

See also: [fit a model without a sampler](../models/README.md#fit-without-a-sampler) and
[score samples against held-out data](../evaluation/README.md#score-samples-against-held-out-data).
