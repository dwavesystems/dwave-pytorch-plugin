# Models: Boltzmann machines and baselines

`GraphRestrictedBoltzmannMachine` is a *Boltzmann machine*: a generative model of binary data whose
variables are the nodes of a graph you choose and whose pairwise interactions are its edges.
"Graph-restricted" means that the interactions are restricted to those edges: hidden units are
optional, and a restricted Boltzmann machine is one special case. The model is a `torch.nn.Module`,
so you train it in a PyTorch loop with a sampler; a model without hidden units can also be
[fitted without a sampler](#fit-without-a-sampler). Three *baselines*, simple models fitted in one
call, mark what a trained model must beat. Fair coins match nothing of the data, independent spins
match their means, and the signs of a correlated Gaussian vector match their means and pairwise
correlations.

On this page:

- [Conventions](#conventions): spins, the signs of the energy, and where the biases live
- [Train a model on data](#train-a-model-on-data): the training loop and how to check its result
- [Hidden units](#hidden-units): latent variables, summed out in closed form or sampled
- [Fit without a sampler](#fit-without-a-sampler): pseudolikelihood, the Bethe inverse, and the
  inverse temperature of samples
- [Baselines](#baselines): fair coins, independent spins and the dichotomized Gaussian
- [Reference](#reference): where the exact statements are

## Conventions

Every module of the package follows these conventions, and the other guides link here. A *spin* is a
variable that takes the values $-1$ and $+1$; the package uses this term from physics for every
binary unit. The model gives every configuration $s$ of the spins an *energy* and a probability:

$$
E(s) = \sum_i h_i s_i + \sum_{(i, j)} J_{ij} s_i s_j, \qquad P(s) = \frac{e^{-E(s)}}{Z}
$$

The number $h_i$ is the *linear bias* of node $i$ and $J_{ij}$ the *quadratic bias* of edge
$(i, j)$: the bias and the weight of machine-learning texts. The *partition function* $Z$ is the sum
of $e^{-E(s)}$ over all configurations, so that the probabilities sum to one.

- **Signs.** Low energy means high probability: a positive linear bias makes $-1$ the likelier value
  of its spin, and a negative quadratic bias makes the two spins of its edge likelier to agree.
  These are the signs of `dimod`, the library behind D-Wave's samplers; texts that write the energy
  with minus signs use biases of the opposite sign.
- **Inverse temperature and sweeps.** At *inverse temperature* $\beta$ the distribution is
  proportional to $e^{-\beta E(s)}$; the model is at 1. A *sampler* draws samples of a model. The
  `BlockSampler` of this page does so in *sweeps*: one sweep updates every spin that is not held
  fixed. It samples at one inverse temperature, `beta=1.0` by default, and a call
  `sample(sweeps=100)` takes 100 sweeps, one when `sweeps` is left out. A list `betas` is the
  *ladder* of a `ParallelTemperingSampler`: the inverse temperatures that it samples side by side.
- **Spins, data and samples.** A tensor of *spins* is floating point (`torch.float32` by
  default) with entries of exactly `-1.0` or `+1.0`. Its last dimension holds one column per node,
  in the order of `model.nodes`: a *complete configuration*. Any leading dimensions are batches.
  *Data* are the rows you observed, and *samples* the rows drawn from a model or a sampler. Bits
  become spins as `2.0 * bits - 1`.
- **What a call accepts.** Every call checks its spins and raises `ValueError` on anything but
  complete configurations: on bits, on integers, on another number of columns. Three kinds of call
  accept more, as their docstrings say. For a model with [hidden units](#hidden-units),
  `pad_visible` and `sampler.complete` take *observations*: one column per visible node.
  `free_energy` and `quasi_objective` take observations only if no two hidden units share an
  edge, and raise `ValueError` on them otherwise. `effective_field`, `conditional_expectation`
  and `sampler.sample` take `nan` for a spin that is unknown. `quasi_objective(data=...)` and
  `moments` take expectations of spins, any values from -1 to 1.
- **Biases.** `model.linear` holds one bias per node, in the order of `model.nodes`, and
  `model.quadratic` one per edge, in the order of `model.edges`; no matrix is stored. The
  constructor takes `linear=` and `quadratic=` as tensors in these orders, or as mappings that
  name every node and every edge. Without them the linear biases start at zero and the quadratic
  ones small and random. `model.set_linear` and `model.set_quadratic` take a tensor of all biases,
  or a mapping: they then change the biases that it names and keep the others.
- **Randomness.** A draw that happens once takes `generator=`, a `torch.Generator`; left out, the
  draw uses PyTorch's global generator, which `torch.manual_seed` seeds. The random initial
  quadratic biases of a model are such a draw, and so is the `sample` of a [baseline](#baselines).
  A `BlockSampler` or a `ParallelTemperingSampler`, which keeps a stream of draws across calls and
  devices, takes `seed=` instead.
- **Checkpoints.** `model.state_dict()` holds three tensors: the biases `linear` and `quadratic`,
  stored by position, and `graph_json`, the lists of nodes, edges and hidden nodes as JSON text.
  `load_state_dict` compares these lists with those of the model it loads into and raises
  `ValueError` at the first difference. The lists are the larger part of a checkpoint: 0.50 MB
  beside 0.18 MB of biases on the Pegasus graph `pegasus_graph(16)` (5,640 nodes, 40,484 edges).
- **The model comes first.** Every function that takes a model takes it as its first argument, and
  so does every sampler. Where a function also takes `linear=` and `quadratic=`, pass them by
  keyword, or leave them out to use the model's own biases.

```python
import torch
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine

model = GraphRestrictedBoltzmannMachine(
    nodes=["a", "b", "c"], edges=[("a", "b"), ("b", "c")],
    linear={"a": 0.0, "b": 0.5, "c": 0.0}, quadratic={("a", "b"): -1.0, ("b", "c"): 0.3},
)
model.linear     # [0.0, 0.5, 0.0]: one bias per node, in the order of model.nodes
model.quadratic  # [-1.0, 0.3]: one bias per edge, in the order of model.edges

spins = torch.tensor([[1.0, 1.0, -1.0]])  # one configuration: a = +1, b = +1, c = -1
model.energy(spins)                       # [-0.8] = 0.5 * 1 - 1.0 * (1 * 1) + 0.3 * (1 * -1)
field = model.effective_field(spins)      # [[-1.0, -0.8, 0.3]]
torch.sigmoid(-2 * field)                 # [[0.88, 0.83, 0.35]]: P(spin = +1 | the other two)
```

The *effective field* of a spin is its linear bias plus the sum of $J_{ij} s_j$ over its neighbours
$j$; given all other spins, the spin is $+1$ with probability `sigmoid(-2 * field)`. Given `b = +1`,
node `a` is thus likely to be `+1` too, and node `c` likelier to be `-1`.

## Train a model on data

Maximum likelihood needs samples of the model at every gradient step, so the loop holds a sampler
next to the optimizer. Here it is a `BlockSampler`. It splits the nodes into *blocks* with no edge
inside, by colouring the graph. A sweep takes the blocks in turn and redraws all spins of a block
together, given the spins outside it. The sampler keeps *chains*: configurations that each call of
`sample()` sweeps on from where the last call left them. They follow the changing model only
approximately, so the loop is approximate maximum likelihood. The example fits a model on a 4-by-4
grid to data of a *teacher*, a second model with known biases, so that the result can be checked.
The graph is yours to choose: that of a quantum processing unit (QPU) for a model meant to run on
one, or the complete graph, on which the [Bethe inverse](#fit-without-a-sampler) scores which pairs
interact.

```python
import networkx as nx
import torch
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import BlockSampler

torch.manual_seed(0)
graph = nx.grid_2d_graph(4, 4)  # 16 nodes and 24 edges; a node can be any hashable label

# Stand-in for your data: samples of a teacher model with random biases. Each of 4000 Markov
# chains starts from random spins and makes 100 sweeps at inverse temperature 1
teacher = GraphRestrictedBoltzmannMachine(
    graph.nodes, graph.edges, linear=0.3 * torch.randn(16), quadratic=0.5 * torch.randn(24)
)
data = BlockSampler(teacher, num_chains=4000, seed=0).sample(sweeps=100)
data.shape, data.dtype  # (4000, 16), torch.float32; every entry is -1.0 or +1.0

model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
sampler = BlockSampler(model, num_chains=500, seed=1)  # each sample() call takes one sweep
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
for step in range(500):
    batch = data[torch.randint(len(data), (500,))]  # any size: it need not equal num_chains
    optimizer.zero_grad()
    # A scalar: the mean energy of the batch minus that of the samples. Only its gradient is used
    model.quasi_objective(data=batch, samples=sampler.sample()).backward()
    optimizer.step()

# The check. A new sampler starts from random spins, so it needs many sweeps, like the data's
samples = BlockSampler(model, num_chains=4000, seed=2).sample(sweeps=100)
gap = (model.moments(data) - model.moments(samples)).abs()  # shape (40,): 16 nodes, then 24 edges
gap[:16].max()  # of the mean spins: a few hundredths, the sampling noise of 4000 rows
gap[16:].max()  # of the mean products along the edges: likewise
torch.corrcoef(torch.stack([model.quadratic, teacher.quadratic]))[0, 1]  # above 0.99
```

Each call of `sampler.sample()` advances the sampler's 500 chains by one sweep and returns their
spins. `quasi_objective` returns the mean energy of the data minus the mean energy of the samples.
Its gradient estimates that of the negative log likelihood. It is a difference of *moments*, data
minus samples: mean spins for the linear biases, mean products along the edges for the quadratic
ones. The method `model.moments` returns all 40 in one tensor, in that order.
[Block-Gibbs sampling](../samplers/README.md#block-gibbs-sampling) explains the sampler.

![Two scatter plots with a dashed line y = x. Left: 40 moments of fresh samples of the model against the same moments of the data; the grey points from before training scatter around zero, and the blue points from after training lie on the line. Right: the 24 quadratic biases of the model against the teacher's; grey points scatter around zero, blue points lie on the line.](../../../../docs/media/models_training.png)

*Left: each of the 40 points is one moment, the mean of a spin (16) or of the product of the two
spins of an edge (24), in samples of the model against the data. They are off the line `y = x`
before training (grey) and on it after (blue). Right: the same for the 24 quadratic biases, against
the teacher's. Drawn by [`examples/quickstart.py`](../../../../examples/quickstart.py).*

**Good to know**

- The value of the objective is not a likelihood and does not measure progress: compare moments
  of the data with those of fresh samples ([`quasi_objective`](boltzmann_machine.py)).
- The chains persist between steps and lag behind the changing model, which biases the gradient:
  lower the learning rate or take more sweeps per call, as in `sampler.sample(sweeps=5)`
  ([`quasi_objective`](boltzmann_machine.py)).
- On a GPU, call `sampler.to("cuda")`, which also moves the model and the chains, and move the data;
  for a QPU, see [A QPU or any dimod sampler](../samplers/README.md#a-qpu-or-any-dimod-sampler).

## Hidden units

*Hidden units* are latent variables: nodes whose spins the data do not contain. The models above
have none. Name them with `hidden_nodes=`; observations then have one column per *visible* node, in
the order of `model.visible_nodes`. When no two hidden units share an edge, the model sums them out
in closed form, and the loop needs only the visible columns of data and samples. The example trains
a *restricted* Boltzmann machine, whose edges all join a visible unit to a hidden one.

```python
import torch
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import BlockSampler

# Data: 4000 copies of four random patterns of 12 spins, each spin flipped with probability 0.1
generator = torch.Generator().manual_seed(0)
patterns = 2.0 * torch.randint(0, 2, (4, 12), generator=generator) - 1
flips = 1 - 2.0 * (torch.rand(4000, 12, generator=generator) < 0.1)
data = patterns[torch.randint(0, 4, (4000,), generator=generator)] * flips

visible = [f"visible{i}" for i in range(12)]
hidden = [f"hidden{j}" for j in range(6)]
edges = [(v, u) for v in visible for u in hidden]  # no edge joins two hidden units
rbm = GraphRestrictedBoltzmannMachine(
    visible + hidden, edges, hidden_nodes=hidden, generator=generator  # its initial biases
)
sampler = BlockSampler(rbm, num_chains=500, seed=0)  # two blocks: the hidden and the visible units
optimizer = torch.optim.SGD(rbm.parameters(), lr=0.05)
for step in range(500):
    batch = data[torch.randint(len(data), (500,), generator=generator)]  # (500, 12)
    samples = sampler.sample()[:, rbm.visible_idx]  # (500, 12): the visible columns of all 18
    optimizer.zero_grad()
    rbm.quasi_objective(data=batch, samples=samples).backward()
    optimizer.step()

def distance(spins):
    """Mean share of the spins of a row that differ from the nearest pattern."""
    return (spins[:, None, :] != patterns).float().mean(-1).min(-1).values.mean()

fresh = BlockSampler(rbm, num_chains=2000, seed=1).sample(sweeps=200)  # (2000, 18)
distance(fresh[:, rbm.visible_idx])  # 0.10: each sample is a noisy copy of some pattern
distance(data)                       # 0.10 as well
random_spins = 2.0 * torch.randint(0, 2, (2000, 12), generator=generator) - 1
distance(random_spins)               # 0.36
```

![Three pictures of spins, 12 visible units wide. Left: the four patterns. Middle: 12 rows of the data for each pattern. Right: 12 fresh samples of the model for each pattern. In the middle and right pictures every row is its pattern with at most a few spins flipped.](../../../../docs/media/models_hidden_units.png)

*Middle and right: rows of the data and of the model's samples, grouped by the pattern they are
nearest to. Each group shows the first 12 such rows in the order drawn: no row is picked or sorted
by its distance. Each of the two pictures shows 576 spins, of which 58 (data) and 54 (samples)
differ from the pattern. Drawn by
[`examples/restricted_boltzmann_machine.py`](../../../../examples/restricted_boltzmann_machine.py).*

A distance of 0.10 says that each sample is a noisy copy of some pattern. It does not say how often
each pattern occurs. The script that draws the figure, `examples/restricted_boltzmann_machine.py`,
counts that too. In its output the third pattern is nearest to 0.31 of the 2000 samples and to 0.24
of the data; sampling noise explains about 0.01 of that difference. Samples alone cannot tell a
model that over-weights the pattern from chains that have not mixed between the patterns. Two groups
of chains started far apart tell the two apart for a model of any size:
[Check a run](../samplers/README.md#check-a-run-two-starts-and-standard-errors-over-chains). This
model is small enough for an exact answer. The same script sums the model's probabilities of all
4096 observations, and the share of the third pattern is 0.32: the model itself over-weights it.

The code below continues with these names. The *free energy* of an observation is its energy with
the hidden units summed out: the lower it is, the likelier the observation.

```python
rbm.free_energy(patterns).mean()      # about -17
rbm.free_energy(random_spins).mean()  # about -8: a random row is far less likely than a pattern

# What the hidden units encode. pad_visible marks them as unknown (nan) beside each row, and
# conditional_expectation replaces every unknown by its expected spin given the row. The six
# columns that rbm.hidden_idx selects are the nodes of rbm.hidden_nodes, in that order
codes = rbm.conditional_expectation(rbm.pad_visible(patterns))[:, rbm.hidden_idx]  # (4, 6)
codes.sign()  # four different rows of signs: the hidden units tell the patterns apart

# Hidden units that share an edge cannot be summed out: the sampler fills them in instead
connected = GraphRestrictedBoltzmannMachine(
    visible + hidden, edges + [("hidden0", "hidden1")], hidden_nodes=hidden, generator=generator
)
sampler = BlockSampler(connected, num_chains=500, seed=0)  # three blocks now
completed = sampler.complete(batch, sweeps=5)  # (500, 1, 18): each row, its hidden spins sampled
connected.quasi_objective(data=completed, samples=sampler.sample()).backward()  # whole rows
```

**Good to know**

- When hidden units share an edge, `model.connected_hidden` is `True`: `free_energy` then raises
  `ValueError`, and so does `quasi_objective` when it is given rows of visible spins only
  ([`free_energy`](boltzmann_machine.py)).
- `sampler.complete(batch, sweeps=5)` takes any number of rows and leaves the sampler's chains
  alone. For each row it starts from random hidden spins and sweeps them `sweeps` times with the
  visible spins held fixed. Pass `sweeps=1` when no two hidden units share an edge: one sweep is
  then exact. Pass several when two do, as here: their spins come closer to their distribution
  given the row with every sweep. Its middle axis counts samples per row (`num_samples=`, by
  default 1), and the data's part of the gradient is then an estimate too
  ([`quasi_objective`](boltzmann_machine.py)).
- The free energy lacks the partition function: for a log likelihood, estimate it as in
  [The partition function and the log likelihood](../samplers/README.md#the-partition-function-and-the-log-likelihood).

## Fit without a sampler

A model without hidden units can be fitted from the data alone. *Maximum pseudolikelihood* fits the
distribution of each spin given all the others. It is convex and deterministic and needs no chains,
at some loss of statistical efficiency. Prefer it to the training loop for such a model on one
condition: the rows must be many enough to determine the biases, and stronger biases take more
rows. The end of this section shows data that fail the condition. The *Bethe inverse* is faster and
approximate: it reads the biases off the means and covariances of the data. A third fit holds the
biases fixed and estimates the inverse temperature of samples.

```python
import networkx as nx
import torch
from dwave.plugins.torch.bethe import fit_bethe
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.pseudolikelihood import fit_inverse_temperature, fit_pseudolikelihood
from dwave.plugins.torch.pseudolikelihood import negative_log_pseudolikelihood
from dwave.plugins.torch.samplers import BlockSampler

generator = torch.Generator().manual_seed(0)
graph = nx.grid_2d_graph(4, 4)
# The teacher of "Train a model on data", built again: the same known biases
teacher = GraphRestrictedBoltzmannMachine(
    graph.nodes,
    graph.edges,
    linear=0.3 * torch.randn(16, generator=generator),
    quadratic=0.5 * torch.randn(24, generator=generator),
)
# Stand-in for your data: 20000 samples of the teacher, and 5000 held out
data = BlockSampler(teacher, num_chains=20000, seed=0).sample(sweeps=100)
held_out = BlockSampler(teacher, num_chains=5000, seed=1).sample(sweeps=100)

# 1. Maximum pseudolikelihood: every bias, as a function of a graph and data
model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
fit = fit_pseudolikelihood(model, data)            # with diagnostics: fit.converged is True
model.set_linear(fit.linear)                       # a setter takes a tensor of all biases: one
model.set_quadratic(fit.quadratic)                 # per node, or per edge, in the model's order
(model.quadratic - teacher.quadratic).abs().max()  # about 0.02: the noise of 20000 rows

# Standard errors by the bootstrap: fit again on rows drawn with replacement, here 20 times
refits = []
for _ in range(20):
    rows = data[torch.randint(len(data), (len(data),), generator=generator)]
    refits.append(fit_pseudolikelihood(model, rows).quadratic)
# One standard error per edge, with the median 0.0099. The check: over 200 fresh data sets of
# 20000 rows, the standard deviation of an edge's estimate has the median 0.0101. From 20
# refits, one standard error is itself uncertain by one part in six: take more for a sharper one
torch.stack(refits).std(0)

# 2. The Bethe inverse: every bias in closed form, from means and covariances
bethe = fit_bethe(model, data)                     # a second estimate; the model keeps the first
(bethe.quadratic - teacher.quadratic).abs().max()  # about 0.02 while the biases are this weak
bethe.capped.any()                                 # False: no edge is flagged as unsolved (below)

# Score both estimates on held-out data, in nats (natural-log units) per row; smaller is better
negative_log_pseudolikelihood(model, held_out)   # about 6.71, and the same for the Bethe inverse
negative_log_pseudolikelihood(model, held_out, linear=bethe.linear, quadratic=bethe.quadratic)

# 3. The inverse temperature of samples, for given biases: here samples drawn at 2
cold = BlockSampler(teacher, num_chains=5000, beta=2.0, seed=2).sample(sweeps=200)
estimate = fit_inverse_temperature(teacher, cold)
estimate.beta, estimate.standard_error           # close to 2, with a standard error near 0.02
estimate.converged                               # True: read it before you use the estimate
```

![Two scatter plots of estimated against true quadratic biases with a dashed diagonal, where the two are equal. Left: both estimates of all 24 edges lie on the diagonal. Right, for quadratic biases three times as strong: the estimates by maximum pseudolikelihood stay close to the diagonal, several estimates by the Bethe inverse leave it, and two ringed points labelled capped lie far from it, near 2.8 and -2.8.](../../../../docs/media/models_sampler_free_fits.png)

*Left: both estimates lie on the diagonal, where an estimate equals the true bias. Right: the same
fits for a copy of the teacher whose quadratic biases are three times as strong; its linear biases
are the teacher's. Maximum pseudolikelihood stays within 0.13 of the diagonal on all 24 edges. The
Bethe inverse does so on 17 edges and is off by 0.19 to 0.80 on 5 more. On the two ringed edges it
is far off: its estimates are 2.77 and -2.75 where the true biases are 0.73 and -1.11. Drawn by
[`examples/pseudolikelihood.py`](../../../../examples/pseudolikelihood.py), which prints these
numbers.*

With quadratic biases five times as strong, 20,000 rows no longer determine the estimate, and here
the fit warns. It looks for two signs, and its result holds both. `fit.predicted` marks the spins
that their neighbours predict in every row: one spin here. `fit.max_abs_bias` is the largest
absolute bias. The second sign is a value above half the natural logarithm of the number of rows,
the largest bias that a spin without neighbours can get: here 12.5 against 4.95. The estimate is
off by up to 8.5, and by 1.3 with the penalty `l2=1 / 20000`. The same script runs this case and
prints these numbers. The signs are hints, not proofs: an undetermined estimate can show neither,
and a determined one can show the first. When in doubt, fit again with `tolerance_grad=1e-5` and
compare: a determined estimate barely moves. The bootstrap needs an estimate that the data
determine. On these rows all 20 refits warned, and their spread, from 0.03 to 26 over the edges,
is no standard error: it shows where the optimizer stopped
([`fit_pseudolikelihood`](../pseudolikelihood.py)).

**Good to know**

- Maximum pseudolikelihood refuses data in which a spin, or the product of the two spins of an edge,
  never changes: pass a penalty, `l2=`. A penalty `l1=` shrinks the biases but, unlike a lasso
  solver, drives none to exactly zero: the optimizer has no thresholding step. A fit with `l1=`
  often stops short of its optimum. `fit.grad_inf_norm` then holds its *residual*, a distance from
  the optimum that is about as large as the error of the biases, often 1e-4 to 1e-2. State the
  precision you need in `tolerance_grad` ([`fit_pseudolikelihood`](../pseudolikelihood.py)).
- With loops in the graph the Bethe inverse is approximate, and it needs clearly more rows than
  nodes. An edge whose equation has no solution is flagged in `bethe.capped`, like the two ringed
  edges above. It gets the strongest bias that the *smoothing* allows. By default the method
  treats every pair of spins as if one further row had been seen, with the two spins independent,
  which keeps every bias finite. That bias is a limit, not an estimate ([`bethe.py`](../bethe.py)).
- Samples that follow the model at no inverse temperature, such as those of a QPU, still get a
  number, an *effective* inverse temperature. A value of 1 does not show that they follow the
  model ([`fit_inverse_temperature`](../pseudolikelihood.py)).

## Baselines

A trained model can sit close to the data without having learned much. Three baselines mark what is
cheap, weakest first: fair coins (`uniform`), independent spins at the data's means (`bernoulli`),
and a *dichotomized Gaussian* (`dichotomized`), the signs of a correlated Gaussian vector, which
also matches pairwise correlations. The example uses the data of [Hidden units](#hidden-units).

```python
import torch
from dwave.plugins.torch.models import BASELINES

generator = torch.Generator().manual_seed(0)
patterns = 2.0 * torch.randint(0, 2, (4, 12), generator=generator) - 1
flips = 1 - 2.0 * (torch.rand(4000, 12, generator=generator) < 0.1)
data = patterns[torch.randint(0, 4, (4000,), generator=generator)] * flips

def distance(spins):
    """Mean share of the spins of a row that differ from the nearest pattern."""
    return (spins[:, None, :] != patterns).float().mean(-1).min(-1).values.mean()

for name, baseline_class in BASELINES.items():  # "uniform", "bernoulli", "dichotomized"
    baseline = baseline_class(12)               # the number of spins
    baseline.fit(data)                          # an (N, 12) float tensor of -1.0 and +1.0
    samples = baseline.sample(4000, generator=generator)  # (4000, 12), float32
    gap_mean = (samples.mean(0) - data.mean(0)).abs().max()
    gap_pair = (torch.corrcoef(samples.T) - torch.corrcoef(data.T)).abs().max()
    print(f"{name:13s} {gap_mean:.2f}  {gap_pair:.2f}  {distance(samples):.2f}")
# Largest gap to the data of a mean spin and of a pairwise correlation; distance to a pattern
# uniform       0.83  0.63  0.36
# bernoulli     0.04  0.63  0.22
# dichotomized  0.02  0.06  0.12
gaussian = baseline  # the dichotomized Gaussian, the only baseline with a record, fit_info
# Its fit warned (RuntimeWarning). A pairwise table counts how often two spins take each of
# their four combinations of signs. The fit solves each pair on its own for the correlation
# that a Gaussian vector needs to give that table. Here no single vector has all those
# correlations, so the fit shifted them to the nearest ones that a vector can have. The
# record holds the largest shift
gaussian.fit_info["projection_max_change"]  # 0.04: beyond 0.02, the sampling noise of one pair
```

![Three matrices of the pairwise correlations of 12 spins with one colour bar from -1 to 1. Left, the data: a pattern of positive and negative correlations among nine of the spins. Middle, independent spins: only the diagonal is left. Right, the dichotomized Gaussian: the same pattern as the data.](../../../../docs/media/models_baselines.png)

*Pairwise correlations of the 12 spins. Samples of independent spins at the data's means (middle)
keep none of the correlations in the data (left); samples of the dichotomized Gaussian (right) keep
them.
Spins 0, 1 and 10 have the same value in all four patterns and so correlate with nothing: the blank
rows and columns. Drawn by [`examples/baselines.py`](../../../../examples/baselines.py).*

The restricted Boltzmann machine's samples lie at 0.10 from the nearest pattern, like the data.
Measured from random spins (0.36), it seems to have learned nearly everything; measured from the
dichotomized Gaussian (0.12), it has added little to means and pairwise correlations.

**Good to know**

- Fit the baselines to the data the model was trained on, and score their samples like its own.
  `captured_share` then reads every score on one scale, the share of the data's structure that
  the samples of a model capture:
  [Score samples against held-out data](../evaluation/README.md#score-samples-against-held-out-data).
- A dichotomized Gaussian cannot always match every pair. Its `fit` warns when it shifted a
  correlation of its Gaussian vector by more than the sampling noise of one pair,
  $(\pi/2)/\sqrt{N}$ for `N` rows. A smaller shift is silent, so read `fit_info`
  ([Diagnostics](../../../../docs/baselines.md#diagnostics-fit_info)). With about four rows per
  spin or fewer, noise alone can shift one that far
  ([the projection](../../../../docs/baselines.md#pairwise-solutions-need-not-fit-together-the-projection)).
- A baseline gives samples, not probabilities. To save one, save its `state_dict()`. The
  dichotomized Gaussian alone has a `fit_info`: save it beside the state
  ([Saving and loading](../../../../docs/baselines.md#saving-and-loading)).

## Reference

The docstrings state what each call computes, under which conditions and with which errors; the API
reference is built from them. Each example is the long form of one section of this page; with
`--outdir docs/media` it also draws that section's figure, which needs `matplotlib`.

| Topic | Exact statements in | Example | Tests |
|---|---|---|---|
| The model: energy and signs, initial biases, hidden units, checkpoints | `GraphRestrictedBoltzmannMachine` in [`boltzmann_machine.py`](boltzmann_machine.py) | [`quickstart.py`](../../../../examples/quickstart.py) | [`test_boltzmann_machine.py`](../../../../tests/test_boltzmann_machine.py) |
| The objective and what its gradient estimates; the free energy; conditional expectations | `quasi_objective`, `free_energy`, `pad_visible` and `conditional_expectation` in [`boltzmann_machine.py`](boltzmann_machine.py) | [`quickstart.py`](../../../../examples/quickstart.py), [`restricted_boltzmann_machine.py`](../../../../examples/restricted_boltzmann_machine.py) | [`test_boltzmann_machine.py`](../../../../tests/test_boltzmann_machine.py) |
| Nodes and edges, energies, effective fields, batches of models, biases that are left out | `GraphIndex`, the base class of the model, in [`graph.py`](../graph.py) | all four | [`test_graph.py`](../../../../tests/test_graph.py) |
| Maximum pseudolikelihood: objective, convexity, consistency, penalties and their optimality measure, degenerate data, the diagnostics of strongly dependent data | the module docstring, `fit_pseudolikelihood`, `PseudolikelihoodFit` and `negative_log_pseudolikelihood` in [`pseudolikelihood.py`](../pseudolikelihood.py) | [`pseudolikelihood.py`](../../../../examples/pseudolikelihood.py) | [`test_pseudolikelihood.py`](../../../../tests/test_pseudolikelihood.py) |
| The inverse temperature of samples: estimator, standard error, infinite estimates, effective inverse temperature | `fit_inverse_temperature` and `InverseTemperatureFit` in [`pseudolikelihood.py`](../pseudolikelihood.py) | [`pseudolikelihood.py`](../../../../examples/pseudolikelihood.py) | [`test_pseudolikelihood.py`](../../../../tests/test_pseudolikelihood.py) |
| The Bethe inverse: its three steps, trees and loops, capped edges, smoothing | the module docstring, `fit_bethe`, `bethe_inverse` and `BetheFit` in [`bethe.py`](../bethe.py) | [`pseudolikelihood.py`](../../../../examples/pseudolikelihood.py) | [`test_bethe.py`](../../../../tests/test_bethe.py) |
| The baselines: contract, diagnostics and warnings, the method with its proofs, limitations | [`docs/baselines.md`](../../../../docs/baselines.md), the formal reference; [`baselines.py`](baselines.py) | [`baselines.py`](../../../../examples/baselines.py) | [`test_baselines.py`](../../../../tests/test_baselines.py) |

See also, for a loss without a likelihood, the maximum mean discrepancy (MMD) between samples,
[Train against data with the MMD](../nn/README.md#train-against-data-with-the-mmd), and
[A discrete autoencoder with a Boltzmann machine prior](../nn/README.md#a-discrete-autoencoder-with-a-boltzmann-machine-prior).
