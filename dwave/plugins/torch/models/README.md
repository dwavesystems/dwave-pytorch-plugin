# Models: Boltzmann machines and baselines

`GraphRestrictedBoltzmannMachine` is a *Boltzmann machine*: a generative model of binary data whose
variables are the nodes of a graph you choose and whose pairwise interactions are its edges.
"Graph-restricted" means that the interactions are restricted to those edges: hidden units are
optional, and a restricted Boltzmann machine is one special case. The model is a `torch.nn.Module`,
so you train it in a PyTorch loop. Three *baselines*, simple models fitted in one call, show what a
trained model has learned beyond the means and the pairwise correlations of the data.

On this page:

- [Conventions](#conventions): spins, the signs of the energy, and where the biases live
- [Train a model on data](#train-a-model-on-data): the training loop and how to check its result
- [Hidden units](#hidden-units): latent variables, summed out in closed form or sampled
- [Fit without a sampler](#fit-without-a-sampler): pseudolikelihood, Bethe inverse, temperature fit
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
- **Temperature.** At *inverse temperature* $\beta$ the distribution is proportional to
  $e^{-\beta E(s)}$; the model is at 1. A sampler's `schedule` lists one $\beta$ per *sweep*, an
  update of every spin: `schedule=[1.0] * 100` is 100 sweeps at 1; the default is one sweep at 1.
- **Data.** Data and samples are tensors in the model's dtype (`torch.float32` by default) with
  entries of exactly `-1.0` or `+1.0`, one column per node in the order of `model.nodes`;
  [hidden units](#hidden-units) have no column in data. Bits become spins as `2.0 * bits - 1`.
- **Biases.** `model.linear` holds one bias per node, in the order of `model.nodes`, and
  `model.quadratic` one per edge, in the order of `model.edges`; no matrix is stored. The
  constructor takes `linear=` and `quadratic=` as mappings or as tensors in these orders. Without
  them the linear biases start at zero and the quadratic ones small and random.
- **The model comes first.** Every function that takes a model takes it as its first argument, and
  so does every sampler. Where a function also takes `linear=` and `quadratic=`, leave them out to
  use the model's own biases.

```python
import torch
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine

model = GraphRestrictedBoltzmannMachine(
    nodes=["a", "b", "c"], edges=[("a", "b"), ("b", "c")],
    linear={"a": 0.0, "b": 0.5, "c": 0.0}, quadratic={("a", "b"): -1.0, ("b", "c"): 0.3},
)
model.linear     # [0.0, 0.5, 0.0]: one bias per node, in the order of model.nodes
model.quadratic  # [-1.0, 0.3]: one bias per edge, in the order of model.edges

x = torch.tensor([[1.0, 1.0, -1.0]])  # one configuration: a = +1, b = +1, c = -1
model.energy(x)                       # [-0.8] = 0.5 * 1 - 1.0 * (1 * 1) + 0.3 * (1 * -1)
field = model.effective_field(x)      # [[-1.0, -0.8, 0.3]]
torch.sigmoid(-2 * field)             # [[0.88, 0.83, 0.35]]: P(spin = +1 | the other two)
```

The *effective field* of a spin is its linear bias plus the sum of $J_{ij} s_j$ over its neighbours
$j$; given all other spins, the spin is $+1$ with probability `sigmoid(-2 * field)`. Given `b = +1`,
node `a` is thus likely to be `+1` too, and node `c` likelier to be `-1`.

## Train a model on data

Training by maximum likelihood needs samples of the model at every gradient step, so the loop holds
a sampler next to the optimizer. The example fits a model on a 4-by-4 grid to data of a *teacher*, a
second model with known biases, so that the result can be checked. The graph is yours to choose:
that of a quantum processing unit (QPU) for a model meant to run on one, or the complete graph, on
which the [Bethe inverse](#fit-without-a-sampler) scores which pairs interact.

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
data = BlockSampler(teacher, num_chains=4000, schedule=[1.0] * 100, seed=0).sample()
data.shape, data.dtype  # (4000, 16), torch.float32; every entry is -1.0 or +1.0

model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
sampler = BlockSampler(model, num_chains=500, seed=1)  # default schedule: one sweep per call
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
for step in range(500):
    batch = data[torch.randint(len(data), (500,))]  # any size: it need not equal num_chains
    optimizer.zero_grad()
    model.quasi_objective(batch, sampler.sample()).backward()
    optimizer.step()

# The check. A new sampler starts from random spins, so it needs many sweeps, like the data's
samples = BlockSampler(model, num_chains=4000, schedule=[1.0] * 100, seed=2).sample()
mean_data, pair_data = model.sufficient_statistics(data)  # shapes (16,) and (24,)
mean_model, pair_model = model.sufficient_statistics(samples)
(mean_data - mean_model).abs().max()  # a few hundredths: the sampling noise of 4000 rows
(pair_data - pair_model).abs().max()  # likewise
torch.corrcoef(torch.stack([model.quadratic, teacher.quadratic]))[0, 1]  # above 0.99
```

Each call of `sampler.sample()` advances the sampler's 500 chains. The gradient of `quasi_objective`
estimates that of the negative log likelihood. It is a difference of statistics, data minus samples:
mean spins for the linear biases, mean products along the edges for the quadratic ones.
[Block-Gibbs sampling](../samplers/README.md#block-gibbs-sampling) explains the sampler.

![Two scatter plots with a dashed line y = x. Left: 40 statistics of fresh samples of the model against the same statistics of the data; the grey points from before training scatter around zero, and the blue points from after training lie on the line. Right: the 24 quadratic biases of the model against the teacher's; grey points scatter around zero, blue points lie on the line.](../../../../docs/media/models_training.png)

*Left: each of the 40 points is one statistic, the mean of a spin (16) or of the product of the two
spins of an edge (24), in samples of the model against the data. They are off the line `y = x`
before training (grey) and on it after (blue). Right: the same for the 24 quadratic biases, against
the teacher's. Drawn by [`examples/quickstart.py`](../../../../examples/quickstart.py).*

**Good to know**

- The value of the objective is not a likelihood and does not measure progress: compare statistics
  of the data with those of fresh samples ([`quasi_objective`](boltzmann_machine.py)).
- The chains persist between steps and lag behind the changing model, which biases the gradient:
  lower the learning rate or add sweeps per call (`schedule`)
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

visible = [f"v{i}" for i in range(12)]
hidden = [f"h{j}" for j in range(6)]
edges = [(v, h) for v in visible for h in hidden]  # no edge joins two hidden units
torch.manual_seed(0)
rbm = GraphRestrictedBoltzmannMachine(visible + hidden, edges, hidden_nodes=hidden)
sampler = BlockSampler(rbm, num_chains=500, seed=0)
optimizer = torch.optim.SGD(rbm.parameters(), lr=0.05)
for step in range(500):
    x = data[torch.randint(len(data), (500,), generator=generator)]  # (500, 12): visible only
    samples = sampler.sample()[:, rbm.visible_idx]  # (500, 12): the visible columns of all 18
    optimizer.zero_grad()
    rbm.quasi_objective(x, samples).backward()
    optimizer.step()

def distance(spins):
    """Mean share of the spins of a row that differ from the nearest pattern."""
    return (spins[:, None, :] != patterns).float().mean(-1).min(-1).values.mean()

fresh = BlockSampler(rbm, num_chains=2000, schedule=[1.0] * 200, seed=1).sample()  # (2000, 18)
distance(fresh[:, rbm.visible_idx])  # 0.10: the samples are noisy copies of the patterns
distance(data)                       # 0.10 as well
random_spins = 2.0 * torch.randint(0, 2, (2000, 12), generator=generator) - 1
distance(random_spins)               # 0.36
```

![Three pictures of spins, 12 visible units wide. Left: the four patterns. Middle: 12 rows of the data for each pattern. Right: 12 fresh samples of the model for each pattern. In the middle and right pictures every row is its pattern with at most a few spins flipped.](../../../../docs/media/models_hidden_units.png)

*Middle and right: for each pattern on the left, the first 12 rows, in the order drawn, of the data
and of the model's samples that lie nearest to it. All are noisy copies: 58 and 59 of 576 spins are
flipped. Of all 2000 samples the patterns hold shares of 0.20 to 0.37 (data: 0.23 to 0.27). Drawn by
[`examples/restricted_boltzmann_machine.py`](../../../../examples/restricted_boltzmann_machine.py).*

The code below continues with these names. The *free energy* of an observation is its energy with
the hidden units summed out: the lower it is, the likelier the observation.

```python
rbm.free_energy(patterns).mean()      # about -17
rbm.free_energy(random_spins).mean()  # about -8: a random row is far less likely than a pattern

# What the hidden units encode. pad_visible marks them as unknown (nan) beside each row, and
# conditional_expectation replaces every unknown by its expected spin given the row
codes = rbm.conditional_expectation(rbm.pad_visible(patterns))[:, rbm.hidden_idx]  # (4, 6)
codes.sign()  # four different rows of signs: the hidden units tell the patterns apart

# Hidden units that share an edge cannot be summed out: the sampler fills them in instead
connected = GraphRestrictedBoltzmannMachine(
    visible + hidden, edges + [("h0", "h1")], hidden_nodes=hidden
)
sampler = BlockSampler(connected, num_chains=500, schedule=[1.0] * 5, seed=0)
completed = sampler.complete(x)  # (500, 1, 18): each row of x with 1 sample of its hidden spins
connected.quasi_objective(completed, sampler.sample()).backward()  # whole rows on both sides
```

**Good to know**

- When hidden units share an edge, `model.connected_hidden` is `True`: `free_energy` then raises
  `ValueError`, and so does `quasi_objective` when it is given rows of visible spins only
  ([`free_energy`](boltzmann_machine.py)).
- `sampler.complete(x)` takes any number of rows and leaves the sampler's chains alone: for each row
  it runs the `schedule` from random hidden spins, so give it several sweeps. Its middle axis counts
  samples per row (`num_samples=`, by default 1), and the data's part of the gradient is then an
  estimate too ([`quasi_objective`](boltzmann_machine.py)).
- The free energy lacks the partition function: for a log likelihood, estimate it as in
  [The partition function and the log likelihood](../samplers/README.md#the-partition-function-and-the-log-likelihood).

## Fit without a sampler

A model without hidden units can be fitted from the data alone. *Maximum pseudolikelihood* fits the
distribution of each spin given all the others. Prefer it to the training loop for such a model: it
is convex and deterministic and needs no chains, at some loss of statistical efficiency. The *Bethe
inverse* is faster and approximate: it reads the biases off the means and covariances of the data. A
third fit holds the biases fixed and estimates the inverse temperature of samples.

```python
import networkx as nx
import torch
from dwave.plugins.torch.bethe import fit_bethe
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.pseudolikelihood import fit_inverse_temperature
from dwave.plugins.torch.pseudolikelihood import negative_log_pseudolikelihood
from dwave.plugins.torch.samplers import BlockSampler

generator = torch.Generator().manual_seed(0)
graph = nx.grid_2d_graph(4, 4)
h = 0.3 * torch.randn(16, generator=generator)
J = 0.5 * torch.randn(24, generator=generator)
truth = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges, linear=h, quadratic=J)
# Stand-in for your data: 20000 samples of this model with known biases, and 5000 held out
data = BlockSampler(truth, num_chains=20000, schedule=[1.0] * 100, seed=0).sample()
held_out = BlockSampler(truth, num_chains=5000, schedule=[1.0] * 100, seed=1).sample()

# 1. Maximum pseudolikelihood: every bias, written into the model
model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
fit = model.fit_pseudolikelihood(data)           # with diagnostics: fit.converged is True
(model.quadratic - truth.quadratic).abs().max()  # about 0.02: the noise of 20000 rows

# 2. The Bethe inverse: every bias in closed form, from means and covariances
bethe = fit_bethe(model, data)                   # returns the estimate; model is unchanged
(bethe.quadratic - truth.quadratic).abs().max()  # about 0.02 on this weakly coupled model
bethe.capped.any()                               # False: no edge is flagged as unsolved (below)

# Score both estimates on held-out data, in nats (natural-log units) per row; smaller is better
negative_log_pseudolikelihood(model, held_out)   # about 6.71, and the same for the Bethe inverse
negative_log_pseudolikelihood(model, held_out, linear=bethe.linear, quadratic=bethe.quadratic)

# 3. The inverse temperature of samples, for given biases: here samples drawn at 2
cold = BlockSampler(truth, num_chains=5000, schedule=[2.0] * 200, seed=2).sample()
estimate = fit_inverse_temperature(truth, cold)
estimate.beta, estimate.beta_stderr              # close to 2, with a standard error near 0.02
truth.estimate_beta(cold)                        # the same estimate alone, as a float
```

![Two scatter plots of estimated against true quadratic biases with a dashed line y = x. Left: both estimates of all 24 edges lie on the line. Right, for biases three times as strong: the estimates by maximum pseudolikelihood stay close to the line, several estimates by the Bethe inverse leave it, and two ringed points labelled capped lie far from it, near 2.8 and -2.8.](../../../../docs/media/models_sampler_free_fits.png)

*Left: both estimates lie on the line `y = x`. Right: the same fits for a model with three times the
quadratic biases. Maximum pseudolikelihood stays within 0.13 of the line; the Bethe inverse is off
by up to 0.39, and its two ringed estimates sit at the limit that its smoothing sets, 2.77 and
-2.75. Drawn by [`examples/pseudolikelihood.py`](../../../../examples/pseudolikelihood.py).*

**Good to know**

- Maximum pseudolikelihood refuses data in which a spin, or the product of the two spins of an edge,
  never changes: pass a penalty, `l1=` or `l2=` ([`fit_pseudolikelihood`](../pseudolikelihood.py)).
- With loops in the graph the Bethe inverse is approximate, and it needs clearly more rows than
  nodes. An edge whose equation has no solution is flagged in `bethe.capped` and gets the strongest
  bias that the smoothing allows: a limit, not an estimate ([`bethe.py`](../bethe.py)).
- Samples that follow the model at no temperature, such as those of a QPU, still get a number, an
  *effective* inverse temperature: a value of 1 does not show that they follow the model
  ([`fit_inverse_temperature`](../pseudolikelihood.py)).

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
    baseline.fit(data)                          # an (N, 12) tensor of -1 and +1
    samples = baseline.sample(4000, generator=generator)  # (4000, 12), float32
    gap_mean = (samples.mean(0) - data.mean(0)).abs().max()
    gap_pair = (torch.corrcoef(samples.T) - torch.corrcoef(data.T)).abs().max()
    print(f"{name:13s} {gap_mean:.2f}  {gap_pair:.2f}  {distance(samples):.2f}")
# Largest gap to the data of a mean spin and of a pairwise correlation; distance to a pattern
# uniform       0.83  0.63  0.36
# bernoulli     0.04  0.63  0.22
# dichotomized  0.02  0.06  0.12
gaussian = baseline  # the dichotomized Gaussian, the only baseline that records its fit
# How far it had to shift one of its correlations to make its pairwise fits agree with each other
gaussian.fit_info["projection_max_change"]  # 0.04: small beside the data's correlations, up to 0.63
```

![Three matrices of the pairwise correlations of 12 spins with one colour bar from -1 to 1. Left, the data: a pattern of positive and negative correlations among nine of the spins. Middle, independent spins: only the diagonal is left. Right, the dichotomized Gaussian: the same pattern as the data.](../../../../docs/media/models_baselines.png)

*Pairwise correlations of the 12 spins. Draws of independent spins at the data's means (middle) keep
none of the correlations in the data (left); draws of the dichotomized Gaussian (right) keep them.
Spins 0, 1 and 10 have the same value in all four patterns and so correlate with nothing: the blank
rows and columns. Drawn by [`examples/baselines.py`](../../../../examples/baselines.py).*

The restricted Boltzmann machine's samples lie at 0.10 from the nearest pattern, like the data.
Measured from random spins (0.36), it seems to have learned nearly everything; measured from the
dichotomized Gaussian (0.12), it has added little to means and pairwise correlations.

**Good to know**

- Fit the baselines on the data the model was trained on, and score their draws like its own:
  [Score samples against held-out data](../evaluation/README.md#score-samples-against-held-out-data).
- A dichotomized Gaussian cannot always match every pair, and can fall short without a warning: read
  `fit_info` ([Diagnostics](../../../../docs/baselines.md#diagnostics-fit_info)).
- A baseline gives samples, not probabilities; to save one, keep `fit_info` beside its
  `state_dict()` ([Saving and loading](../../../../docs/baselines.md#saving-and-loading)).

## Reference

The docstrings state what each call computes, under which conditions and with which errors; the API
reference is built from them. Each example is the long form of one section of this page; with
`--outdir docs/media` it also draws that section's figure, which needs `matplotlib`.

| Topic | Exact statements in | Example | Tests |
|---|---|---|---|
| The model: energy and signs, initial biases, hidden units, checkpoints | `GraphRestrictedBoltzmannMachine` in [`boltzmann_machine.py`](boltzmann_machine.py) | [`quickstart.py`](../../../../examples/quickstart.py) | [`test_boltzmann_machine.py`](../../../../tests/test_boltzmann_machine.py) |
| The objective and what its gradient estimates; the free energy; conditional expectations | `quasi_objective`, `free_energy`, `pad_visible` and `conditional_expectation` in [`boltzmann_machine.py`](boltzmann_machine.py) | [`quickstart.py`](../../../../examples/quickstart.py), [`restricted_boltzmann_machine.py`](../../../../examples/restricted_boltzmann_machine.py) | [`test_boltzmann_machine.py`](../../../../tests/test_boltzmann_machine.py) |
| Nodes and edges, energies, effective fields, batches of models, biases that are left out | `GraphIndex`, the base class of the model, in [`graph.py`](../graph.py) | all four | [`test_graph.py`](../../../../tests/test_graph.py) |
| Maximum pseudolikelihood: objective, convexity, consistency, penalties, degenerate data | the module docstring, `fit_pseudolikelihood` and `negative_log_pseudolikelihood` in [`pseudolikelihood.py`](../pseudolikelihood.py) | [`pseudolikelihood.py`](../../../../examples/pseudolikelihood.py) | [`test_pseudolikelihood.py`](../../../../tests/test_pseudolikelihood.py) |
| The temperature fit: estimator, standard error, infinite estimates, effective temperature | `fit_inverse_temperature`, which adds a standard error, in [`pseudolikelihood.py`](../pseudolikelihood.py); `estimate_beta`, the estimate alone, in [`boltzmann_machine.py`](boltzmann_machine.py) | [`pseudolikelihood.py`](../../../../examples/pseudolikelihood.py) | [`test_pseudolikelihood.py`](../../../../tests/test_pseudolikelihood.py) |
| The Bethe inverse: its three steps, trees and loops, capped edges, smoothing | the module docstring, `fit_bethe`, `bethe_inverse` and `BetheFit` in [`bethe.py`](../bethe.py) | [`pseudolikelihood.py`](../../../../examples/pseudolikelihood.py) | [`test_bethe.py`](../../../../tests/test_bethe.py) |
| The baselines: contract, diagnostics and warnings, the method with its proofs, limitations | [`docs/baselines.md`](../../../../docs/baselines.md), the formal reference; [`baselines.py`](baselines.py) | [`baselines.py`](../../../../examples/baselines.py) | [`test_baselines.py`](../../../../tests/test_baselines.py) |

See also, for a loss without a likelihood, the maximum mean discrepancy (MMD) between samples,
[Train against data with the MMD](../nn/README.md#train-against-data-with-the-mmd), and
[A discrete autoencoder with a Boltzmann machine prior](../nn/README.md#a-discrete-autoencoder-with-a-boltzmann-machine-prior).
