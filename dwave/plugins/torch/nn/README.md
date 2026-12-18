# Layers and losses: a Boltzmann machine inside a network

A Boltzmann machine is a generative model of binary data: every variable is a *spin* with the
values `-1` and `+1`, so its samples are discrete. Autograd therefore finds no path from a number
computed from samples back to the parameters that produced them. `dwave.plugins.torch.nn`
supplies that path in two ways: `expectation` and the `Ising` layer attach an estimated gradient
to a statistic of samples, and `gumbel_spins` and `straight_through_spins` pass a gradient through
spins that a network produces. Reach for the module when a loss is computed from samples, when a
network produces a model's parameters, or when an autoencoder encodes its data into spins.

On this page:

- [Gradients of sample statistics](#gradients-of-sample-statistics): differentiate a statistic of
  samples with `expectation`
- [The Ising layer](#the-ising-layer): let a network produce the parameters
- [Train against data with the MMD](#train-against-data-with-the-mmd): fit a model to data without
  a likelihood, by the maximum mean discrepancy (MMD), a distance between two distributions whose
  square is estimated from samples of each
- [A discrete autoencoder with a Boltzmann machine prior](#a-discrete-autoencoder-with-a-boltzmann-machine-prior): spins behind an encoder
- [Reference](#reference): where the exact statements are

The model is a `GraphRestrictedBoltzmannMachine`: *graph-restricted* means that its interactions
are restricted to the edges of a graph you choose, not that it is a restricted Boltzmann machine.
Its parameters are the *biases*, one linear bias $h_i$ per node and one quadratic bias $J_{ij}$
per edge. A configuration $s$ has the energy $E(s) = \sum_i h_i s_i + \sum_{(i,j)} J_{ij} s_i s_j$
and a probability proportional to $e^{-E(s)}$. Mind the sign: a positive linear bias makes `-1`
the likelier value of its spin ([Conventions](../models/README.md#conventions)).

Samples come from a `BlockSampler`, which runs one Markov chain per row and keeps the chains:
every call of `sample()` continues them. A call takes `sweeps` *sweeps*, updates of all spins:
`sample(sweeps=50)` makes 50. The sampler has an inverse temperature `beta`: a sweep at $\beta$
targets $e^{-\beta E(s)}$, and the default, 1, is the model itself. Every gradient on this page
assumes chains that ran long enough to follow the biases they were given. The test is to sample
again with several times the sweeps: if a statistic of the samples moves by more than its noise,
the chains were too short ([Block-Gibbs sampling](../samplers/README.md#block-gibbs-sampling)).
A falling loss is no such test ([The Ising layer](#the-ising-layer)). The code is seeded, and
its comments state what one run on a CPU gave. On another machine, expect at most small
differences, except in the autoencoder section: its training amplifies rounding, so the digits
of its comments change.

## Gradients of sample statistics

The function `expectation(model, spins, statistic)` returns `statistic(spins)` and attaches a
gradient with respect to the model's biases. Here `spins` are samples of the model. The gradient
estimates the gradient of the statistic's *expected value* under the model, from the samples and
their energies alone. It is correct on average for the statistic and for linear functions of it;
a nonlinear loss adds a systematic error (second note below). A *statistic* is any callable, a
module or a plain function, that treats its samples as a set. It maps spins of shape
`(*batch, M, n_nodes)` to values of shape `(*batch, D)`: `M` samples and `D` values for each
model of a batch of models, with `*batch` empty for a single model. `M` is a sampler's
`num_chains`, or the `num_samples` of `sample_biases` in the next section. The package provides
two statistics, `Mean` and `SquaredMMD`; with `Mean()`, the statistic is the mean of every spin.

```python
import networkx as nx
import torch
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.nn import Mean
from dwave.plugins.torch.nn.functional import expectation
from dwave.plugins.torch.samplers import BlockSampler

torch.manual_seed(0)
graph = nx.grid_2d_graph(3, 3)  # 9 nodes and 12 edges
model = GraphRestrictedBoltzmannMachine(
    graph.nodes, graph.edges, linear=0.3 * torch.randn(9), quadratic=0.5 * torch.randn(12)
).double()  # float64, so that the last line holds to rounding
# 20,000 samples: one chain per row, each run for 50 sweeps from random spins
spins = BlockSampler(model, num_chains=20000, seed=0).sample(sweeps=50)

mean = expectation(model, spins, Mean())  # shape (9,): the sample mean of every spin
mean[0].backward()                        # differentiate the mean of spin 0
model.linear.grad     # shape (9,): estimates of -Cov(s_0, s_k), one per node k
model.quadratic.grad  # shape (12,): estimates of -Cov(s_0, s_i * s_j), one per edge (i, j)
torch.allclose(model.linear.grad, -torch.cov(spins.T)[0])  # True
```

The last line shows what the estimate is for `Mean()`: exactly minus the sample covariance of
spin 0 with every spin. The figure repeats the step for each of the nine means and compares the
9 × 21 = 189 derivatives with their exact values, which the 512 configurations of 9 spins allow.
The 81 derivatives with respect to linear biases form a symmetric matrix, so 153 of the 189 are
distinct.

![Two scatter plots of the derivative that expectation attaches against the exact derivative: one for the 81 derivatives of a mean spin with respect to a linear bias, of which 36 pairs coincide by symmetry, one for the 108 with respect to a quadratic bias. All points lie on the dashed line y = x.](../../../../docs/media/nn_expectation_gradient.png)

*Each point is the derivative of one mean spin with respect to one bias: the estimate from 20,000
samples against the exact value. The largest difference, about 0.013, is of the size of the
sampling noise. Drawn by [`examples/expectation.py`](../../../../examples/expectation.py).*

**Good to know**

- The estimate is correct on average (*unbiased*, in the docstrings) only for independent samples
  of the model at the given biases; the 50 sweeps suffice here ([`expectation`](functional.py)).
- That holds for the statistic and for linear functions of it, such as `mean[0]`. A nonlinear
  loss of the output, such as a squared error, is different. Its attached gradient estimates the
  gradient of the loss at the expected value of the statistic, not of the expected value of the
  loss. It carries a systematic error that shrinks as `1 / M` ([`expectation`](functional.py)).

## The Ising layer

The `Ising` layer attaches the same estimated gradient as `expectation` when the biases are not
parameters of a model but the output of a network, one set of biases per input. Its name is the
physics term for a model of spins with linear and quadratic biases, the *Ising model*. The layer
holds no biases: a sampler bound to it draws samples for the biases it is given, and the layer
returns their statistic, by default the mean spins. The example trains a linear network for 200
steps, so that each of four inputs produces 21 biases whose mean spins approach a target.

```python
import networkx as nx
import torch
from dwave.plugins.torch.nn import Ising
from dwave.plugins.torch.pseudolikelihood import fit_inverse_temperature
from dwave.plugins.torch.samplers import BlockSampler

torch.manual_seed(0)
graph = nx.grid_2d_graph(3, 3)  # 9 nodes and 12 edges
ising = Ising(graph.nodes, graph.edges)  # default statistic: Mean()
sampler = BlockSampler(ising, seed=0)
network = torch.nn.Linear(4, ising.n_nodes + ising.n_edges)
inputs = torch.eye(4)
targets = 0.8 * (2.0 * torch.randint(0, 2, (4, 9)) - 1)  # a target for every mean spin
optimizer = torch.optim.Adam(network.parameters(), lr=0.05)
losses = []
for step in range(200):
    # The network's 21 outputs per input: a linear bias per node, then a quadratic bias per edge
    linear, quadratic = network(inputs).split([ising.n_nodes, ising.n_edges], dim=-1)
    # 300 samples per input: each a new chain that starts from random spins and makes 30 sweeps
    # at inverse temperature 1
    spins = sampler.sample_biases(linear, quadratic, num_samples=300, sweeps=30)  # (4, 300, 9)
    means = ising(linear, quadratic, spins)                                       # (4, 9)
    loss = (means - targets).square().mean()
    optimizer.zero_grad()
    loss.backward()  # through the layer into the network
    optimizer.step()
    losses.append(loss.item())
losses[0], losses[-1]  # the loss falls from about 0.66 to below 0.01

# A check of the chains: the inverse temperature of the last samples under the biases that they
# were drawn from, one estimate per input. Chains that have settled read near 1
fit = fit_inverse_temperature(ising, spins, linear=linear.detach(), quadratic=quadratic.detach())
fit.beta            # 0.98 to 1.08 for the four inputs
fit.standard_error  # about 0.04 each
```

![Three matrices of mean spins, one row per input and one column per spin, on a colour scale from blue at -1 to red at +1. At step 1 the values are pale and of both signs; at step 200 they show the same pattern of blue and red cells as the targets.](../../../../docs/media/nn_ising_layer.png)

*The mean spins that the layer returns for the four inputs at the first and at the last of the
200 training steps, beside the targets. At the last step the means of the 300 samples are within
0.09 of the targets, and the exact mean spins of the four models, from their 512 configurations,
within 0.07. Drawn by [`examples/expectation.py`](../../../../examples/expectation.py).*

**Good to know**

- A sampler bound to an `Ising` layer has no model: `sampler.sample()` raises `TypeError`, so call
  `sample_biases(linear, quadratic, num_samples=M, sweeps=S)`. A `DimodSampler`, which wraps a
  quantum processing unit (QPU) or another sampler of D-Wave's `dimod` library, takes neither
  keyword: its samples per model are the reads of that sampler, set by its `num_reads`
  ([`Ising`](modules/ising.py)).
- A falling loss does not show that the chains are long enough. With `sweeps=10` the loss falls
  as far, yet the exact mean spins of the trained models miss their targets by up to 0.20. The
  fitted inverse temperature misses this too: it reads 0.92 to 1.02. It detects only a much
  shorter run: 0.24 to 0.69 with `sweeps=3`. Sampling the trained models again with ten times
  the sweeps, 3000 samples each time, detects both short runs: their mean spins move by up to
  0.19 and 0.41. With `sweeps=30` they move by up to 0.04, and two such sets at equal sweeps
  already differ by up to 0.03: sampling noise
  ([`examples/expectation.py`](../../../../examples/expectation.py)).
- With a QPU as the sampler, account for the device's inverse temperature first, or it scales
  every gradient of the layer
  ([A QPU or any dimod sampler](../samplers/README.md#a-qpu-or-any-dimod-sampler)).

## Train against data with the MMD

The *maximum mean discrepancy* (MMD) is a distance between two distributions. Its square is
estimated from a set of samples of each. It is built from a *kernel*, a function that scores how
alike two configurations are. The estimate is correct on average, so a single estimate scatters
around the squared MMD and can be negative: around zero when both sets come from one
distribution. Minimizing it through `expectation` fits a model to data without a likelihood; the
route with one is
[Train a model on data](../models/README.md#train-a-model-on-data). The statistic `SquaredMMD()`
takes the data as a further argument of `expectation` and returns `n_nodes + 1` estimates, one
per kernel. Entry `k` sees *interaction order* `k` alone: it estimates the squared difference
between the mean of a product of `k` spins under the model and under the data, averaged over all
such products. Entry 0, the *headline*, is a weighted sum of the other entries when every value
is `-1` or `+1`. Its weights fall with the order: 0.38, 0.25, 0.10 and 0.02 for orders 1 to 4 of
9 spins. Its kernel is $e^{-d / \sqrt{n}}$ for two configurations of $n$ spins that differ in $d$
of them: a Gaussian kernel, because their squared Euclidean distance is $4d$.

Data are rows of spins: a floating-point tensor of `-1.0` and `+1.0` with one column per node, as
listed in `model.nodes`. Bits become spins as `2 * bits - 1`. Passed as they are, they raise a
`ValueError`: every call of this page that takes spins refuses a tensor of only 0s and 1s with
both present. The example trains a *student* on samples of a *teacher* model and compares its
new samples with held-out data. The student starts as every model built without biases does:
with linear biases of zero and small random quadratic biases.

```python
import networkx as nx
import torch
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.nn import Ising, SquaredMMD
from dwave.plugins.torch.nn.functional import expectation, maximum_mean_discrepancy_loss
from dwave.plugins.torch.samplers import BlockSampler

torch.manual_seed(0)
graph = nx.grid_2d_graph(3, 3)  # 9 nodes and 12 edges
# Stand-in for your data, rows of spins: samples of a teacher model with random biases
teacher = GraphRestrictedBoltzmannMachine(
    graph.nodes, graph.edges, linear=0.3 * torch.randn(9), quadratic=0.5 * torch.randn(12)
)
data = BlockSampler(teacher, num_chains=5000, seed=0).sample(sweeps=100)
train, held_out = data[:4000], data[4000:]

student = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
# 200 chains, kept between the training steps and advanced by 10 sweeps at every step
sampler = BlockSampler(student, num_chains=200, seed=1)
optimizer = torch.optim.Adam(student.parameters(), lr=0.02)

def distance(seed):
    """Squared MMD between 1000 new samples of the student and the held-out data."""
    new = BlockSampler(student, num_chains=1000, seed=seed).sample(sweeps=100)
    return maximum_mean_discrepancy_loss(new, held_out)  # (10,): headline, then orders 1 to 9

seeds = range(2, 12)  # ten repeats of the check, each with other samples of the student
before = torch.stack([distance(seed) for seed in seeds])  # (10, 10): one row per repeat
for step in range(300):
    reference = train[torch.randint(len(train), (200,))]  # 200 rows of data
    samples = sampler.sample(sweeps=10)
    loss = expectation(student, samples, SquaredMMD(), reference)  # shape (10,)
    optimizer.zero_grad()
    loss[0].backward()  # train on the headline
    optimizer.step()
after = torch.stack([distance(seed) for seed in seeds])
before[:, 0].min(), before[:, 0].max()  # the headline before training: 0.046 to 0.054
after[:, 0].min(), after[:, 0].max()    # after training: -0.0006 to 0.0005
```

The check calls `maximum_mean_discrepancy_loss(spins, reference)`: the estimates of `SquaredMMD`
for two sets of rows, each a matrix of shape `(rows, n_nodes)`. Its gradient reaches both sets,
and through them a network that produced one, as in the last code of the next section. It has
two options. `alpha` holds one weight per order: entry 0 is then the sum of the order entries
with these weights, in place of the Gaussian headline. `block_size` cuts both sets into blocks
of that many rows and averages the estimates of the blocks, which bounds the memory.
`MaximumMeanDiscrepancyLoss` is the same function as a `torch.nn.Module`.

![Dot plot of the squared MMD between new samples of the student and the held-out data under ten kernels, the headline and the interaction orders 1 to 9, with ten repeats each before and after training. Before training the dots stand well above zero at the headline and at orders 1 to 4; after training they lie along the zero line at every kernel.](../../../../docs/media/nn_mmd_training.png)

*The squared maximum mean discrepancy (MMD) between 1000 new samples of the student and the
held-out data, under every kernel. Each dot is one of the ten repeats of the code above, so the
spread is the sampling noise of the student's samples alone. Training on the headline moved it
from about 0.05 to within 0.001 of zero in every repeat. Drawn by
[`examples/expectation.py`](../../../../examples/expectation.py).*

The statistic also goes into the `Ising` layer, for biases that a network produces. The data are
passed after the spins: one set of rows for all models, as here, or one set per model, of shape
`(*batch, rows, n_nodes)`. This code continues with the names above.

```python
layer = Ising(graph.nodes, graph.edges, statistic=SquaredMMD())
linear = torch.zeros(4, 9, requires_grad=True)      # stand-ins for a network's output:
quadratic = torch.zeros(4, 12, requires_grad=True)  # the biases of four models
layer_sampler = BlockSampler(layer, seed=3)
spins = layer_sampler.sample_biases(linear, quadratic, num_samples=200, sweeps=30)  # (4, 200, 9)
values = layer(linear, quadratic, spins, train[:200])  # (4, 10): the ten entries of each model
values[:, 0].sum().backward()                          # the headlines; reaches both biases
```

**Good to know**

- Every entry is correct on average, so it scatters around the distance that it estimates and
  can be negative. An `Evaluator`, the package's scorer of samples against held-out data, adds a
  standard error to such a check
  ([Score samples against held-out data](../evaluation/README.md#score-samples-against-held-out-data),
  [Read a result order by order](../evaluation/README.md#read-a-result-order-by-order)).
- The training chains are kept between the steps, so they lag behind a model that changes at
  every step. Here 10 sweeps per step are enough, and the test is again more sweeps: a larger
  `sweeps` ([`expectation`](functional.py)).

## A discrete autoencoder with a Boltzmann machine prior

A discrete autoencoder encodes every row of its input into spins and decodes the spins again.
Its *prior* is the distribution over the spins that the encoder's output is pulled toward: here a
Boltzmann machine, trained together with the encoder. In this section `spins` are the encoder's
output, and the samples of the prior are called `samples`. Training needs spins that do not cut
the gradient, and a loss that pulls the encoder's distribution over the spins and the prior
together:

- `gumbel_spins(logits)` draws spins at random, `+1` with probability `sigmoid(logit)`: exact
  spins in the forward pass, and in the backward pass the gradient of a smooth relaxation (the
  Gumbel-softmax at the temperature `tau`, by default 1/7), not of the discrete draw. It adds a
  dimension after the first: `num_samples` draws per row of logits, by default one.
- `pseudo_kl_divergence_loss(prior, spins=..., logits=..., samples=...)` takes the encoder's
  spins and logits and samples of the prior, each by its name. Its gradient estimates that of
  the Kullback-Leibler (KL) divergence between the encoder's distribution over the spins and the
  prior, for the encoder and for the prior.

The example trains such an autoencoder on rows of 12 bits: noisy copies of four patterns, each
bit flipped with probability 0.1. Its reconstruction error is the binary cross-entropy in nats
per bit. Two landmarks: `ln 2`, or 0.69, for a decoder that knows nothing, and 0.33, the entropy
of the flips, for a decoder that knows the pattern of every row but not its flipped bits. The
second is no floor: 16 spins could carry the flips as well.

```python
import networkx as nx
import torch
import torch.nn.functional as F
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.nn.functional import gumbel_spins, pseudo_kl_divergence_loss
from dwave.plugins.torch.samplers import BlockSampler

torch.manual_seed(0)  # for the weights of the networks and the noise of gumbel_spins
# One generator for the bits and the control's random spins; the networks draw from another
generator = torch.Generator().manual_seed(0)
patterns = torch.randint(0, 2, (4, 12), generator=generator).float()

def sample_bits(n=64):
    """Rows of bits: one of the four patterns each, every bit flipped with probability 0.1."""
    which = torch.randint(0, 4, (n,), generator=generator)
    flips = (torch.rand(n, 12, generator=generator) < 0.1).float()
    return (patterns[which] + flips) % 2

grid = nx.grid_2d_graph(4, 4)
# 16 latent spins. Built without biases, the prior starts with small random quadratic biases
prior = GraphRestrictedBoltzmannMachine(grid.nodes, grid.edges)
# 64 chains, kept between the training steps and advanced by one sweep at every step
sampler = BlockSampler(prior, num_chains=64, seed=0)
encoder = torch.nn.Sequential(torch.nn.Linear(12, 32), torch.nn.ReLU(), torch.nn.Linear(32, 16))
decoder = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 12))
parameters = [*encoder.parameters(), *decoder.parameters(), *prior.parameters()]
optimizer = torch.optim.Adam(parameters, lr=0.01)
errors = []
for step in range(300):
    bits = sample_bits()
    logits = encoder(bits)        # (64, 16): one logit per latent spin, that is, per node
    spins = gumbel_spins(logits)  # (64, 1, 16), exactly -1.0 or +1.0: one draw per row of bits
    reconstruction = F.binary_cross_entropy_with_logits(decoder(spins), bits.unsqueeze(1))
    samples = sampler.sample(sweeps=1)
    kl = pseudo_kl_divergence_loss(prior, spins=spins, logits=logits, samples=samples)
    loss = reconstruction + 0.1 * kl  # 0.1 weighs the pull to the prior against reconstruction
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    errors.append(reconstruction.item())
errors[0], sum(errors[-50:]) / 50  # about 0.71 at the start, 0.41 over the last 50 steps
```

Has the prior moved to the spins that the encoder produces? This code continues with the names
above. One check compares 1024 samples of the prior with 1024 of the encoder's spins by entry 0
of their squared MMD, the headline of the
[previous section](#train-against-data-with-the-mmd), with uniformly random spins as the
control. A single check is noisy, so the code repeats it eleven times.

```python
from dwave.plugins.torch.nn.functional import maximum_mean_discrepancy_loss, straight_through_spins

def check(seed):
    """The headline from the encoder's spins to samples of the prior, and to random spins."""
    # 16 times 64 of the encoder's spins for new bits; squeeze(1) drops the dimension of the draws
    encoded = torch.cat([gumbel_spins(encoder(sample_bits())).squeeze(1) for _ in range(16)])
    from_prior = BlockSampler(prior, num_chains=1024, seed=seed).sample(sweeps=100)
    random_spins = 2.0 * torch.randint(0, 2, (1024, 16), generator=generator) - 1
    to_prior = maximum_mean_discrepancy_loss(from_prior, encoded)[0].item()
    to_control = maximum_mean_discrepancy_loss(random_spins, encoded)[0].item()
    return to_prior, to_control

with torch.no_grad():  # eleven repeats: new bits, new samples of the prior, new random spins
    to_prior, to_control = zip(*[check(seed) for seed in range(1, 12)])
min(to_prior), max(to_prior)             # samples of the prior: 0.0004 to 0.0019
min(to_control), max(to_control)         # random spins, the control: 0.017 to 0.021
sorted(to_prior)[5], sorted(to_control)[5]  # the medians: 0.00097 and 0.0182
```

Samples of the trained prior are far closer to the encoder's spins than random spins are. The
smallest repeat of the control is 9 times the largest of the prior, and the medians are 19 times
apart. Close is not equal: two sets of the encoder's own spins score between -0.0004 and 0.0005
in the script named under the figure, less than the prior's median. With `sample(sweeps=10)` in
the training loop, ten sweeps per step, the two ranges become 0.0003 to 0.0014 and 0.024 to
0.029: other digits, the same verdict. All of these numbers move with rounding, which 300
training steps amplify. Expect other digits from another version of PyTorch, and the control
still several times above the prior.

![Two line charts over 300 training steps. Left: the reconstruction error starts at 0.71, just above a dashed line at 0.69 for a decoder that knows nothing, and falls most of the way to a dashed line at 0.33 for a decoder that knows the pattern but not its flips. Right: the squared MMD from the encoder's spins to samples of the prior starts at 0.005, falls to the zero line by step 25 and then stays below 0.003, while the squared MMD to uniformly random spins rises to about 0.02. At step 300, two short vertical bars show the ranges of eleven repeats.](../../../../docs/media/nn_autoencoder.png)

*Left: the reconstruction error of every training step, with the two landmarks of the text.
Right: one check for each copy of the autoencoder and its prior that the script kept every 25
steps. The bars at step 300 span the smallest to the largest of the eleven repeats for the
trained pair: a range, not a standard error. The encoder's spins move away from uniformly random
spins, to about 0.02. The prior's samples start 0.005 from the encoder's spins, reach them by
step 25 and then stay within 0.003. Drawn by
[`examples/discrete_variational_autoencoder.py`](../../../../examples/discrete_variational_autoencoder.py).*

The deterministic route replaces `gumbel_spins` by `straight_through_spins` after a squashing
function such as `torch.tanh`: the sign of its argument in the forward pass, the unchanged
gradient in the backward pass. Such an encoder has no distribution over the spins, so the
pseudo-KL divergence, which needs one, does not apply. The squared MMD between the encoder's
spins and samples of the prior takes its place. Used as below it trains the encoder only,
because samples carry no gradient; `expectation(prior, samples, SquaredMMD(), spins)` reaches
the prior as well, with the encoder's spins in the place of the data. This code continues with
the names above.

```python
optimizer.zero_grad()
spins = straight_through_spins(torch.tanh(encoder(sample_bits())))  # (64, 16), exactly -1 or +1
samples = sampler.sample(sweeps=1)
loss = maximum_mean_discrepancy_loss(spins, samples)[0]  # the headline to the prior
loss.backward()  # reaches the encoder only
```

**Good to know**

- The value of `pseudo_kl_divergence_loss` is not the KL divergence and can be negative: do not
  read it as progress, compare samples instead ([`pseudo_kl_divergence_loss`](functional.py)).
- On *soft* spins, values inside `(-1, 1)` such as a `tanh` output, only the headline and orders
  1 and 2 are still distances, and the rest can turn negative: round with `straight_through_spins`
  ([the loss on soft spins](../../../../docs/evaluation.md#m10-the-loss-at-real-distances)).

## Reference

The docstrings state what each function computes, with its shapes, errors and conditions; the API
reference is built from them. [`docs/evaluation.md`](../../../../docs/evaluation.md) defines the
kernels behind every MMD and proves the statements about the losses and the gradients.

| Topic | Exact statements in | Tests |
|---|---|---|
| The gradient of `expectation`: when it is correct on average, and what a loss of the output aims at | `expectation` in [`functional.py`](functional.py); [the proof](../../../../docs/evaluation.md#m12-the-leave-one-out-gradient) | [`test_ising.py`](../../../../tests/test_ising.py), exactly, by enumeration |
| The statistics, and the cost of your own | `Mean` and `SquaredMMD` in [`modules/statistics.py`](modules/statistics.py); `leave_one_out` in [`functional.py`](functional.py) | [`test_ising.py`](../../../../tests/test_ising.py) |
| The layer: shapes, the sampler's inverse temperature | `Ising` in [`modules/ising.py`](modules/ising.py); `sample_biases` in [`block_spin_sampler.py`](../samplers/block_spin_sampler.py) | [`test_ising.py`](../../../../tests/test_ising.py) |
| The MMD as a loss: kernels, `alpha`, `block_size`, soft spins. It returns no standard error; its docstring shows how to compute one from the blocks | `maximum_mean_discrepancy_loss` in [`functional.py`](functional.py), `MaximumMeanDiscrepancyLoss` in [`modules/loss.py`](modules/loss.py); "Losses and statistics" in [`docs/evaluation.md`](../../../../docs/evaluation.md) | [`test_functional.py`](../../../../tests/test_functional.py), [`test_loss.py`](../../../../tests/test_loss.py) |
| The estimate behind the loss and the statistic, which checks none of its inputs | `squared_mmd`, `squared_mmd_leave_one_out` and `unbiased_mmd` in [`kernels.py`](../kernels.py) | [`test_kernels.py`](../../../../tests/test_kernels.py) |
| Spins after an encoder, and the pseudo-KL loss | `gumbel_spins`, `straight_through_spins` and `pseudo_kl_divergence_loss` in [`functional.py`](functional.py) | [`test_functional.py`](../../../../tests/test_functional.py), [`test_pseudo_kl_divergence.py`](../../../../tests/test_pseudo_kl_divergence.py) |

Two scripts are the long forms of this page and, with `--outdir docs/media`, draw its figures:
[`examples/expectation.py`](../../../../examples/expectation.py) for the first three sections and
[`examples/discrete_variational_autoencoder.py`](../../../../examples/discrete_variational_autoencoder.py)
for the last.
