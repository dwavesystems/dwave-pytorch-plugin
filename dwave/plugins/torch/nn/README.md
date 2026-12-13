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
  a likelihood, by the maximum mean discrepancy (MMD), a distance between two sets of samples
- [A discrete autoencoder with a Boltzmann machine prior](#a-discrete-autoencoder-with-a-boltzmann-machine-prior): spins behind an encoder
- [Reference](#reference): where the exact statements are

The model is a `GraphRestrictedBoltzmannMachine`: *graph-restricted* means that its interactions
are restricted to the edges of a graph you choose, not that it is a restricted Boltzmann machine.
Its parameters are the *biases*, one linear bias per node and one quadratic bias per edge, and a
configuration $s$ of energy $E(s)$ has a probability proportional to $e^{-E(s)}$
([Conventions](../models/README.md#conventions)). Samples come from a `BlockSampler`, which runs
one Markov chain per row. Its `schedule` lists one number per *sweep*, an update of all spins: the
inverse temperature $\beta$ at which the sweep samples $e^{-\beta E(s)}$. So `1.0` is the model
itself, and `[1.0] * 50` means 50 sweeps of it. Every gradient on this page assumes chains that
ran long enough to follow the biases they were given. The test is a longer schedule: if the
result changes, the chains were too short
([Block-Gibbs sampling](../samplers/README.md#block-gibbs-sampling)). The code is seeded, and its
comments state what one run on a CPU gave; expect small differences elsewhere.

## Gradients of sample statistics

The function `expectation(model, spins, statistic)` returns `statistic(spins)` and attaches a
gradient with respect to the model's biases. That gradient estimates the gradient of the
statistic's *expected value* under the model, from the samples and their energies alone. A
*statistic* is any callable, a module or a plain function, that treats its samples as a set. It
maps spins of shape `(*batch, M, n_nodes)` to values of shape `(*batch, D)`: `M` samples and `D`
values for each model of a batch of models, with `*batch` empty for a single model. The package
provides two, `Mean` and `SquaredMMD`; with `Mean()`, the statistic is the mean of every spin.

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
spins = BlockSampler(model, num_chains=20000, schedule=[1.0] * 50, seed=0).sample()

mean = expectation(model, spins, Mean())  # shape (9,): the sample mean of every spin
mean[0].backward()                        # differentiate the mean of spin 0
model.linear.grad     # shape (9,): estimates of -Cov(s_0, s_k), one per node k
model.quadratic.grad  # shape (12,): estimates of -Cov(s_0, s_i * s_j), one per edge (i, j)
torch.allclose(model.linear.grad, -torch.cov(spins.T)[0])  # True
```

The last line shows what the estimate is for `Mean()`: exactly minus the sample covariance of
spin 0 with every spin. The figure repeats the step for each of the nine means and compares the
9 × 21 = 189 derivatives with their exact values, which the 512 configurations of 9 spins allow.

![Two scatter plots of the derivative that expectation attaches against the exact derivative: one for the 81 derivatives of a mean spin with respect to a linear bias, one for the 108 with respect to a quadratic bias. All points lie on the dashed line y = x.](../../../../docs/media/nn_expectation_gradient.png)

*Each point is the derivative of one mean spin with respect to one bias: the estimate from 20,000
samples against the exact value. The largest of the 189 differences, about 0.013, is of the size
of the sampling noise. Drawn by [`examples/expectation.py`](../../../../examples/expectation.py).*

**Good to know**

- The estimate is correct on average (*unbiased*, in the docstrings) only for independent samples
  of the model at the given biases; the 50 sweeps suffice here ([`expectation`](functional.py)).
- That holds for the statistic and for linear functions of it, such as `mean[0]`. The gradient of
  a nonlinear loss, such as a squared error, aims at the loss of the expected value, with a
  systematic error that shrinks as `1 / M` ([`expectation`](functional.py)).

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
from dwave.plugins.torch.samplers import BlockSampler

torch.manual_seed(0)
graph = nx.grid_2d_graph(3, 3)  # 9 nodes and 12 edges
ising = Ising(graph.nodes, graph.edges)  # default statistic: Mean()
sampler = BlockSampler(ising, schedule=[1.0] * 30, seed=0)  # each draw: 30 sweeps from random spins
network = torch.nn.Linear(4, ising.n_nodes + ising.n_edges)
inputs = torch.eye(4)
targets = 0.8 * (2.0 * torch.randint(0, 2, (4, 9)) - 1)  # a target for every mean spin
optimizer = torch.optim.Adam(network.parameters(), lr=0.05)
losses = []
for step in range(200):
    # The network's 21 outputs per input: a linear bias per node, then a quadratic bias per edge
    linear, quadratic = network(inputs).split([ising.n_nodes, ising.n_edges], dim=-1)
    spins = sampler.sample_biases(linear, quadratic, num_samples=300)  # (4, 300, 9)
    means = ising(linear, quadratic, spins)                            # (4, 9)
    loss = (means - targets).square().mean()
    optimizer.zero_grad()
    loss.backward()  # through the layer into the network
    optimizer.step()
    losses.append(loss.item())
losses[0], losses[-1]  # the loss falls from about 0.66 to below 0.01
```

![Three matrices of mean spins, one row per input and one column per spin, on a colour scale from blue at -1 to red at +1. At the first step the values are pale and of both signs; after 200 steps they show the same pattern of blue and red cells as the targets.](../../../../docs/media/nn_ising_layer.png)

*The mean spins that the layer returns for the four inputs, at the first step and after 200
steps, beside the targets. At the last step the means of the 300 samples are within 0.09 of the
targets, and the exact mean spins of the four models, from their 512 configurations, within
0.07. Drawn by [`examples/expectation.py`](../../../../examples/expectation.py).*

**Good to know**

- A sampler bound to an `Ising` layer has no model: `sampler.sample()` raises `TypeError`, so call
  `sampler.sample_biases(linear, quadratic, num_samples=M)` ([`Ising`](modules/ising.py)).
- The loss does not show a `schedule` that is too short: with 10 sweeps it falls as far, yet the
  exact mean spins of the models end up to 0.20 from their targets
  ([`examples/expectation.py`](../../../../examples/expectation.py)).
- With a quantum processing unit (QPU) as the sampler, account for the device's temperature
  first, or it scales every gradient of the layer
  ([A QPU or any dimod sampler](../samplers/README.md#a-qpu-or-any-dimod-sampler)).

## Train against data with the MMD

The squared *maximum mean discrepancy* (MMD) is a distance between two sets of samples. It is
built from a *kernel*, a function that scores how alike two configurations are, and its estimate
is zero on average when both sets come from one distribution. Minimizing it therefore fits a
model to data without a likelihood; the route with one is
[Train a model on data](../models/README.md#train-a-model-on-data). The statistic `SquaredMMD()`
takes the data as a further argument of `expectation` and returns `n_nodes + 1` estimates, one
per kernel. Entry 0, the *headline*, sees interactions among any number of spins. Entry `k` sees
*interaction order* `k` alone: it estimates the squared difference between the mean of a product
of `k` spins under the model and under the data, averaged over all such products.

Data are rows of spins: a floating-point tensor of `-1.0` and `+1.0` with one column per node, as
listed in `model.nodes`. Bits become spins as `2 * bits - 1`; bits passed as they are raise no
error, because a 0 is read as a value halfway between the two spins. The example trains a
*student* on samples of a *teacher* model and compares its new samples with held-out data.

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
data = BlockSampler(teacher, num_chains=5000, schedule=[1.0] * 100, seed=0).sample()
train, held_out = data[:4000], data[4000:]

student = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
# 200 chains, kept between the training steps and advanced by 10 sweeps at every step
sampler = BlockSampler(student, num_chains=200, schedule=[1.0] * 10, seed=1)
optimizer = torch.optim.Adam(student.parameters(), lr=0.02)

def distance():
    """Squared MMD between 1000 new samples of the student and the held-out data."""
    new = BlockSampler(student, num_chains=1000, schedule=[1.0] * 100, seed=2).sample()
    return maximum_mean_discrepancy_loss(new, held_out)  # (10,): headline, then orders 1 to 9

before = distance()
for step in range(300):
    reference = train[torch.randint(len(train), (200,))]  # 200 rows of data
    loss = expectation(student, sampler.sample(), SquaredMMD(), reference)  # shape (10,)
    optimizer.zero_grad()
    loss[0].backward()  # train on the headline
    optimizer.step()
after = distance()
before[0], after[0]  # the headline: about 0.05 before training, within 0.001 of zero after it
```

The check calls `maximum_mean_discrepancy_loss(x, y)`: the estimates of `SquaredMMD` for two sets
of samples given as matrices of shape `(rows, n_nodes)`. Its gradient reaches both sets, and
through them a network that produced one, as in the last code of the next section.
`MaximumMeanDiscrepancyLoss` is the same function as a `torch.nn.Module`.

![Dot plot of the squared MMD between new samples of the student and the held-out data under ten kernels, the headline and the interaction orders 1 to 9, with ten draws each before and after training. Before training the dots stand well above zero at the headline and at orders 1 to 4; after training they lie along the zero line at every kernel.](../../../../docs/media/nn_mmd_training.png)

*The squared maximum mean discrepancy (MMD) between 1000 new samples of the student and the
held-out data, under every kernel. Each dot is one draw of the student's samples, so the spread
is their sampling noise alone. Training on the headline moved it from about 0.05 to within 0.001
of zero in every draw. Drawn by [`examples/expectation.py`](../../../../examples/expectation.py).*

The statistic also goes into the `Ising` layer, for biases that a network produces. The data are
passed after the spins: one set of rows for all models, as here, or one set per model, of shape
`(*batch, rows, n_nodes)`. This code continues with the names above.

```python
layer = Ising(graph.nodes, graph.edges, statistic=SquaredMMD())
linear = torch.zeros(4, 9, requires_grad=True)      # stand-ins for a network's output:
quadratic = torch.zeros(4, 12, requires_grad=True)  # the biases of four models
layer_sampler = BlockSampler(layer, schedule=[1.0] * 30, seed=3)
spins = layer_sampler.sample_biases(linear, quadratic, num_samples=200)  # (4, 200, 9)
values = layer(linear, quadratic, spins, train[:200])  # (4, 10): the ten entries of each model
values[:, 0].sum().backward()                          # the headlines; reaches both biases
```

**Good to know**

- Every entry is correct on average, so it scatters around its target and can be negative; an
  `Evaluator` adds a standard error to such a check
  ([Score samples against held-out data](../evaluation/README.md#score-samples-against-held-out-data),
  [Read a result order by order](../evaluation/README.md#read-a-result-order-by-order)).
- The training chains are kept between the steps and lag behind a model that changes at every
  step: 10 sweeps per step are enough here, and the test is again a longer `schedule`
  ([`expectation`](functional.py)).

## A discrete autoencoder with a Boltzmann machine prior

A discrete autoencoder encodes every data point into spins and decodes the spins again. Its
*prior* is the distribution over the spins that the encoder's output is pulled toward: here a
Boltzmann machine, trained together with the encoder. Training needs spins that do not cut the
gradient, and a loss that pulls the encoder's distribution over the spins and the prior together:

- `gumbel_spins(logits)` draws spins at random, `+1` with probability `sigmoid(logit)`: exact
  spins in the forward pass, and in the backward pass the gradient of a smooth relaxation (the
  Gumbel-softmax, at the temperature `tau`), not of the discrete draw.
- `pseudo_kl_divergence_loss(prior, spins, logits, samples)` takes samples of the prior. Its
  gradient estimates that of the Kullback-Leibler (KL) divergence between the encoder's
  distribution over the spins and the prior, for the encoder and for the prior.

The example trains such an autoencoder on noisy copies of four patterns of 12 bits. Its
reconstruction error is the binary cross-entropy in nats per bit: `ln 2`, or 0.69, for a decoder
that knows nothing, and 0.33, the entropy of the 10% flips, for one that recovers every pattern.

```python
import networkx as nx
import torch
import torch.nn.functional as F
from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.nn.functional import gumbel_spins, pseudo_kl_divergence_loss
from dwave.plugins.torch.samplers import BlockSampler

torch.manual_seed(0)  # for the weights of the networks and the noise of gumbel_spins
generator = torch.Generator().manual_seed(0)  # the data's own, so that no model draw shifts them
patterns = torch.randint(0, 2, (4, 12), generator=generator).float()

def sample_data(n=64):
    """Rows of bits: one of the four patterns each, every bit flipped with probability 0.1."""
    which = torch.randint(0, 4, (n,), generator=generator)
    flips = (torch.rand(n, 12, generator=generator) < 0.1).float()
    return (patterns[which] + flips) % 2

grid = nx.grid_2d_graph(4, 4)
prior = GraphRestrictedBoltzmannMachine(grid.nodes, grid.edges)  # 16 latent spins
# 64 chains, kept between the training steps and advanced by one sweep at every step
sampler = BlockSampler(prior, num_chains=64, schedule=[1.0], seed=0)
encoder = torch.nn.Sequential(torch.nn.Linear(12, 32), torch.nn.ReLU(), torch.nn.Linear(32, 16))
decoder = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 12))
parameters = [*encoder.parameters(), *decoder.parameters(), *prior.parameters()]
optimizer = torch.optim.Adam(parameters, lr=0.01)
errors = []
for step in range(300):
    x = sample_data()
    logits = encoder(x)           # (64, 16): one logit per latent spin, that is, per node
    spins = gumbel_spins(logits)  # (64, 1, 16): exactly -1.0 or +1.0
    reconstruction = F.binary_cross_entropy_with_logits(decoder(spins), x.unsqueeze(1))
    kl = pseudo_kl_divergence_loss(prior, spins, logits, sampler.sample())
    loss = reconstruction + 0.1 * kl  # 0.1 weighs the pull to the prior against reconstruction
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    errors.append(reconstruction.item())
errors[0], sum(errors[-50:]) / 50  # about 0.71 at the start, 0.41 over the last 50 steps
```

Has the prior moved to the spins that the encoder produces? This code continues with the names
above. It compares 1024 samples of the prior with 1024 of the encoder's spins by entry 0 of their
squared MMD, the headline of the [previous section](#train-against-data-with-the-mmd), with
uniformly random spins as the control.

```python
from dwave.plugins.torch.nn.functional import maximum_mean_discrepancy_loss, straight_through_spins

# 16 times 64 of the encoder's spins; squeeze(1) drops the dimension that gumbel_spins adds
encoded = torch.cat([gumbel_spins(encoder(sample_data())).squeeze(1) for _ in range(16)]).detach()
from_prior = BlockSampler(prior, num_chains=1024, schedule=[1.0] * 100, seed=1).sample()
random_spins = 2.0 * torch.randint(0, 2, (1024, 16), generator=generator) - 1
# One draw; ten more give 0.0003 to 0.0014 for the prior and 0.010 to 0.015 for the control
maximum_mean_discrepancy_loss(from_prior, encoded)[0]    # about 0.0004
maximum_mean_discrepancy_loss(random_spins, encoded)[0]  # about 0.013, the control
```

Samples of the trained prior are far closer to the encoder's spins than random spins are, in
every draw. Ten sweeps per step for the prior's chains, in place of one, give the same.

![Two line charts over 300 training steps. Left: the reconstruction error falls from a dashed line at 0.69, a decoder that knows nothing, most of the way to a dashed line at 0.33, every pattern recovered. Right: the squared MMD from the encoder's spins to uniformly random spins rises, while the squared MMD to samples of the prior stays near the zero line.](../../../../docs/media/nn_autoencoder.png)

*Left: the reconstruction error falls most of the way from a decoder that knows nothing to one
that recovers every pattern. Right: the check by the squared maximum mean discrepancy (MMD) for
copies of the model kept during training, with bars for the ten more draws at the end. The
encoder's spins move away from uniformly random spins, and the prior's samples stay close to the
encoder's spins. Drawn by
[`examples/discrete_variational_autoencoder.py`](../../../../examples/discrete_variational_autoencoder.py).*

The deterministic route replaces `gumbel_spins` by `straight_through_spins(x)` after a squashing
function such as `torch.tanh`: the sign of `x` in the forward pass, the unchanged gradient in the
backward pass. The MMD to samples of the prior then trains the encoder only, because samples
carry no gradient; `expectation(prior, sampler.sample(), SquaredMMD(), spins)` reaches the prior
as well. This code continues with the names above.

```python
optimizer.zero_grad()
spins = straight_through_spins(torch.tanh(encoder(sample_data())))  # (64, 16), exactly -1 or +1
loss = maximum_mean_discrepancy_loss(spins, sampler.sample())[0]    # the headline to the prior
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
| The layer: shapes, the sampler's temperature | `Ising` in [`modules/ising.py`](modules/ising.py); `sample_biases` in [`block_spin_sampler.py`](../samplers/block_spin_sampler.py) | [`test_ising.py`](../../../../tests/test_ising.py) |
| The MMD as a loss: kernels, `alpha`, `block_size`, soft spins | `maximum_mean_discrepancy_loss` in [`functional.py`](functional.py), `MaximumMeanDiscrepancyLoss` in [`modules/loss.py`](modules/loss.py); "Losses and statistics" in [`docs/evaluation.md`](../../../../docs/evaluation.md) | [`test_functional.py`](../../../../tests/test_functional.py), [`test_loss.py`](../../../../tests/test_loss.py) |
| Spins after an encoder, and the pseudo-KL loss | `gumbel_spins`, `straight_through_spins` and `pseudo_kl_divergence_loss` in [`functional.py`](functional.py) | [`test_functional.py`](../../../../tests/test_functional.py), [`test_pseudo_kl_divergence.py`](../../../../tests/test_pseudo_kl_divergence.py) |

Two scripts are the long forms of this page and, with `--outdir docs/media`, draw its figures:
[`examples/expectation.py`](../../../../examples/expectation.py) for the first three sections and
[`examples/discrete_variational_autoencoder.py`](../../../../examples/discrete_variational_autoencoder.py)
for the last.
