# Evaluation: score samples against held-out data

`dwave.plugins.torch.evaluation` measures how close the samples of a generative model are to
held-out data. It needs samples only, no likelihood, so it applies to any model or device that
emits them. An `Evaluator` holds a test split and scores a sample against it: one number per
*interaction order* and one *headline* number that combines the orders, each with a standard error.
Reach for it to compare trained models or samplers, to see what a model missed, and to check a
model against the simple baselines that the package ships.

A sample is a tensor of *spins*: one row per draw, one column per variable, every entry `-1.0` or
`+1.0` ([Conventions](../models/README.md#conventions)). The examples build their data on a
`networkx` graph, and the module's plots need `matplotlib`.

On this page:

- [Score samples against held-out data](#score-samples-against-held-out-data): an `Evaluator`, a score with its standard error, and three baselines
- [Read a result order by order](#read-a-result-order-by-order): where a model falls short, as a plot
- [Compare two models on the same blocks](#compare-two-models-on-the-same-blocks): a difference with a standard error of its own
- [Calibrate the headline](#calibrate-the-headline): fit the headline's weights to the data
- [Score with your own kernels](#score-with-your-own-kernels): the estimator without the evaluator
- [Train with the same kernels](#train-with-the-same-kernels): the scores as a loss
- [Reference](#reference): where the exact statements are

## Score samples against held-out data

An `Evaluator` holds a held-out sample of the data, the *reference*, and scores samples of any
model against it. A score estimates a squared maximum mean discrepancy (MMD), a distance between
two samples computed from a *kernel*, a function that says how alike two rows are; zero is ideal.
A score of `dim` spins has `dim + 1` entries: entry `k`, called *order* `k`, compares the samples
through products of `k` spins alone, and entry 0 is the *headline*, which sees every order at once.
Every entry has a standard error. To get it, the evaluator cuts the reference and each sample into
*blocks* of `block_size` consecutive rows, scores block against block and measures the spread.
Larger blocks resolve smaller differences but leave fewer blocks: keep at least 8, and 16 if you
can ([Blocks and paired comparisons](../../../../docs/evaluation.md#blocks-and-paired-comparisons)).

A score alone says little, so the example scores four *candidates*: a Boltzmann machine, the
package's model of binary data on a graph,
[fitted without a sampler](../models/README.md#fit-without-a-sampler), and three *baselines*
([Baselines](../models/README.md#baselines)). The baselines are, weakest first: fair coins
(`uniform`), independent spins at the data's means (`bernoulli`), and a dichotomized Gaussian
(`dichotomized`), which also matches the data's pairwise correlations.

```python
import networkx as nx
import torch
from dwave.plugins.torch.evaluation import Evaluator
from dwave.plugins.torch.models import BASELINES, GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers import BlockSampler

generator = torch.Generator().manual_seed(0)
graph = nx.grid_2d_graph(4, 4)  # 16 nodes, one spin each
teacher = GraphRestrictedBoltzmannMachine(  # stands in for the source of your data
    graph.nodes, graph.edges, linear=0.3 * torch.randn(16, generator=generator),
    quadratic=0.5 * torch.randn(24, generator=generator),
)

def draw(model, rows, seed):  # independent samples: one chain per row, swept 200 times
    return BlockSampler(model, num_chains=rows, schedule=[1.0] * 200, seed=seed).sample()

train, test = draw(teacher, 8192, 0), draw(teacher, 4096, 1)  # (rows, 16) each
model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
model.fit_pseudolikelihood(train)  # the Boltzmann machine: a sampler-free fit to the training data
candidates = {"Boltzmann machine": draw(model, 4096, 2)}
for name, baseline_class in BASELINES.items():  # "uniform", "bernoulli", "dichotomized"
    baseline = baseline_class(16)
    baseline.fit(train)
    candidates[name] = baseline.sample(4096, generator=generator)

# With tensors of your own, start here: Evaluator and score are the two calls you need
evaluator = Evaluator(test, block_size=256)         # the reference: 16 blocks of 256 rows
data_score, data_error = evaluator.uniform_score()  # the data against the uniform distribution
for name, sample in candidates.items():
    scores, errors = evaluator.score(sample)  # shape (17,) each: headline, then orders 1 to 16
    captured = 1 - scores / data_score        # share of the data's structure that is captured
    spread = errors / data_score              # one standard error of the score, on that scale
    print(f"{name:18s} {captured[0]:.2f} ± {spread[0]:.3f}   {captured[3]:.2f} ± {spread[3]:.3f}")
#                    headline       order 3        (± one standard error)
# Boltzmann machine  1.00 ± 0.004   0.98 ± 0.014
# uniform            0.01 ± 0.021   0.02 ± 0.033
# bernoulli          0.86 ± 0.006   0.44 ± 0.030
# dichotomized       1.00 ± 0.006   1.00 ± 0.016
```

![Line chart of the share of the data's structure that four candidates capture, at the headline and at interaction orders 1 to 8, with error bars that widen with the order. The Boltzmann machine and the dichotomized Gaussian lie on a dashed line at 1 marked all of it. The uniform sample lies on a dashed line at 0 marked none of it. Independent spins stand at 0.86 at the headline and fall from 1 at order 1 to 0.06 at order 6, where they stay. At order 8 the error bars are about as long as the distance between the two dashed lines.](../../../../docs/media/evaluation_scores.png)

*The captured share of every candidate at the headline and at orders 1 to 8. Bars span plus and
minus two standard errors of the score alone: the error of the data's own score is left out. The
Boltzmann machine and the dichotomized Gaussian stay at 1 within their bars, while independent
spins fall from 1 at order 1 to 0.06 at order 6. The bars widen with the order, and
[the next section](#read-a-result-order-by-order) says why the figure stops at order 8. Drawn by
[`examples/evaluation.py`](../../../../examples/evaluation.py).*

The captured share is 1 for a sample that matches the data and 0 for one as far from the data as
fair coins, because `data_score` is the data's own score against the uniform distribution. The
Boltzmann machine does not beat the last baseline here: both capture the structure up to about
two standard errors, so a model that matches only means and pairwise correlations already
reproduces these data. The default headline is mostly about low orders: here order 1, the means,
makes up about two thirds of the data's headline score, and order 2 about a quarter
([Which orders a kernel sees](../../../../docs/evaluation.md#which-orders-a-kernel-sees)).
Independent spins therefore capture 0.86 at the headline without modelling any dependence.

**Good to know**

- Rows must be independent draws in no particular order: shuffle data that are sorted, for
  example by label, and give every row its own Markov chain, as `draw` does
  ([Limitations](../../../../docs/evaluation.md#limitations),
  [Block-Gibbs sampling](../samplers/README.md#block-gibbs-sampling)).
- The reference must be a floating-point tensor that fills at least eight whole blocks. A sample
  may be shorter, again in at least eight whole blocks, and then meets the reference's leading
  blocks; a longer one is refused ([`Evaluator`](../../../../docs/evaluation.md#evaluator)).
- An unbiased score scatters around its true value: within about two standard errors of zero it
  is as good as the data can tell, and it may be negative, so do not clip it
  ([Reading a result](../../../../docs/evaluation.md#reading-a-result)).

## Read a result order by order

An *interaction order* counts the spins in a product: order 1 is about the mean of each spin,
order 2 about the mean of each product of two spins, and so on up to `dim`. Entry `k` of a score
averages, over all products of `k` spins, the squared difference between the model's mean of the
product and the data's. The entries therefore say at which orders a model falls short.
`plot_fourier_weights` draws them beside the data's own score: a model whose line lies on the
data's line has captured nothing at that order. This code continues with the names above.

```python
from dwave.plugins.torch.evaluation.visualize import plot_fourier_weights

# The uniform sample is left out: its line would cover the line of the data
results = {
    name: evaluator.score(sample) for name, sample in candidates.items() if name != "uniform"
}
figure = plot_fourier_weights(evaluator, results, max_order=8)  # a matplotlib Figure
# figure.savefig("by_order.png", dpi=150)

scores, errors = results["bernoulli"]  # independent spins at the data's means
data_score[1:5]            # about 0.161, 0.069, 0.022, 0.011: the data's own score, orders 1 to 4
scores[1:5]                # about 0.000, 0.026, 0.012, 0.009: the means match, the products do not
scores[1:5] / errors[1:5]  # about 0.2, 36, 19, 23: orders 2 to 4 stand far above their noise

# How far to read: the data's own score in its standard errors, at orders 1 to 10
(data_score / data_error)[1:11]  # about 45, 55, 28, 30, 16, 14, 8.0, 4.9, 2.9, 1.7
```

![Line chart with a logarithmic vertical axis and a shaded band around zero: the score at interaction orders 1 to 8 for the data against the uniform distribution and for three candidates against the data. The data's line falls from about 0.16 at order 1 to about 0.0005 at order 8. The line of independent spins starts inside the band at order 1, jumps to about 0.03 at order 2 and lies on the data's line from order 5 on. The lines of the Boltzmann machine and of the dichotomized Gaussian stay below 0.001, near or inside the band, and their error bars reach the bottom of the chart.](../../../../docs/media/evaluation_by_order.png)

*The figure that the code draws. In dark grey is the data's own score at each order, which the
plot calls its Fourier weight; the other lines are the scores of three candidates. Bars span plus
and minus two standard errors. Independent spins (`bernoulli`) score about zero at order 1, where
they match the data. From about order 5 on their line lies on the data's line: there they capture
a tenth of the data's structure or less. The bars of the Boltzmann machine and of the dichotomized
Gaussian include zero at every order: no misfit that this sample size resolves. The axis is linear
inside the shaded band and logarithmic above it, and an estimate below the band is drawn on its
lower edge. The plot's text calls a mean of a product a Walsh coefficient. Drawn by
[`examples/evaluation.py`](../../../../examples/evaluation.py).*

**Good to know**

- Read an order only where the data's own score stands clear of zero. Here it is more than three
  of its standard errors above zero up to order 8, where both figures stop
  ([Limitations](../../../../docs/evaluation.md#limitations)).
- The entries of one result come from the same pairs of rows and are correlated, and among
  `dim + 1` entries some exceed two standard errors by chance
  ([Reading a result](../../../../docs/evaluation.md#reading-a-result)).
- The products are raw, without the means removed, so the right means alone can capture part of
  every order, here 0.44 of order 3. A high-order entry shows learned structure only where it
  beats the baselines ([Reading a result](../../../../docs/evaluation.md#reading-a-result)).

## Compare two models on the same blocks

Two models scored against one reference share its noise, so their two standard errors do not say
whether one beats the other. `blocked` returns the scores of several models block by block, and
the difference of two models on the same blocks has a standard error of its own. This code
continues with the names above.

```python
from dwave.plugins.torch.evaluation import UNIFORM

# UNIFORM is the exact uniform distribution; the key "uniform" is a sample of fair coins
blocked = evaluator.blocked(candidates | {"exact uniform": UNIFORM})
blocked.model_names   # the keys of the mapping: the four candidates, then 'exact uniform'
blocked.scores.shape  # (17, 5, 16): entry of the score, model, block of rows
torch.equal(blocked.scores[:, 4].mean(dim=1), data_score)  # True: UNIFORM gives data_score

def gap(first, second):
    """Mean and standard error, over the blocks, of the difference between two models' scores."""
    i, j = blocked.model_names.index(first), blocked.model_names.index(second)
    difference = blocked.scores[:, i] - blocked.scores[:, j]  # (17, 16)
    return difference.mean(dim=1), difference.std(dim=1) / blocked.num_blocks ** 0.5

mean, error = gap("bernoulli", "Boltzmann machine")
mean[0] / error[0], mean[2] / error[2]  # about 22 and 29: far apart at the headline and at order 2
mean, error = gap("dichotomized", "Boltzmann machine")
mean[0] / error[0], mean[2] / error[2]  # about 0.7 and 0.2: no difference that the data can tell
```

The Boltzmann machine is closer to the data than independent spins by more than 20 standard
errors, and it is not distinguishable from the dichotomized Gaussian.

**Good to know**

- All samples of one `blocked` call must hold the same number of rows: a whole number of at least
  8 blocks, and no more rows than the reference
  ([`Evaluator`](../../../../docs/evaluation.md#evaluator)).
- A standard error covers the sampling noise of the rows, not the variation between training runs
  or sampler settings ([Reading a result](../../../../docs/evaluation.md#reading-a-result)).

## Calibrate the headline

By default the headline kernel is a Gaussian kernel, whose balance between the orders is fixed by
the number of spins, not by the data
([Which orders a kernel sees](../../../../docs/evaluation.md#which-orders-a-kernel-sees)). The
method `evaluator.calibrate(train, val)` replaces the headline with a weighted mean of the
per-order entries, and fits the weights on two further splits of the data. The weights are equal
on the orders that a sample of the reference's size can measure, and the other orders share a
small remainder. Calibrate when one number should give every such order the same say. Keep the
default when you lack two spare splits or need a kernel that does not depend on the data. This
code continues with the names above.

```python
val = draw(teacher, 2048, 3)                   # a third split of the data: 8 blocks of 256 rows
calibration = evaluator.calibrate(train, val)  # fits the weights; the evaluator now holds them
(calibration.measurable.nonzero().flatten() + 1).tolist()  # [1, 2, 3, 4, 5, 6, 7]
calibration.alpha[[0, 6, 7]]  # the weights of orders 1, 7 and 8: about 0.143, 0.143 and 0.0001
# Orders 1 to 3 in the data's own score at the calibrated headline (0.67, 0.27, 0.05 by default)
calibration.shares[:3]        # about 0.59, 0.25, 0.08

data_score, data_error = evaluator.uniform_score()  # entry 0 is now the calibrated headline
for name, sample in candidates.items():
    scores, errors = evaluator.score(sample)
    print(f"{name:18s} {1 - scores[0] / data_score[0]:.2f}")
# Boltzmann machine  1.00
# uniform            0.01
# bernoulli          0.80
# dichotomized       1.00

# Another held-out split under the same weights; then back to the Gaussian headline
second = Evaluator(draw(teacher, 4096, 4), block_size=256, alpha=calibration.alpha)
evaluator.alpha = None
data_score, data_error = evaluator.uniform_score()  # on the Gaussian headline's scale again
```

![Line chart with one point per interaction order from 1 to 16: the data's own score at the order divided by the noise floor, on an axis that is logarithmic above 1. The points decrease from about 230 at order 1 to about 12 at order 7, with one small rise at order 4, cross a dashed line marked ratio = 10 between orders 7 and 8, and lie between -1 and 1 from order 11 on. The seven points above the dashed line are filled and marked measurable; the nine others are hollow.](../../../../docs/media/evaluation_calibration.png)

*What `calibrate` measured. Each point is the data's own score at an order, here from `train` and
`val`, divided by the *noise floor*: the spread of the score of a sample that reproduces the data.
Orders 1 to 7 reach the threshold `ratio=10`, the default of `calibrate`, and share 0.999 of the
headline's weight equally; the nine others share 0.001. The axis is logarithmic above 1 and
linear below. Drawn by [`examples/evaluation.py`](../../../../examples/evaluation.py).*

Calibration changes entry 0 of `score` and of `uniform_score`, and no other entry. Its test asks
more than a score that stands clear of zero, so order 8, which both figures above show, is not
kept here. The share that independent spins capture at the headline falls from 0.86 to 0.80: the
calibrated headline gives orders 2 to 7, which they capture only in part, as much weight as
order 1.

**Good to know**

- Report scores only against a reference that the calibration did not read, never against `train`
  or `val`: a kernel chosen from the rows it scores is biased toward them
  ([Calibrating the headline](../../../../docs/evaluation.md#calibrating-the-headline)).
- Orders that barely pass or fail change sides between calibrations, so fit once, save
  `calibration.alpha` and pass it to every evaluator and loss that should share the kernel
  ([Calibrating the headline](../../../../docs/evaluation.md#calibrating-the-headline)).
- Headlines under different weights, kernels or numbers of spins are not comparable, so report the
  per-order entries beside any headline
  ([Limitations](../../../../docs/evaluation.md#limitations)).

## Score with your own kernels

`blocked_scores` is the estimator without the evaluator. It scores samples under any kernels that
depend on two rows only through their *Hamming distance*, the number of spins on which they
differ. A kernel is one row of a table: its value at each distance from 0 to `dim`. The function
`kernel_profiles` returns the table of the evaluator's own kernels. This code continues with the
names above.

```python
from dwave.plugins.torch.evaluation import blocked_scores
from dwave.plugins.torch.kernels import kernel_profiles

profiles = kernel_profiles(16, dtype=test.dtype)  # (17, 17): row 0 Gaussian, row k order k
distances = torch.arange(17, dtype=test.dtype)    # the Hamming distances 0 to 16
# Rows at Hamming distance d are at squared Euclidean distance 4 * d: exp(-d / s) is Gaussian
custom = torch.stack([
    profiles[0],                            # the evaluator's Gaussian kernel, exp(-d / sqrt(16))
    torch.exp(-distances / 16),             # a wider Gaussian kernel
    0.5 * profiles[1] + 0.5 * profiles[2],  # the mean of the kernels of orders 1 and 2
])
models = {"bernoulli": candidates["bernoulli"], "exact uniform": UNIFORM}
result = blocked_scores(test, models, num_blocks=16, profiles=custom)
result.scores.shape               # (3, 2, 16): kernel, model, block of rows
mean = result.scores.mean(dim=2)  # (3, 2)
1 - mean[:, 0] / mean[:, 1]       # about 0.86, 0.96, 0.89: the captured share under each kernel
```

**Good to know**

- `blocked_scores` casts nothing: the reference, every sample and the table must share one
  floating dtype and one device, and every sample must have the reference's shape
  ([Estimator functions](../../../../docs/evaluation.md#estimator-functions)).
- Rows of `kernel_profiles`, their mixtures with nonnegative coefficients and `exp(-d / s)` for
  any `s > 0` are safe: no model can improve its score under them by moving away from the data.
  For any other table, check that condition first
  ([M3](../../../../docs/evaluation.md#m3-the-maximum-mean-discrepancy-and-proper-scores)).

## Train with the same kernels

The same estimates are available as a differentiable loss, `maximum_mean_discrepancy_loss`, so a
model can be trained on one entry and monitored on the others. The loss takes the weights that an
evaluator calibrated as its `alpha`.
[Train against data with the MMD](../nn/README.md#train-against-data-with-the-mmd) walks through
training with it. This code continues with the names above.

```python
from dwave.plugins.torch.nn import MaximumMeanDiscrepancyLoss
from dwave.plugins.torch.nn.functional import maximum_mean_discrepancy_loss, straight_through_spins

# On the same blocks of rows the loss is the evaluator's score. The check needs the Gaussian
# headline on both sides: `evaluator.alpha = None` restored it above
sample = candidates["bernoulli"]
loss = maximum_mean_discrepancy_loss(sample, test, block_size=256)  # shape (17,)
scores, _ = evaluator.score(sample)
torch.allclose(loss, scores, atol=1e-6)  # True

# A training step compares a batch with rows of the training split, never of the reference
criterion = MaximumMeanDiscrepancyLoss(alpha=calibration.alpha, block_size=256)  # as a module
logits = torch.randn(1024, 16, generator=generator).requires_grad_()  # stands in for a network
spins = straight_through_spins(torch.tanh(logits))  # exactly -1.0 or +1.0 in the forward pass
criterion(spins, train[:1024])[0].backward()        # entry 0: the calibrated headline
logits.grad.shape                                   # (1024, 16): the gradient reaches the logits
```

**Good to know**

- On soft spins, such as a `tanh` output, only the Gaussian headline and orders 1 and 2 remain
  squared MMDs: for any other entry, and for every calibrated headline, round with
  `straight_through_spins` first
  ([M10](../../../../docs/evaluation.md#m10-the-loss-at-real-distances)).
- A training loss may be computed against `train` under calibrated weights; a score that you
  report may not
  ([Calibrating the headline](../../../../docs/evaluation.md#calibrating-the-headline)).

## Reference

[`docs/evaluation.md`](../../../../docs/evaluation.md) is the formal reference of this module,
and the docstrings state what each call computes and under which conditions.

| Topic | Exact statements in | Tests |
|---|---|---|
| What a score estimates, its entries, casts and the conditions on the rows | `Evaluator`, `Evaluator.score`, `Evaluator.uniform_score` and `Evaluator.blocked` in [`evaluator.py`](evaluator.py); [Input and output contract](../../../../docs/evaluation.md#input-and-output-contract) | [`test_evaluation.py`](../../../../tests/test_evaluation.py) |
| The estimate of one block, its unbiasedness, its spread and its cost | `blocked_scores`, `BlockedScores`, `UNIFORM` and `validate_spin_matrix` in [`estimator.py`](estimator.py); [M5](../../../../docs/evaluation.md#m5-the-blocked-estimator), [M6](../../../../docs/evaluation.md#m6-the-analytic-uniform-model) and [M7](../../../../docs/evaluation.md#m7-histograms-exact-counting-and-cost) | [`test_evaluation.py`](../../../../tests/test_evaluation.py) |
| How to read a score, a captured share and a standard error | [What a kernel score measures](../../../../docs/evaluation.md#what-a-kernel-score-measures), [Reading a result](../../../../docs/evaluation.md#reading-a-result) and [Limitations](../../../../docs/evaluation.md#limitations) | |
| The calibration rule and its record | `Evaluator.calibrate` and `Calibration` in [`evaluator.py`](evaluator.py); [Calibrating the headline](../../../../docs/evaluation.md#calibrating-the-headline) and [M9](../../../../docs/evaluation.md#m9-the-calibration-rule) | [`test_evaluation.py`](../../../../tests/test_evaluation.py) |
| The kernels, their tables and how much each one counts every order | `kernel_profiles`, `uniform_kernel_mean`, `kernel_means` and `KravchukSums` in [`kernels.py`](../kernels.py); [Which orders a kernel sees](../../../../docs/evaluation.md#which-orders-a-kernel-sees), with the figure that `plot_kernel_spectra` draws, and [M1](../../../../docs/evaluation.md#m1-parities-and-walsh-coefficients) to [M4](../../../../docs/evaluation.md#m4-the-battery) | [`test_kernels.py`](../../../../tests/test_kernels.py) |
| The two plots, their axes and their arguments | `plot_fourier_weights` and `plot_kernel_spectra` in [`visualize.py`](visualize.py); [Plots](../../../../docs/evaluation.md#plots) | [`test_evaluation.py`](../../../../tests/test_evaluation.py) |
| The loss on spins and on soft spins | `maximum_mean_discrepancy_loss` in [`functional.py`](../nn/functional.py); [Losses and statistics](../../../../docs/evaluation.md#losses-and-statistics) and [M10](../../../../docs/evaluation.md#m10-the-loss-at-real-distances) | [`test_functional.py`](../../../../tests/test_functional.py) |
| The baselines: what each one is and what its score adds | [Baselines](../models/README.md#baselines); [`docs/baselines.md`](../../../../docs/baselines.md) | [`test_baselines.py`](../../../../tests/test_baselines.py) |

[`examples/evaluation.py`](../../../../examples/evaluation.py) is the long form of this page,
followed by the larger example of the reference; `--outdir docs/media` draws the figures of both.
