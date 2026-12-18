# Evaluation: score samples against held-out data

`dwave.plugins.torch.evaluation` measures how close the samples of a generative model are to
held-out data. It needs samples only, no likelihood, so it applies to any model or device that
emits independent rows. An `Evaluator` holds a test split and scores a sample against it: one
number per *interaction order* and one *headline* number that combines the orders, each with a
standard error. Order 1 compares the mean of each variable, order 2 the mean of each product of
two variables, and so on. By default the headline is mostly about the means: in the example
below, independent variables at the data's means reach 0.86 on a scale from 0, fair coins, to
1, a match. Reach for the module to see what a model missed, to check a model against the
simple baselines that the package ships, and to compare trained models or samplers. To compare
two models, score both against the same test split and read the standard error of their
difference, not their two standard errors
([Compare two models on the same blocks](#compare-two-models-on-the-same-blocks)).

A sample is a tensor of *spins*: one row per draw, one column per variable, every value `-1.0` or
`+1.0` ([Conventions](../models/README.md#conventions)). Rows must be independent draws in no
particular order. The examples build their data on a `networkx` graph. The package draws no
figure itself: the plotting code behind the figures of this page is in
[`examples/evaluation.py`](../../../../examples/evaluation.py) and needs `matplotlib`.

On this page:

- [Score samples against held-out data](#score-samples-against-held-out-data): an `Evaluator`, the captured share of a sample, and three baselines
- [Read a result order by order](#read-a-result-order-by-order): where a model falls short, and how far to read
- [Compare two models on the same blocks](#compare-two-models-on-the-same-blocks): a difference with a standard error of its own
- [Calibrate the headline](#calibrate-the-headline): fit the headline's weights to the data
- [Score with your own kernels](#score-with-your-own-kernels): the estimator without the evaluator
- [Train with the same kernels](#train-with-the-same-kernels): the scores as a loss
- [Reference](#reference): where the exact statements are

## Score samples against held-out data

An `Evaluator` holds held-out data, the *reference*, and scores samples of any model against
it. A score estimates a squared maximum mean discrepancy (MMD), a distance between a sample and
the reference computed from a *kernel*, a function that says how alike two rows are; zero is
ideal. A sample of `dim` spins gets `dim + 1` scores, its *entries*. Entry `k`, called *order* `k`,
compares the sample with the reference through products of `k` spins alone. Entry 0 is the
*headline*. By default its kernel is Gaussian, `exp(-d / sqrt(dim))` for two rows that differ on
`d` spins, and it sees every order at once. Every entry has a standard error. To get it, the
evaluator cuts the reference and each sample into *blocks* of `block_size` consecutive rows,
scores block against block and measures the spread. Larger blocks resolve smaller differences
but leave fewer blocks. The evaluator refuses fewer than 8 blocks, and the example below
uses 16
([Blocks and paired comparisons](../../../../docs/evaluation.md#blocks-and-paired-comparisons)).

A score alone says little, so the example does two things. First, it reads every score against
the *data's own score*: the score of the reference against the uniform distribution, the
distribution of fair coins. `captured_share` returns the *captured share*, one minus the ratio of
the two: 1 for a sample that matches the data, 0 for one as far from the data as fair coins. This
page calls what sets the data apart from fair coins their *structure*; it includes their means.
Second, it scores samples of four *candidates*: one Boltzmann machine and three *baselines*
([Baselines](../models/README.md#baselines)). A Boltzmann machine is the package's model of
binary data on a graph, and this one is
[fitted without a sampler](../models/README.md#fit-without-a-sampler). The baselines are, weakest
first: fair coins (`uniform`), independent spins at the data's means (`bernoulli`), and a
dichotomized Gaussian (`dichotomized`), which also matches the data's pairwise correlations. It
matches them only when its fit is *clean*, which the example checks
([Diagnostics](../../../../docs/baselines.md#diagnostics-fit_info)). The candidate `uniform` is a
sample of fair coins, while the data's own score uses the uniform distribution itself, without a
sample. The captured share of `uniform` therefore scatters around 0.

```python
import networkx as nx
import torch
from dwave.plugins.torch.evaluation import Evaluator, captured_share
from dwave.plugins.torch.models import BASELINES, GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.pseudolikelihood import fit_pseudolikelihood
from dwave.plugins.torch.samplers import BlockSampler

generator = torch.Generator().manual_seed(0)
graph = nx.grid_2d_graph(4, 4)  # 16 nodes, one spin each
teacher = GraphRestrictedBoltzmannMachine(  # stands in for the source of your data
    graph.nodes, graph.edges, linear=0.3 * torch.randn(16, generator=generator),
    quadratic=0.5 * torch.randn(24, generator=generator),
)

def draw(model, rows, seed):  # independent rows: one chain per row, swept 200 times
    return BlockSampler(model, num_chains=rows, seed=seed).sample(sweeps=200)

train, test = draw(teacher, 8192, 0), draw(teacher, 4096, 1)  # (rows, 16) each
model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
fit = fit_pseudolikelihood(model, train)  # the Boltzmann machine: fitted without a sampler
fit.converged  # True: the optimizer met its tolerance; read this after every fit
model.set_linear(fit.linear)
model.set_quadratic(fit.quadratic)
candidates = {"Boltzmann machine": draw(model, 4096, 2)}
for name, baseline_class in BASELINES.items():  # "uniform", "bernoulli", "dichotomized"
    baseline = baseline_class(16)
    baseline.fit(train)
    candidates[name] = baseline.sample(4096, generator=generator)
# The last baseline records its fit. Read the record after every fit: the fit is clean, and
# matches the data's pairs, when these four counts are zero
clean = not any(baseline.fit_info[key] for key in (
    "constant_columns", "boundary_pairs", "nonconverged_pairs", "projection_iterations"))  # True

# With tensors of your own, start here: these three calls are all you need
evaluator = Evaluator(test, block_size=256)  # the reference: 16 blocks of 256 rows
result = evaluator.blocked(candidates)       # the scores of every candidate, in one record
share, standard_error = captured_share(result)  # (4, 17) each: headline, then orders 1 to 16
for name, row, row_error in zip(result.names, share, standard_error):
    print(f"{name:18s} {row[0]:.2f} ± {row_error[0]:.3f}   {row[3]:.2f} ± {row_error[3]:.3f}")
#                    headline       order 3        (± one standard error)
# Boltzmann machine  1.00 ± 0.004   0.98 ± 0.014
# uniform            0.01 ± 0.009   0.02 ± 0.006
# bernoulli          0.86 ± 0.004   0.44 ± 0.014
# dichotomized       1.00 ± 0.006   1.00 ± 0.016
```

![Line chart of the share of the data's structure that four candidates capture, at the headline and at interaction orders 1 to 8, with error bars. The Boltzmann machine and the dichotomized Gaussian stay within their bars of a dashed line at 1 marked all of it; the bars widen with the order and reach about 0.4 to 0.5 above and below the points at order 8. The uniform sample lies on a dashed line at 0 marked none of it, with bars that stay short. Independent spins stand at 0.86 at the headline and fall from 1 at order 1 to 0.06 at order 6, where they stay.](../../../../docs/media/evaluation_scores.png)

*The captured share of every candidate at the headline and at orders 1 to 8. Bars span plus and
minus two standard errors of the share. The Boltzmann machine and the dichotomized Gaussian stay
at 1 within their bars, while independent spins fall from 1 at order 1 to 0.06 at order 6. The
bars widen with the order, and [the next section](#read-a-result-order-by-order) says why the
figure stops at order 8. From order 3 on they are shortest for the uniform sample: its score
rises and falls with the data's own score from block to block. Drawn by
[`examples/evaluation.py`](../../../../examples/evaluation.py).*

`blocked` returns one record, a `Scores`. Its `scores` and `standard_errors` hold one row per
candidate and one column per entry, and `evaluator.score(spins)` returns the same record with a
single row. A share scatters around its true value and may exceed 1, so do not clip it. A share
within about two standard errors of 1 shows no misfit that this sample size can resolve, which
is not proof of a match.

The standard error of a captured share is computed block by block. Each block's score is set
against the data's own score on the same block, so the noise that the two have in common, that
of the reference's block, cancels. For `bernoulli` at order 3 the two scores move together over
the blocks, with a correlation of 0.91. The standard error is 0.014, where two independent
errors would give 0.036.

A standard error is itself an estimate from 16 blocks, and among many entries some lie well
beyond two standard errors. The share of `uniform` at order 3, 0.0196 ± 0.0063 before rounding,
lies 3.1 standard errors from 0. Over 4,000 fresh samples of fair coins that entry averaged
0.000 with a spread of 0.010, which is also the median standard error returned. The sample
above combines a share 2 spreads from 0 with a standard error of 0.006, among the lowest 3% of
those samples. The entry lay 3.1 standard errors or more from 0 in 0.7% of them. At least one
of the nine entries that the figure shows lay more than 3 standard errors from 0 in 6% to 7%
of them ([M5](../../../../docs/evaluation.md#m5-the-blocked-estimator)).

The Boltzmann machine does not beat the last baseline here: both capture the structure up to
about two standard errors. At 4,096 rows, a model that matches only means and pairwise
correlations is therefore not told apart from these data, at the headline or at orders 1 to 8.
The default headline is mostly about low orders: here order 1, the means, makes up about two
thirds of the data's own headline score, and order 2 about a quarter
([Calibrate the headline](#calibrate-the-headline) computes these parts). Independent spins
capture all of order 1 and, in the figure above, 0.62 of order 2
([the next section](#read-a-result-order-by-order) says why). That gives
0.67 + 0.27 × 0.62 = 0.84 of their 0.86 at the headline, without modelling any dependence.

**Good to know**

- Rows must be independent draws in no particular order: shuffle data that are sorted, for
  example by label, and give every row its own Markov chain, as `draw` does. The code cannot
  check this, and the next bullet says how far a result shows a violation
  ([Limitations](../../../../docs/evaluation.md#limitations),
  [Block-Gibbs sampling](../samplers/README.md#block-gibbs-sampling)).
- The record counts equal rows. `result.reference_duplicates` is the fraction of the pairs of
  rows within a block of the reference that are equal, here 0.0016. `sample_duplicates` is that
  fraction within each sample, and `cross_duplicates` between a sample and the reference. The
  rates expose copied rows and a Markov chain that was not thinned. Checks on another
  distribution, at 16 and at 48 spins, read 0.0012 and 0 at all three rates for sound samples.
  A copy of the reference, row for row, read 0.0051 and 0.0039 at `cross_duplicates`. A chain
  that was not thinned read 0.0090 and 0.0078 at `sample_duplicates`. A model that is more
  concentrated than the data reads high within its sample too, with independent rows. The rates
  expose ordered rows only where equal rows are common. A sample sorted by one spin read 0.0022
  at `sample_duplicates` at 16 spins and 0 at 48, with the headline about 7 standard errors from
  zero at both sizes ([Limitations](../../../../docs/evaluation.md#limitations)).
- The reference and every sample must be `float32` or `float64` tensors: integers, bits and half
  precision raise an error. The reference fills at least eight whole blocks. A sample may be
  shorter, again in at least eight whole blocks, and then meets the reference's leading blocks;
  a longer one is refused ([`Evaluator`](../../../../docs/evaluation.md#evaluator)).

## Read a result order by order

An *interaction order* counts the spins in a product: order 1 is about the mean of each spin,
order 2 about the mean of each product of two spins, and so on up to `dim`. Entry `k` estimates
the squared difference between the model's mean of a product of `k` spins and the data's,
averaged over all such products. The estimate scatters around that average and can be negative.
The products are raw: the means are not removed first, so the right means alone can capture
part of every order. The entries say at which orders a model falls short. The figure below
draws them beside the data's own score: a model whose line lies on the data's line has captured
nothing at that order. This code continues with the names above.

```python
own_score = evaluator.uniform_score()  # the data's own score, as a record with a single row
i = result.names.index("bernoulli")    # independent spins at the data's means
own_score.scores[0, 1:5]  # about 0.161, 0.069, 0.022, 0.011: the data's own score, orders 1 to 4
result.scores[i, 1:5]     # about 0.000, 0.026, 0.012, 0.009: the means match, the products do not
# The captured share at order 3, from the two scores before rounding: 1 - 0.01238 / 0.02193
1 - result.scores[i, 3] / own_score.scores[0, 3]  # about 0.44
# The same scores in their standard errors: orders 2 to 4 are far above noise
(result.scores / result.standard_errors)[i, 1:5]  # about 0.2, 36, 19, 23

# How far to read: the data's own score in its standard errors, at orders 1 to 10:
# about 45, 55, 28, 30, 16, 14, 8.0, 4.9, 2.9, 1.7
(own_score.scores / own_score.standard_errors)[0, 1:11]
```

![Line chart with a logarithmic vertical axis and a shaded band around zero: the score at interaction orders 1 to 8 for the data against the uniform distribution and for three candidates against the data. The data's line falls from about 0.16 at order 1 to about 0.0005 at order 8. The line of independent spins starts inside the band at order 1, jumps to about 0.03 at order 2 and runs just below the data's line from order 5 on. The lines of the Boltzmann machine and of the dichotomized Gaussian stay below 0.001, near or inside the band, and each of their error bars reaches below zero.](../../../../docs/media/evaluation_by_order.png)

*The scores of three of the four candidates by order. The uniform sample is left out: its line
would cover the line of the data. In dark grey is the data's own score at each order; the other
lines are the scores of the three candidates. Bars span plus and minus two standard errors.
Independent spins (`bernoulli`) score about zero at order 1, where they match the data. From
order 5 on their line runs just below the data's line: there they capture about a tenth of the
data's structure or less. The bars of the Boltzmann machine and of the dichotomized Gaussian include
zero at every order: no misfit that this sample size resolves. The axis is linear inside the
shaded band and logarithmic above it, and an estimate below the band is drawn on its lower edge.
The plot's title and axis call every line a Fourier weight, and the axis calls the mean of a
product a Walsh coefficient. Drawn by the function `render_by_order` of
[`examples/evaluation.py`](../../../../examples/evaluation.py), which reads one `Scores` record:
copy it to draw results of your own.*

**Good to know**

- Read an order only where the data's own score stands clear of zero. Here it is more than three
  of its standard errors above zero up to order 8, where both figures stop
  ([Limitations](../../../../docs/evaluation.md#limitations)).
- The entries of one result come from the same pairs of rows and are correlated, and among
  `dim + 1` entries some exceed two standard errors by chance
  ([Reading a result](../../../../docs/evaluation.md#reading-a-result)).
- With the right means alone, `bernoulli` captures 0.44 of order 3. A high-order entry therefore
  shows that a model learned dependence between spins only where it beats `bernoulli`
  ([Reading a result](../../../../docs/evaluation.md#reading-a-result)).

## Compare two models on the same blocks

Two models scored against one reference share its noise, so their two standard errors do not say
whether one beats the other. The record holds every score block by block, in `blocks`, and the
difference of two candidates on the same blocks has a standard error of its own. This code
continues with the names above.

```python
from dwave.plugins.torch.evaluation import UNIFORM

result.blocks.shape  # (4, 17, 16): candidate, entry of the score, block of rows

def gap(first, second):
    """Mean and standard error, over the blocks, of the difference of two candidates' scores."""
    i, j = result.names.index(first), result.names.index(second)
    difference = result.blocks[i] - result.blocks[j]  # (17, 16)
    return difference.mean(dim=1), difference.std(dim=1) / result.num_blocks ** 0.5

mean, standard_error = gap("bernoulli", "Boltzmann machine")
(mean / standard_error)[[0, 2]]  # about 22 and 29: far apart at the headline and at order 2
mean, standard_error = gap("dichotomized", "Boltzmann machine")
(mean / standard_error)[[0, 2]]  # about 0.7 and 0.2: no difference that the data can tell

# UNIFORM is the exact uniform distribution; the key "uniform" is a sample of fair coins
exact = evaluator.blocked({"exact uniform": UNIFORM})
torch.equal(exact.blocks[0], result.uniform_blocks)  # True: the data's own score, block by block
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
function `calibrate` fits weights for another headline, a weighted mean of the per-order entries.
It reads the training split and one more split of the data, here `val`. It takes no reference:
only the block size and the number of blocks of the one that the weights will serve. The weights
are equal on the orders that a sample of the reference's size can measure, and the other orders
share a small remainder. Equal weights do not make equal parts: an order with a large entry
still makes up most of the headline, here order 1. The function changes nothing: an evaluator
scores under the weights once they are assigned to its `alpha`. Calibrate when one number should
weigh the entries of those orders equally. Keep the default when you have no split beside the
training split and the reference, or need a kernel that does not depend on the data. This code
continues with the names above.

```python
import math
from dwave.plugins.torch.evaluation import calibrate
from dwave.plugins.torch.kernels import kernel_profiles, kernel_spectrum

# The part of each order in the data's own headline score, by default: the order's entry, times
# the number of products of that order, times how much the Gaussian kernel counts one of them.
# kernel_profiles(16)[0] holds that kernel: its values for two draws that differ on 0 to 16
# spins. kernel_spectrum turns them into the last factor, for the orders 0 to 16; no score
# counts order 0
gaussian = kernel_profiles(16)[0]
products = torch.tensor([math.comb(16, k) for k in range(1, 17)])
parts = own_score.scores[0, 1:] * products * kernel_spectrum(gaussian)[1:]
(parts / parts.sum())[:3]  # about 0.67, 0.27, 0.05: mostly order 1, the means

val = draw(teacher, 2048, 3)  # one more split of the data: 8 blocks of 256 rows
calibration = calibrate(      # fits the weights and changes nothing
    train=train, val=val, block_size=256, test_blocks=evaluator.num_blocks
)
(calibration.measurable.nonzero().flatten() + 1).tolist()  # [1, 2, 3, 4, 5, 6, 7]
# alpha[k - 1] is the weight of order k: here orders 1, 7 and 8
calibration.alpha[[0, 6, 7]]  # about 0.143, 0.143 and 0.0001
# The same parts at the calibrated headline, measured on train and val
calibration.shares[:3]        # about 0.59, 0.25, 0.08

evaluator.alpha = calibration.alpha  # from here on, entry 0 is the calibrated headline
share, standard_error = captured_share(evaluator.blocked(candidates))
for name, row, row_error in zip(candidates, share, standard_error):
    print(f"{name:18s} {row[0]:.2f} ± {row_error[0]:.3f}")
# Boltzmann machine  1.00 ± 0.005
# uniform            0.01 ± 0.008
# bernoulli          0.80 ± 0.005
# dichotomized       1.00 ± 0.007

# Another held-out split under the same weights; then back to the Gaussian headline
second = Evaluator(draw(teacher, 4096, 4), block_size=256, alpha=calibration.alpha)
evaluator.alpha = None
```

![Line chart with one point per interaction order from 1 to 16: the data's own score at the order divided by the noise floor, on an axis that is logarithmic above 1. The points decrease from about 230 at order 1 to about 12 at order 7, with one small rise at order 4, cross a dashed line marked ratio = 10 between orders 7 and 8, and lie between -1 and 1 from order 11 on. The seven points above the dashed line are filled and marked measurable; the nine others are hollow.](../../../../docs/media/evaluation_calibration.png)

*What `calibrate` measured. Each point is the data's own score at an order, here from `train` and
`val`, divided by the *noise floor*: the spread of the score of a sample that reproduces the data.
Orders 1 to 7 reach the threshold `ratio=10`, the default of `calibrate`, and share 0.999 of the
headline's weight equally; the nine others share 0.001. The axis is logarithmic above 1 and
linear below. Drawn by [`examples/evaluation.py`](../../../../examples/evaluation.py).*

The weights change entry 0 of every result that the evaluator returns while it holds them, and
no other entry. The test of `calibrate` asks more than a score that stands clear of zero, so
order 8, which the first two figures show, is not kept here. Order 1 still makes up 0.59 of the
calibrated headline score of the data against fair coins, down from 0.67 by default: its entry
is the largest. The share that independent spins capture at the headline falls from 0.86 to
0.80: the calibrated headline gives orders 2 to 7, which they capture only in part, as much
weight as order 1.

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
differ. Such a kernel is given by its *profile*: its value at each distance from 0 to `dim`, one
row of a table. The function `kernel_profiles` returns the table of the evaluator's own kernels.
The function `kernel_spectrum` returns, for every profile, one *eigenvalue* per order from 0 to
`dim`: how much the kernel counts a mismatch at that order. Order 0 is the product of no spins,
which is 1 for every draw: it cannot differ between two samples, so no score counts its
eigenvalue. This code continues with the names above.

```python
from dwave.plugins.torch.evaluation import blocked_scores
from dwave.plugins.torch.kernels import kernel_profiles, kernel_spectrum

profiles = kernel_profiles(16)  # (17, 17) in float64: row 0 Gaussian, row k order k
distances = torch.arange(17, dtype=torch.float64)  # the Hamming distances 0 to 16
# Rows at Hamming distance d are at squared Euclidean distance 4 * d: exp(-d / s) is Gaussian
custom = torch.stack([
    profiles[0],                            # the evaluator's Gaussian kernel, exp(-d / sqrt(16))
    torch.exp(-distances / 16),             # a wider Gaussian kernel
    0.5 * profiles[1] + 0.5 * profiles[2],  # the mean of the kernels of orders 1 and 2
])
# Safe to score with: no eigenvalue at the orders 1 to 16 is negative, beyond rounding
(kernel_spectrum(custom)[:, 1:] > -1e-12).all()  # True
samples = {"bernoulli": candidates["bernoulli"]}
scored = blocked_scores(test, samples, num_blocks=16, profiles=custom.to(test))
scored.scores.shape           # (1, 3): one sample, three kernels
captured_share(scored)[0][0]  # about 0.86, 0.96, 0.89: the captured share under each kernel
```

**Good to know**

- `blocked_scores` casts nothing: the reference, every sample and the table must share one
  dtype, `float32` or `float64`, and one device, and every sample must have the reference's
  shape ([Estimator functions](../../../../docs/evaluation.md#estimator-functions)).
- Under a kernel with a negative eigenvalue at some order from 1 on, a model can improve its
  score by moving away from the data. Rows of `kernel_profiles`, their mixtures with nonnegative
  coefficients and `exp(-d / s)` for any `s > 0` have none
  ([M3](../../../../docs/evaluation.md#m3-the-maximum-mean-discrepancy-and-proper-scores)).
- An eigenvalue of zero means that the kernel is blind to its order, as the third kernel here is
  from order 3 on. `kernel_spectrum` returns such a zero as rounding noise of either sign, hence
  the small tolerance of the check
  ([Scoring with your own kernels](../../../../docs/evaluation.md#scoring-with-your-own-kernels)).

## Train with the same kernels

The same estimates are available as a differentiable loss, `maximum_mean_discrepancy_loss`, so a
model can be trained on one entry and monitored on the others. Such a model is tuned to the
kernels of this module, so a measure that uses none of them is a stronger check of it than the
entries that it was not trained on. The loss takes the weights that `calibrate` fitted as its
`alpha`.
[Train against data with the MMD](../nn/README.md#train-against-data-with-the-mmd) walks through
training with it. This code continues with the names above.

```python
from dwave.plugins.torch.nn import MaximumMeanDiscrepancyLoss
from dwave.plugins.torch.nn.functional import maximum_mean_discrepancy_loss, straight_through_spins

# On the same blocks of rows the loss is the evaluator's score. The check needs the Gaussian
# headline on both sides: `evaluator.alpha = None` restored it above
sample = candidates["bernoulli"]
loss = maximum_mean_discrepancy_loss(sample, test, block_size=256)  # shape (17,)
torch.allclose(loss, evaluator.score(sample).scores[0], atol=1e-6)  # True

# A training step compares a batch with rows of the training split, never of the reference.
# The batch's 1,024 rows make 4 blocks of 256: the loss sets no least number of blocks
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
- The least number of 8 blocks is a rule of `Evaluator` and `calibrate`, whose standard errors
  rest on the spread over blocks. The loss returns no standard error and takes any number of
  blocks ([Losses and statistics](../../../../docs/evaluation.md#losses-and-statistics)).

## Reference

[`docs/evaluation.md`](../../../../docs/evaluation.md) holds the exact statements behind this
page, and the docstrings state what each call computes and under which conditions.

| Topic | Exact statements in | Tests |
|---|---|---|
| What a score estimates, its entries, casts and the conditions on the rows | `Evaluator`, `Evaluator.score`, `Evaluator.uniform_score` and `Evaluator.blocked` in [`evaluator.py`](evaluator.py); [Input and output contract](../../../../docs/evaluation.md#input-and-output-contract) | [`test_evaluation.py`](../../../../tests/test_evaluation.py) |
| The record of a result, the estimate of one block, its unbiasedness, its spread and its cost | `Scores`, `blocked_scores`, `unchecked_blocked_scores`, `distance_counts` and `UNIFORM` in [`estimator.py`](estimator.py); [Result records](../../../../docs/evaluation.md#result-records), [M5](../../../../docs/evaluation.md#m5-the-blocked-estimator), [M6](../../../../docs/evaluation.md#m6-the-analytic-uniform-model) and [M7](../../../../docs/evaluation.md#m7-histograms-exact-counting-and-cost) | [`test_evaluation.py`](../../../../tests/test_evaluation.py) |
| How to read a score, a captured share and a standard error | `captured_share` in [`estimator.py`](estimator.py); [What a kernel score measures](../../../../docs/evaluation.md#what-a-kernel-score-measures), [Reading a result](../../../../docs/evaluation.md#reading-a-result) and [Limitations](../../../../docs/evaluation.md#limitations) | [`test_evaluation.py`](../../../../tests/test_evaluation.py) |
| The calibration rule and its record | `calibrate` and `Calibration` in [`evaluator.py`](evaluator.py); [Calibrating the headline](../../../../docs/evaluation.md#calibrating-the-headline) and [M9](../../../../docs/evaluation.md#m9-the-calibration-rule) | [`test_evaluation.py`](../../../../tests/test_evaluation.py) |
| The kernels, their tables and how much each one counts every order | `kernel_profiles`, `kernel_spectrum`, `uniform_kernel_mean`, `kernel_means` and `KravchukSums` in [`kernels.py`](../kernels.py); [Which orders a kernel sees](../../../../docs/evaluation.md#which-orders-a-kernel-sees) and [M1](../../../../docs/evaluation.md#m1-parities-and-walsh-coefficients) to [M4](../../../../docs/evaluation.md#m4-the-battery) | [`test_kernels.py`](../../../../tests/test_kernels.py) |
| The plotting code: scores by order from a `Scores` record, and the eigenvalues of the kernels | `render_by_order` and `render_spectra` in [`examples/evaluation.py`](../../../../examples/evaluation.py); [Plots](../../../../docs/evaluation.md#plots) | |
| The loss on spins and on soft spins | `maximum_mean_discrepancy_loss` in [`functional.py`](../nn/functional.py); [Losses and statistics](../../../../docs/evaluation.md#losses-and-statistics) and [M10](../../../../docs/evaluation.md#m10-the-loss-at-real-distances) | [`test_functional.py`](../../../../tests/test_functional.py) |
| The baselines: what each one is and what its score adds | [Baselines](../models/README.md#baselines); [`docs/baselines.md`](../../../../docs/baselines.md) | [`test_baselines.py`](../../../../tests/test_baselines.py) |

[`examples/evaluation.py`](../../../../examples/evaluation.py) is the long form of this page,
followed by the larger example of `docs/evaluation.md`. It also holds the plotting code, and
`--outdir docs/media` draws the figures of both.
