# Evaluating generative models of spins from their samples

This page is the formal reference of `dwave.plugins.torch.evaluation`: the input and output
contract, the definitions, the formal statements with their proofs, the limitations and the
bibliography. The quick start, with runnable examples and their figures, is the module's README,
[`dwave/plugins/torch/evaluation/README.md`](../dwave/plugins/torch/evaluation/README.md).

A generative model of binary data is often known only through its samples. One example is a
Boltzmann machine, also called an Ising model: a distribution $p(x) \propto e^{-H(x)}$ whose
energy function $H$ has one term per variable and one per coupled pair, sampled by Markov chain
Monte Carlo. Others are a quantum annealer, a device that emits samples of such a model, and any
black box that emits rows of values in $\lbrace -1, +1 \rbrace$ (*spins*). None reports a
likelihood. A single distance between a model's sample and the data then says neither what the
model missed nor whether the gap exceeds sampling noise. `dwave.plugins.torch.evaluation`
answers with *kernel scores*. A kernel score is an unbiased estimate of the squared maximum mean
discrepancy (MMD), a distance between two distributions computed from the pairwise similarities
of their samples. It is taken here between the model's sample and held-out data. The subpackage
reports one score per *interaction order* $k$: the mean squared error of the model's moments of
order $k$. These are means at $k = 1$, pairwise moments at $k = 2$, and so on up to the number
of spins. They are raw moments of the samples, not the couplings of any model. The subpackage
adds one *headline* score that combines the orders, and gives every score a standard error. Use
it to compare trained models or samplers against a test split, to read a model against simple
baselines ([baselines.md](baselines.md)), and, through the same kernels in
`dwave.plugins.torch.nn`, as a differentiable training loss.

## Input and output contract

### Conventions

- **Spins.** A sample is a 2-D tensor of shape `(rows, dim)`: one row per draw, one column per
  spin, every entry exactly `-1.0` or `+1.0`. Convert bits with `2 * bits - 1` first. Zeros,
  soft values and NaN are rejected, never rounded. NumPy arrays and lists are not converted.
- **Profiles.** A *profile* is the code's word for one kernel, stored as its values at the
  Hamming distances `0..dim` (the Hamming distance of two rows is the number of spins on which
  they differ). The *battery* is the fixed set of `dim + 1` kernels, and every result has one
  entry per profile along its first axis. Index 0 is the *headline* kernel. By default it is
  the Gaussian kernel $e^{-d / \sqrt n}$ of the Hamming distance $d$, with $n$ = `dim`. While
  weights `alpha` are held, it is the *alpha row* instead: the `alpha`-weighted sum of the order
  kernels. Index `k` is the *order-$k$ kernel*, for `k = 1..dim`.
- **Scores.** Every score estimates a squared MMD: zero in the population when the model matches
  the data on every order the kernel sees, larger when it does not. The order-$k$ entry lies
  between 0 and 4 in the population. Estimates are unbiased and therefore sometimes negative.
- **Blocks.** Samples are cut into *blocks* of `block_size` consecutive rows, in storage order.
  Block `b` of the reference meets block `b` of every model sample, and the spread of the
  per-block estimates gives the standard error. Nothing is shuffled: permute a sample whose
  storage order is structured before handing it over, for example with
  `sample[torch.randperm(len(sample))]`.
- **Dtype and device.** An `Evaluator` computes in the dtype of its reference, on its device,
  and returns tensors there. The kernel tables are most accurate in `float64`; `float32` works
  with blocks of at most 4,096 rows ([M7](#m7-histograms-exact-counting-and-cost)). Results
  carry no gradient.
- **Preconditions the code cannot check.** Rows within a sample are independent draws of one
  law, the model's sample is independent of the reference, and the storage order carries no
  structure. [Limitations](#limitations) gives the size of each violation.

### `Evaluator`

```text
Evaluator(reference, block_size=4096, alpha=None)
```

| Argument | Accepts | Meaning |
| --- | --- | --- |
| `reference` | floating tensor `(rows, dim)` of spins | The sample every model is scored against, typically a test split. It is held as passed: never copied, cast or moved. |
| `block_size` | integer `>= 2`; default `4096` | Rows per block, $r$. `rows` must be a multiple of it and give at least 8 blocks, so the default needs at least 32,768 rows. |
| `alpha` | `None` (default) or a 1-D tensor of `dim` weights | Kernel weights to hold from the start, for example the `alpha` of a `Calibration`; see the `alpha` property. |

| Attribute or property | Value |
| --- | --- |
| `reference` | The tensor that was passed, the same object. Do not modify it in place: counts computed from it are cached. |
| `dim` | The number of spins, $n$. |
| `block_size`, `num_blocks` | $r$ and $B$ = `rows / block_size`. |
| `alpha` (read, assign) | `None`, or the `(dim,)` weights in force, in the reference's dtype on its device. Assign `None` or a 1-D tensor of `dim` finite, nonnegative weights with at least one positive, of any dtype and on any device. A detached copy is held and nothing is normalized. A rejected assignment leaves the previous weights. The getter returns the held tensor itself; treat it as read-only. |
| `profiles` | The `(dim + 1, dim + 1)` table in force: row `j` is profile `j`, column `d` its value at Hamming distance `d`. Row 0 is `alpha @ profiles[1:]` while weights are held, else the Gaussian kernel. Without weights this is the evaluator's own table, not a copy. |
| `profile_names` | `("gaussian" or "alpha", "order 1", ..., "order dim")`. |

| Method | Returns | Meaning |
| --- | --- | --- |
| `score(xquery)` | `(scores, se)`, two `(dim + 1,)` tensors | Mean and standard error over blocks of the per-block estimates of one model sample against the reference. The standard error is the sample standard deviation (denominator $B - 1$) over $\sqrt B$. |
| `blocked(xqueries)` | `BlockedScores` | The per-block estimates of several models at once. `xqueries` maps a name to a sample or to `UNIFORM`. `scores` has shape `(dim + 1, models, blocks)`. |
| `uniform_score()` | `(scores, se)` as for `score` | The reference against the analytic uniform distribution, over all its blocks. Entry `k` is the data's *Fourier weight* at order $k$, its mean squared order-$k$ moment. Entry 0 is the same baseline for the headline in force at the time of the call. The reference's per-block values are computed once and cached; the weights in force are applied at each call. |
| `calibrate(train, val, ratio=10.0, eps=1e-3, test_blocks=None)` | `Calibration` | Fits weights for the headline on two calibration samples, **holds them** (replacing any weights held), and returns the record. |

Two rules hold for every sample handed to `score`, `blocked` or `calibrate`:

- **Cast and moved.** A sample may be of any floating or integer dtype and on any device. It is
  cast to the reference's dtype and moved to its device, which is exact for spins.
- **Whole blocks.** Its rows must be a multiple of `block_size` and give at least 8 blocks.

Two more hold for the model samples of `score` and `blocked`, not for calibration samples:

- **No more rows than the reference.** A model sample with fewer rows is scored against the
  reference's leading blocks, with a standard error over that many blocks. One with more rows
  is refused.
- **One row count per call.** All samples of one `blocked` call hold the same number of rows.
  `UNIFORM` meets the same blocks as the samples beside it, and every block of the reference
  when it stands alone.

`calibrate` takes two more samples of the data, typically the training and validation splits.
Either may be longer than the reference:

| Argument | Accepts | Meaning |
| --- | --- | --- |
| `train`, `val` | spin matrices with `dim` columns | Calibration samples, blocked like the reference. `train` must hold at least as many rows as `val`. |
| `ratio` | finite number `> 0`; default `10.0` | How many *noise floors* the data's Fourier weight at an order must reach for the order to be *measurable*. The noise floor of an order is the spread of the score of a sample that reproduces the data (field `noise` below). |
| `eps` | number in `(0, 1)`; default `1e-3` | Total weight shared by the orders that are not measurable. |
| `test_blocks` | integer `>= 1`; default `None` | Block count of the sample the weights will score against. `None` means the reference's `num_blocks`. |

### Result records

`BlockedScores` and `Calibration` are frozen dataclasses.

| `BlockedScores` field | Value |
| --- | --- |
| `model_names` | The keys of the mapping, in insertion order. |
| `scores` | A tensor of shape `(profiles, models, blocks)`: entry `[j, i, b]` is the estimate of model `model_names[i]` against reference block `b` under profile `j`. Its mean and standard error over `b` are what `score` returns. |
| `num_blocks`, `block_size` | $B$ and $r$ of this call. |

Every tensor of a `Calibration` is on the reference's device and holds one entry per order
`1..dim`. All are in the reference's dtype except `measurable`, which is boolean. Index `k - 1`
is order $k$: one off from the score tensors, whose index 0 is the headline.

| `Calibration` field | Value |
| --- | --- |
| `alpha` | The weights the evaluator now holds; they sum to 1. Two levels: `(1 - eps) / m` on each of the `m` *measurable* orders and `eps / (dim - m)` on each other order; flat `1 / dim` when no order or every order is measurable. |
| `fourier_weight`, `se` | The calibration data's Fourier weight per order and its standard error: mean and standard error, over the pooled blocks of `train` and `val`, of their per-block scores against the uniform distribution. |
| `noise` | The noise floor per order: the standard deviation over blocks of the first `len(val)` rows of `train` scored against `val`, divided by the square root of `test_blocks`. A sample that reproduces the data's law scores about this far from zero. |
| `measurable` | Boolean mask of the measurable orders: those that pass both the *resolution test*, `fourier_weight - 3 * se > 0`, and the *ratio test*, `noise > 0` and `fourier_weight >= ratio * noise`. |
| `ratio`, `test_blocks`, `floor` | The settings used: `ratio` as passed, the block count the noise floor was scaled to, and `eps` as passed. `floor` is this weight floor, not the noise floor. |
| `effective_floor` | The weight actually shared by the unmeasurable orders: `eps`; `1.0` when no order is measurable; `0.0` when every order is. |
| `shares` | Each order's share of the headline's baseline on the calibration data, `alpha * fourier_weight / (alpha @ fourier_weight)`; NaN when that baseline is not positive. |
| `num_blocks` | The number of pooled calibration blocks, those of `train` plus those of `val`. |

### Estimator functions

`Evaluator` wraps three public units of `dwave.plugins.torch.evaluation` that also work alone.

```text
blocked_scores(x, xqueries, num_blocks, profiles) -> BlockedScores
validate_spin_matrix(sample, name) -> None
UNIFORM
```

- `blocked_scores` scores every model of `xqueries` against the same blocks of the reference
  `x` under any table `profiles` of shape `(K, dim + 1)`, one kernel per row. It takes the
  number of blocks, `num_blocks`, where `Evaluator` takes the rows per block. Here nothing is
  cast: `x`, every sample and `profiles` must share one floating dtype and one device.
  `kernel_profiles` returns `float64` by default, so ask for `dtype=x.dtype` when the samples
  are `float32`. Every sample must have exactly the shape of `x`. `num_blocks` must divide the
  rows and leave at least 2 rows per block; there is no minimum number of blocks. `scores` has
  shape `(K, models, num_blocks)`.
- `validate_spin_matrix` returns `None` for a tensor that is a non-empty 2-D floating matrix of
  entries `-1` or `+1`. For any other tensor it raises `ValueError`, naming the sample as
  `name`.
- `UNIFORM` stands for the uniform distribution wherever a model sample is expected. It is the
  one instance of the marker class `Uniform`, and is scored in closed form, without a sample
  ([M6](#m6-the-analytic-uniform-model)).

### Kernels

`dwave.plugins.torch.kernels` holds the tables and their differentiable counterparts.

| Function | Returns | Meaning |
| --- | --- | --- |
| `kernel_profiles(dim, dtype=torch.float64, device=None)` | `(dim + 1, dim + 1)` tensor | The battery as a table: row 0 the Gaussian kernel $e^{-d / \sqrt n}$, row `k` the order-$k$ kernel, column `d` the value at Hamming distance `d`. `dim >= 1`. `dtype` must be floating (not checked). |
| `uniform_kernel_mean(profiles)` | 0-d tensor, or `(K,)` for a `(K, dim + 1)` stack | A kernel's mean against the uniform distribution: 0 for every order row, $((1 + e^{-1 / \sqrt n}) / 2)^n$ for the Gaussian row. |
| `kernel_means(distances, dim, alpha=None)` | `(dim + 1, ...)` tensor | The mean of every profile over the last axis of real-valued distances of shape `(..., E)`, `E >= 1`. Entry 0 is the Gaussian mean, or the `alpha` combination of the order means. Differentiable in `distances`. |
| `KravchukSums.apply(d, dim)` | `(dim + 1, ...)` tensor | A `torch.autograd.Function`: for `d` of shape `(..., E)`, the sums over the last axis of the order kernels at real distances, row 0 being the constant kernel 1. The name is that of the Kravchuk polynomials, the profiles of the order kernels ([M2](#m2-kernels-of-the-hamming-distance)). Its backward pass uses memory that does not grow with `dim` ([M11](#m11-kravchuksums-the-backward-pass-is-exact)). |

`kernel_means` and `KravchukSums` validate nothing about `distances`: they expect values in
`[0, dim]` in a floating dtype. `kernel_means` casts `alpha` to the dtype of the distances and
moves it to their device. The snippets of this page run in order in one session: each may use
the names that the earlier ones define.

```python
import torch
from dwave.plugins.torch.kernels import KravchukSums, kernel_means

dim = 16
d = torch.tensor([[0.0, 2.0, 5.5], [16.0, 1.0, 1.0]], dtype=torch.float64, requires_grad=True)
sums = KravchukSums.apply(d, dim)                     # (17, 2): sums over the last axis
means = kernel_means(d, dim)                          # (17, 2): entry 0 the Gaussian mean
print(torch.allclose(means[1:], sums[1:] / 3))        # True
```

### Losses and statistics

The same battery is available as differentiable objectives. Each returns one estimate per
profile, so a scalar loss is one entry, usually `[0]`, or a combination of entries.

| Callable | Inputs | Returns |
| --- | --- | --- |
| `nn.functional.maximum_mean_discrepancy_loss(x, y, alpha=None, block_size=None)` | `x` of shape `(n_x, dim)` and `y` of shape `(n_y, dim)`: floating, finite, entries in `[-1, 1]`, at least 2 rows each | `(dim + 1,)` tensor, differentiable in `x` and `y` |
| `nn.MaximumMeanDiscrepancyLoss(alpha=None, block_size=None)`, called as `loss(x, y)` | as the function | as the function |
| `nn.SquaredMMD(alpha=None)`, called as `statistic(spins, reference)` | `spins` of shape `(..., samples, dim)` with at least 2 samples; `reference` of shape `(R, dim)` or `(..., R, dim)` with `R >= 2` | `(..., dim + 1)` tensor |
| `SquaredMMD.leave_one_out(spins, reference)` | as above with at least 3 samples | `(..., samples, dim + 1)`: the statistic of all samples but one, for every sample |

- **Hard and soft spins.** Entries may be hard spins or *soft* spins anywhere in `[-1, 1]`, such
  as a `tanh` output. On hard spins every entry is the unbiased estimate, equal to what
  `blocked_scores` returns for the same rows when the two samples have equal row counts. On soft
  spins every entry is a smooth extension. Only the Gaussian headline, the order-1 entry (from
  2 spins on) and the order-2 entry (from 4 spins on) are still squared MMDs there
  ([M10](#m10-the-loss-at-real-distances)).
- **`alpha`.** `None` keeps the Gaussian headline. A 1-D tensor of `dim` finite, nonnegative
  weights with at least one positive makes entry 0 their combination of the order entries.
  The weights need not match the samples in dtype or device (*Dtype and device* below), so the
  weights that an evaluator calibrated serve as they are. The two modules hold the weights as a
  buffer named `alpha`: it moves with `.to()` and is saved in `state_dict()`. Its length is
  checked at the first call. A module built without weights has no such buffer, so build it
  with weights of the right length before `load_state_dict`.
- **`block_size`.** `None` scores all rows as one block; the two row counts may then differ. An
  integer `>= 2` that divides the common row count cuts both samples into blocks, scores block
  against block and averages, as `Evaluator.score` does. Work and memory then grow with
  `rows * block_size` instead of `rows ** 2`.
- **Dtype and device.** The two samples (`x` and `y`, or `spins` and `reference`) may differ in
  floating dtype. The computation and the result are in the wider of the two dtypes, so the
  `float32` spins of a sampler meet `float64` data as they are. At each call `alpha` is cast to
  that dtype and moved to the samples' device. The two samples must be on one device.
- **Rounding.** `nn.functional.straight_through_spins(x)` turns finite soft spins of any shape
  into hard spins of the same shape and dtype: `+1` where `x >= 0`, `-1` elsewhere. Its backward
  pass treats the rounding as the identity. It validates nothing: a non-finite entry comes out
  as NaN, which the losses then reject.

`SquaredMMD` is a statistic for `nn.functional.expectation(graph, spins, statistic, *inputs,
linear=None, quadratic=None)` and for the layer `nn.Ising(nodes, edges, statistic=None)`, called
as `layer(linear, quadratic, spins, *inputs)`. Both return `statistic(spins, *inputs)` and attach
a gradient of its expectation with respect to the biases of the Ising model that produced
`spins` ([M12](#m12-the-leave-one-out-gradient)). The biases are one `linear` term per spin and
one `quadratic` term per edge of a graph. `graph` is either a model that holds its own biases,
such as a `GraphRestrictedBoltzmannMachine`, or a bare graph or `Ising` layer together with
`linear=` and `quadratic=`. With `SquaredMMD` the one further input is the reference sample,
`spins` needs at least 3 samples per model, and the output has `dim + 1` entries per model.
`nn.functional.leave_one_out(statistic, spins, *inputs)` returns the leave-one-out values on
their own: it calls the statistic's `leave_one_out` method when there is one and re-evaluates
the statistic per sample otherwise.

### Plots

`dwave.plugins.torch.evaluation.visualize` needs matplotlib and is imported explicitly. Both
functions return a `matplotlib.figure.Figure` built without pyplot; save one with
`figure.savefig(path, dpi=150)`. Tensors on any device and NumPy arrays are accepted.

| Function | Draws |
| --- | --- |
| `plot_fourier_weights(evaluator, results, title=None, max_order=None, linthresh=None)` | Orders on the horizontal axis and the order-$k$ entries on the vertical one: `evaluator.uniform_score()` in dark grey, labelled "data vs uniform", then one line per model of `results`, a mapping from a label to that model's `(scores, se)` pair. At most 4 models, drawn in listing order in blue, vermillion, green and pink with distinct line styles. Bars span $\pm 2$ standard errors. `max_order` truncates the orders, and `title` replaces the default title. The headline, entry 0, is not drawn. |
| `plot_kernel_spectra(dims=(48,), max_order=32, title=None, linthresh=1e-16)` | One panel per dimension: the price that the Gaussian kernel and the order kernels put on a mismatch at each order ([Which orders a kernel sees](#which-orders-a-kernel-sees)). It needs no data. |

Both vertical axes are *symmetric-log*: logarithmic above the threshold `linthresh`, linear in
the shaded band around zero. `plot_fourier_weights` defaults the threshold to the smallest
$\pm 2$ standard-error half-width on display. An estimate below the band is drawn on its lower
edge, and the footnote counts such estimates. The function reads only `dim`, `uniform_score()`,
`reference` and `num_blocks` from the evaluator.

### Errors and warnings

Every violated argument raises `ValueError` unless the table says otherwise. Messages name the
offending sample by its key in the mapping, and `score` names its sample `xquery`.

| Condition | Raised by |
| --- | --- |
| A sample is not a non-empty 2-D matrix, or holds an entry other than $\pm 1$ | `Evaluator`, `score`, `blocked`, `calibrate`, `blocked_scores`, `validate_spin_matrix` |
| A reference, or any sample of `blocked_scores`, is not of a floating dtype | `Evaluator`, `blocked_scores`, `validate_spin_matrix` |
| `block_size < 2` | `Evaluator` |
| Rows are not a whole number of blocks, or give fewer than 8 blocks | `Evaluator`, `score`, `blocked`, `calibrate` |
| The dtype cannot count `dim` or `block_size ** 2` exactly (`float32` with a block above 4,096 rows) | `Evaluator`, `blocked_scores` |
| `alpha` is not a 1-D tensor of `dim` finite, nonnegative weights with one positive | `Evaluator`, the `alpha` setter, `kernel_means`, the losses, `SquaredMMD` |
| A sample has another number of columns than the reference | `score`, `blocked`, `calibrate` |
| A sample has more rows than the reference, or another row count than the samples before it; the mapping is empty | `score`, `blocked` |
| `ratio` not finite and positive; `eps` outside `(0, 1)`; `test_blocks < 1`; `train` shorter than `val` | `calibrate` |
| `profiles` is not `(K >= 1, dim + 1)`; a sample's shape differs from that of `x`; the mapping is empty; `num_blocks < 1`, not a divisor of the rows, or leaving 1 row per block | `blocked_scores` |
| `dim < 1` | `kernel_profiles` |
| `profiles` is not 1-D or 2-D with at least 2 columns | `uniform_kernel_mean` |
| A sample is not floating, not finite or outside `[-1, 1]` | the losses, `SquaredMMD` |
| `x` or `y` is not 2-D, holds under 2 rows, or the widths differ; `block_size` is under 2, does not divide the rows, or the row counts differ under it | `maximum_mean_discrepancy_loss`, `MaximumMeanDiscrepancyLoss` |
| Fewer than 2 samples (3 for `leave_one_out`, hence for `expectation`), fewer than 2 reference items, or different spin counts | `SquaredMMD` |
| More than 4 models; a result that is not two `(dim + 1,)` arrays; `max_order < 1`; `linthresh` not positive; `dims` not integers `>= 1` | the plots |
| No order is measurable: `RuntimeWarning`, and flat weights are held | `calibrate` |
| `x`, a sample or `profiles` differs from the others in floating dtype or in device: `RuntimeError`, raised inside torch | `blocked_scores` |
| The two samples are on different devices: `RuntimeError`, raised inside torch | the losses, `SquaredMMD` |
| A NumPy array or a list where a sample is expected: `AttributeError` (`TypeError` from `straight_through_spins`) | every function except the plots |
| `statistic` is not callable, or biases are missing for a graph that holds none: `TypeError` | `expectation` |

When `calibrate` raises, the weights held are unchanged.

## What a kernel score measures

A distribution of $n$ spins is fully described by its *moments*: the expectations of products of
spins, $\mathbb E[x_i]$ at order 1, $\mathbb E[x_i x_j]$ at order 2, and so on, with
$\binom{n}{k}$ moments at order $k$. The order-$k$ score is the average, over those moments, of
the squared difference between the model's moment and the data's. It answers one question per
order: does the model reproduce the data's statistics at this interaction order, and if not, by
how much?

A score has no meaning on its own scale. It is read against two yardsticks:

1. **The data's own weight**, `uniform_score()[k]`: the mean squared order-$k$ moment of the
   data, called its *Fourier weight* at order $k$. A model with no structure at order $k$ scores
   exactly this much in expectation, so it is the scale of "captured nothing".
2. **The noise floor**: the spread, around zero, of the score of a sample that reproduces the
   data's law. Scoring a second held-out split of the data as if it were a model shows it
   directly, and `Calibration.noise` estimates it per order. The standard error of a model that
   misfits is a different number, usually a larger one. A model whose score lies within the
   floor has captured all the structure this sample size can resolve.

The figures of this page come from `examples/evaluation.py`, run as
`python examples/evaluation.py --outdir docs/media`. The script runs the README's example first
and then the example of this page. Its data are samples of a *teacher*: a
Boltzmann machine on a random 4-regular graph of 48 nodes with random biases. Every row comes
from its own Markov chain, run for 1,000 sweeps (updates of every spin). An evaluator holds a
test split of 8,192 rows in 16 blocks of 512 and scores four candidates of 8,192 rows each:

- independent spins at the data's means, labelled *independent Bernoulli*, and the dichotomized
  Gaussian, a baseline matched to the data's means and pairwise moments (both are described in
  [baselines.md](baselines.md));
- a *student*, a Boltzmann machine on the teacher's graph after only 25 steps of persistent
  contrastive divergence, a sampling-based training method; it is under-trained on purpose;
- a fresh sample of the teacher itself, which shows the noise floor.

![Line chart with a symmetric-log vertical axis: Fourier weight at interaction orders 1 to 48 for the data against the uniform distribution and for four candidates against the data. The data's line is highest at orders 1 and 2 and falls steeply into a shaded band around zero near the middle orders. The independent-Bernoulli line starts far below it at order 1 and lies on or just below it from order 3 on. The student's line runs below the data's line at low orders and joins it in the teens. The dichotomized-Gaussian line stays far below both until it reaches the band. The teacher's line alternates in sign up to order 7, then lies below zero until about order 15 and above zero from about order 17 to order 47. From about order 30 on, all five lines climb together out of the band, by up to three decades at order 48, with single points dropping to the bottom of the chart and with error bars that reach from the bottom of the chart to above the points.](media/fourier_weights.png)

*Figure 1. Fourier weight by interaction order for the example's 48 spins (`fourier_weights.png`).
Dark grey: the data's own weight, `uniform_score()`. The other four lines are the candidates' `score()`,
mean squared errors against the data drawn on the same axis. The figure's text calls a moment a
Walsh coefficient ([M1](#m1-parities-and-walsh-coefficients)). Bars span $\pm 2$ standard errors
over the 16 blocks. The axis is logarithmic above the shaded band and linear inside it, and
estimates below the band are drawn on its lower edge. The data's weight falls steeply with the order
and, as the example prints, clears three standard errors at 22 of the 48 orders. Beyond the middle
orders nothing is resolved: the bars reach down through the band. The common climb toward order 48
is that noise growing, because the average runs over ever fewer moments there; it is not weight
returning at the top orders. Entries at different orders are computed from the same pairs of rows
and are positively correlated. A long run of one sign, such as the teacher's above order 17, is
therefore far less evidence than thirty independent estimates of that sign would be.*

The figure shows what the two yardsticks are for. From order 3 on, the independent model's line is
hard to tell from the data's line on this axis: it captured 13% at order 3 and almost nothing beyond
([next section](#reading-a-result)). The teacher's own sample has no misfit by construction: its
line is noise at every order, and its bars show the size of the noise floor. The student lies in
between at low orders and merges with the data's line at higher ones. `plot_fourier_weights` draws
such a figure from an evaluator and its results, and `plot_kernel_spectra`, which needs no data,
draws figures like Figure 3 below ([Plots](#plots)).

A kernel score certifies a mismatch, never an equality, and it measures fit to the data's law,
not novelty. [Limitations](#limitations) lists what a score cannot show.

Where this page speaks of *the toy*, it means a second, smaller example: the law of the
following snippet, with its three splits and its reference. The simulations of
[M5](#m5-the-blocked-estimator) and the draws of [M9](#m9-the-calibration-rule) use it.

```python
import torch
from dwave.plugins.torch.evaluation import Evaluator

dim = 16
pattern = torch.where(torch.rand(dim) < 0.5, -1.0, 1.0)


def draw(rows, flip=0.2, plus=0.7):
    """Rows of the toy law: +pattern or -pattern, then each spin flipped at rate `flip`."""
    sign = torch.where(torch.rand(rows, 1) < plus, 1.0, -1.0)
    noise = torch.where(torch.rand(rows, dim) < flip, -1.0, 1.0)
    return (sign * noise * pattern).double()       # (rows, dim) float64, every entry -1.0 or +1.0


train, val, test = draw(8192), draw(2048), draw(4096)  # three independent splits of the data
evaluator = Evaluator(test, block_size=256)            # the reference: 16 blocks of 256 rows
```

The toy law has closed-form moments, so every estimate has a known target. Each row is
a fixed random pattern (with probability `plus` = 0.7) or its negation, and every spin is then
flipped independently with probability `flip` = 0.2. The mean squared moment of order $k$ is
$0.36^k$ for even $k$ and $0.16 \cdot 0.36^k$ for odd $k$.

## Reading a result

Three readings turn the entries of `score` and `uniform_score` into statements about a model.

**Signal against noise.** `scores[k] / se[k]` says by how many standard errors the model's misfit at
order $k$ stands above zero. For its upper tail, Student's $t$ with $B - 1$ degrees of freedom is a
conservative guide. In every simulated setting of [M5](#m5-the-blocked-estimator) a perfect model
exceeded 3 less often than that $t$ does: in 0.1% to 0.3% of its entries at 16 blocks, and in 0.3%
to 0.8% at 8 blocks. Negative estimates are part of a perfect model's behavior. An unbiased estimate
of a quantity that is zero cannot stay above zero, and about half of a perfect model's entries came
out negative in those simulations. Clipping at zero would bias every average, so nothing is clipped.

**Captured fraction.** `1 - scores[k] / data[k]`, with `data` from `uniform_score()`, is 1 for a
model that reproduces every order-$k$ moment and 0 for a model with none. It is negative when
the model's moments are farther from the data's than zero is, for example with the wrong sign.
It is not linear in the strength of the structure: a model whose moments are all half the data's
captures $1 - (1 - 1/2)^2 = 0.75$. Read it only where `data[k]` stands many standard errors
above zero; elsewhere it is a ratio of two noises.

**Normalized headline.** `scores[0] / data[0]` is the fraction of the data's distance from the
uniform distribution that the model left unexplained, under the headline kernel. One minus it
is the headline's captured fraction. A headline has no unit of its own, so report one of these
two ratios and say which.

![Line chart of the same five series restricted to interaction orders 1 to 12. The data's line and the independent-Bernoulli line nearly coincide from order 3 on, after the independent line starts far lower at order 1. The student's line runs below them and closes most of the gap by order 12. The dichotomized-Gaussian line lies far below the data's line at every order. The teacher's line jumps between points above the shaded band at orders 1, 3 and 5 and points at the bottom of the chart at orders 2, 4 and 6, then stays inside the band; its error bars reach the bottom of the chart at every order.](media/fourier_weights_low.png)

*Figure 2. The first 12 orders of Figure 1 (`fourier_weights_low.png`), where the data carry
most of their weight. The student's gap to the data's line narrows as the order grows, the
dichotomized Gaussian stays far below it, and the teacher's bars include zero at every order.*

The example prints the captured fractions behind Figure 2, at five orders and for the Gaussian
headline:

| Candidate | $k = 1$ | $k = 2$ | $k = 3$ | $k = 4$ | $k = 6$ | Gaussian headline, captured |
| --- | --- | --- | --- | --- | --- | --- |
| independent Bernoulli | 0.992 | 0.174 | 0.133 | 0.021 | 0.002 | 0.379 |
| dichotomized Gaussian | 0.994 | 0.997 | 0.959 | 0.983 | 0.963 | 0.989 |
| student, 25 steps | 0.960 | 0.824 | 0.761 | 0.612 | 0.435 | 0.828 |
| the teacher | 0.987 | 1.001 | 0.984 | 1.002 | 1.004 | 0.995 |

The printout carries no uncertainties. The bars of Figure 2 carry them for the orders, and the
teacher's values there differ from 1 by less than its bars. Two rows show what a captured
fraction does not mean. The
independent model captures 17% at order 2 without modelling any interaction, because moments
are raw products: a law with nonzero means has nonzero moments at every order. The dichotomized
Gaussian is built from means and pairwise moments only, yet captures about 96% to 98% at orders
3, 4 and 6 of this teacher. Much of this data's high-order weight thus follows from its
low-order structure. A candidate's high-order entries therefore count as evidence of learned
high-order structure only where they beat such baselines.

**What a standard error is, and is not.** It is the standard error of the mean of $B$
independent block estimates. It covers the sampling noise of the reference rows and of the
model's rows, for this model as it stands. It does not cover the variation between training
runs or sampler settings. It rests on $B - 1$ degrees of freedom, at least 7. The errors of two
models scored against one reference are not independent, so compare two models through their
per-block difference ([Blocks and paired comparisons](#blocks-and-paired-comparisons)). Near a
match the block estimates are skewed, and `scores / se` is then a descriptive signal-to-noise
ratio, not a Student $t$ statistic. The entries of one result are also correlated with each
other, strongly so in the toy ([M5](#m5-the-blocked-estimator)). A run of entries of one sign
is therefore not as many independent pieces of evidence as it has entries. With `dim + 1`
entries on one page, some exceed 2 standard errors by chance.

## Which orders a kernel sees

Every kernel of the battery weighs the interaction orders in its own way, and a score can only
report a mismatch at an order its kernel weighs. In formulas, a squared MMD is a sum
$\sum_j \lambda_j E_j$ ([M3](#m3-the-maximum-mean-discrepancy-and-proper-scores)). Here $E_j$ is
the *mismatch energy* at order $j$, the sum of the squared moment differences of that order.
The number $\lambda_j \ge 0$ is the kernel's *eigenvalue* at order $j$: the price it puts on one
unit of mismatch energy there.

- An **order-$k$ kernel** has a single nonzero eigenvalue, at order $k$. Its score is exactly
  the order-$k$ entry discussed above, and it is blind to every other order by design.
- The **Gaussian kernel** $e^{-d / \sqrt n}$, the default headline, has a positive eigenvalue at
  every order. The eigenvalues fall geometrically: each is $1 / \tanh(1 / (2 \sqrt n))$ times
  smaller than the one below, a factor of 13.9 at 48 spins and of 138.6 at 4,800.
- The **alpha row** has the eigenvalue $\alpha_k / \binom{n}{k}$ at order $k$, set by the
  weights `alpha` that you give it or that `calibrate` fits
  ([Calibrating the headline](#calibrating-the-headline)).

![Two panels, for 48 and for 4,800 spins, of the normalized eigenvalue of a kernel at interaction orders 1 to 32, on a symmetric-log axis from 1 down to 1e-16. A dotted line labelled order k stays at 1 at every order. A dash-dot line for the Gaussian kernel starts near 1 at order 1 and falls as a straight line, reaching the shaded band at zero near order 15 in the left panel and near order 9 in the right panel, where it stays.](media/kernel_spectra.png)

*Figure 3. The eigenvalue of each fixed kernel at each order, divided by the kernel's sum of
eigenvalues over the orders (`kernel_spectra.png`), at 48 and at 4,800 spins. The order kernels
form the dotted unit line: each has its whole sum at its own order, and the end labels mark the
first and the last order kernel drawn. The Gaussian kernel's eigenvalues fall geometrically and
drop below $10^{-16}$, the resolution of double precision, after order 14 at 48 spins and after
order 8 at 4,800 spins. The figure's own text uses the code's words. A kernel's "Walsh
spectrum" is its eigenvalues over the orders, and the "order ladder" is the set of order
kernels. The "band size" of an order is its number $\binom{n}{j}$ of moments, and its "spectral
mass" is its eigenvalue times that number. The "knee" is the last order above the threshold.*

Figure 3 prices one unit of mismatch energy. How much energy a mismatch has at an order is a
second matter. An order holds $\binom{n}{j}$ moments, so a mismatch spread evenly over all
moments has most of its energy at the middle orders. The kernel's response to it at order $j$
is the eigenvalue times $\binom{n}{j}$. At 48 spins the two views roughly agree that the
Gaussian headline is a low-order summary. Order 1 holds 93% of the eigenvalue sum, and the
response to a spread-out mismatch peaks at order 3, with 13% at order 1. At 4,800 spins they
disagree. Order 1 holds 99% of the eigenvalue sum, while the response to a spread-out mismatch
is centered near order 34 ([M4](#m4-the-battery)). What the Gaussian headline responds to thus
depends on the dimension and on how a mismatch is spread over the moments. The per-order
entries do not have this dependence, which is why every result carries them.

## Blocks and paired comparisons

The evaluator cuts the reference once and scores every model against the same blocks. Scoring
several models in one `blocked` call returns the per-block estimates, from which any comparison
between models inherits a standard error of its own. The README works an example:
[Compare two models on the same blocks](../dwave/plugins/torch/evaluation/README.md#compare-two-models-on-the-same-blocks).

Sharing the blocks is deliberate. The reference's own contribution to a block estimate cancels
exactly in a per-block difference, so a gap between two similar models is resolved sooner than
their separate standard errors suggest ([M5](#m5-the-blocked-estimator)).

Choosing `block_size` trades three things. Larger blocks lower the noise floor, which scales as
$1 / \sqrt{\text{rows} \cdot r}$. They also raise the cost, which grows as
$\text{rows} \cdot r \cdot n$, and they leave fewer blocks for the standard error. The evaluator
accepts no fewer than 8 blocks, and this page uses 16: with 8, the ratio `scores / se` of a
perfect model has heavier tails ([M5](#m5-the-blocked-estimator)).

## Calibrating the headline

The Gaussian headline's balance between orders is fixed by the dimension, not by the data. The
alternative is an alpha row fitted by `calibrate`. It puts equal weights on the orders at which
a sample of the reference's size can tell a model that misses the order from one that
reproduces it. All other orders share a small remainder. The README works an example:
[Calibrate the headline](../dwave/plugins/torch/evaluation/README.md#calibrate-the-headline).

The rule works order by order ([M9](#m9-the-calibration-rule)). An order is *measurable* when
the data's Fourier weight there, which is what a model that misses the order would score, is
itself distinguishable from zero and stands at least `ratio` noise floors above zero. The
measurable orders share the total `1 - eps` of the `alpha` weights equally. The other orders
share `eps`, so that no order is switched off.

Three properties matter in use:

- **The reference's rows are never read.** The weights depend on `train`, `val` and the block
  counts alone. A kernel chosen from the rows it later scores is biased toward what those rows
  happen to show, and unbiasedness is lost ([M5](#m5-the-blocked-estimator) measures the
  effect). For the same reason, report scores only against references that the calibration did
  not read, never against `train` or `val`. A training loss is an objective, not a reported
  score, and may be computed against `train` under these weights.
- **The calibrated headline is a plain average.** Its score is the `alpha`-weighted mean of the
  per-order entries, so it adds no information to them. `shares` tells where its baseline lives:
  in the toy, about 61% at order 2 and 27% at order 1.
- **Fit once, then reuse.** Orders that barely pass or fail a test flip between calibrations (order
  6 of the toy is measurable in most draws, order 5 in few). Save the `alpha` of the returned
  `Calibration` and pass it to every evaluator and loss that should share the kernel. The tests
  are made at the evaluator's `block_size`: at another block size the weights are still valid
  weights, but no longer the rule's answer.

In the example, 16 of the 48 orders are measurable, each with weight 0.062. The unexplained
fractions `scores[0] / data[0]` under that headline are 0.546 for independent Bernoulli, 0.175
for the student, 0.013 for the dichotomized Gaussian and 0.006 for the teacher's own sample.

## Scoring with your own kernels

`blocked_scores` accepts any stack of profiles: rows of `kernel_profiles`, a Gaussian kernel of
another width, or a combination of order kernels. It is the estimator without the evaluator's
conveniences, so it casts nothing and caches nothing. The README works an example:
[Score with your own kernels](../dwave/plugins/torch/evaluation/README.md#score-with-your-own-kernels).

A custom profile gives a proper score ([M3](#m3-the-maximum-mean-discrepancy-and-proper-scores))
only if its eigenvalues $\lambda_j$ are nonnegative at every order $j \ge 1$.
[M2](#m2-kernels-of-the-hamming-distance) gives the formula to compute them.

## Training with the same kernels

The battery doubles as a loss. `maximum_mean_discrepancy_loss` takes two samples and returns the
same `dim + 1` estimates with gradients to both, so a generator can be trained on one entry and
monitored on the others. Which entry to train on depends on what the generator emits. On soft
spins, such as a `tanh` output, only the Gaussian headline and the entries of orders 1 and 2 are
still squared MMDs, the last one from 4 spins on ([M10](#m10-the-loss-at-real-distances)).
Every other entry is a kernel score at hard spins only. So is an alpha headline with weight on
an order above 2, which every calibrated headline has. For those, round the soft spins with
`nn.functional.straight_through_spins`: the loss then takes the exact estimate as its value,
and the backward pass treats the rounding as the identity.

A model that only emits samples, such as a Boltzmann machine or an annealer, has no path for
that gradient. `expectation` supplies one: it returns the statistic of the samples and attaches
a *score-function* gradient, which needs the samples and their energies but no derivative
through the sampler. The *score* of that name is the gradient of a log-probability; it is
unrelated to kernel scores. `SquaredMMD` is the statistic that makes this the gradient of the
expected kernel score.

The `schedule` of a `BlockSampler` lists, for each sweep, the *inverse temperature* $\beta$ of
the law $e^{-\beta H}$ it samples from. The gradient assumes samples at $\beta = 1$
([Limitations](#limitations)). The reference of `SquaredMMD` may itself be soft and receives an
ordinary gradient, so an encoder that produces the reference and a Boltzmann machine that
produces the samples can be trained by one loss.

The README of `dwave.plugins.torch.nn` walks through both routes with code, from
[Train against data with the MMD](../dwave/plugins/torch/nn/README.md#train-against-data-with-the-mmd)
on. This module's README shows the loss under calibrated weights:
[Train with the same kernels](../dwave/plugins/torch/evaluation/README.md#train-with-the-same-kernels).

## Methods

| Symbol | Meaning |
| --- | --- |
| $n$ | the number of spins, `dim` |
| $x, y$ | spin vectors in $\lbrace -1, +1 \rbrace^n$ |
| $P$, $Q$, $U$ | the data's distribution, the model's, and the uniform one |
| $X, X'$ and $Y, Y'$ | independent draws of $P$ and of $Q$ |
| $d$, $d_H(x, y)$ | a Hamming distance |
| $r$, $B$ | rows per block, `block_size`, and number of blocks, `num_blocks` |
| $[A]$ | 1 when the statement $A$ holds, 0 otherwise |

### M1. Parities and Walsh coefficients

The *parity function* of a subset $S$ of the spins is the product $\chi_S(x) = \prod_{i \in S} x_i$,
with $\chi_\emptyset = 1$; its *order* is the size $\lvert S \rvert$. Parities are also called
Walsh characters. They multiply by symmetric difference, $\chi_S \chi_T = \chi_{S \triangle T}$,
and a non-empty parity averages to zero under $U$. Hence the $2^n$ parities are orthonormal under
$U$, $\mathbb E_U[\chi_S \chi_T] = [S = T]$, and every function of $n$ spins is a unique
combination of them. This expansion is *Walsh-Fourier analysis*: a Fourier series with parities
in place of sines.

The *Walsh coefficient* of a distribution $P$ at $S$ is the moment
$\hat P(S) = \mathbb E_P[\chi_S(X)]$. The coefficients determine the distribution,

$$
P(x) = 2^{-n} \sum_{S} \hat P(S) \chi_S(x),
$$

with $\hat P(\emptyset) = 1$ for every $P$ and $\hat U(S) = 0$ for every non-empty $S$. The
*Fourier weight* of $P$ at order $k$ is, in this package, the mean of $\hat P(S)^2$ over the
$\binom{n}{k}$ subsets of size $k$. The weight at degree $k$ of [reference 2](#references) is
the sum of those squares, $\binom{n}{k}$ times this mean.

### M2. Kernels of the Hamming distance

A kernel $\kappa(x, y) = f(d_H(x, y))$ that depends on two spin vectors only through their
Hamming distance $d_H$ is called *Hamming-isotropic* in the code, and the vector
$f = (f(0), \dots, f(n))$ is its *profile*.

**Kravchuk polynomials.** For two vectors at distance $d$, the product $\chi_S(x) \chi_S(y)$ is
$+1$ when an even number of the coordinates in $S$ differ and $-1$ otherwise. Summing over the
subsets of size $k$, and counting those with $i$ differing coordinates, gives a function of $d$
alone, the *Kravchuk polynomial* of degree $k$:

$$
K_k(d) = \sum_{\lvert S \rvert = k} \chi_S(x) \chi_S(y) = \sum_{i=0}^{k} (-1)^i \binom{d}{i} \binom{n - d}{k - i}.
$$

The battery uses the normalized form $R_k(d) = K_k(d) / \binom{n}{k}$, the average agreement of
the order-$k$ parities. It satisfies $R_k(0) = 1$ and $\lvert R_k(d) \rvert \le 1$ at every
integer distance.

**Orthogonality.** For a fixed $x$ and a uniform $Y$, the distance $d_H(x, Y)$ follows the
binomial law with $n$ trials of probability $1/2$, $b(d) = \binom{n}{d} 2^{-n}$. Expanding
$K_j K_k$ into parities and using their orthonormality gives

$$
\sum_{d=0}^{n} b(d) R_j(d) R_k(d) = \frac{[j = k]}{\binom{n}{k}}.
$$

**Spectrum.** The $n + 1$ functions $R_0, \dots, R_n$ are therefore a basis of the profiles.
Every profile expands as $f = \sum_j \lambda_j K_j$ with

$$
\lambda_j = \sum_{d=0}^{n} b(d) f(d) R_j(d),
$$

and substituting the definition of $K_j$ turns the expansion into

$$
\kappa(x, y) = \sum_{S} \lambda_{\lvert S \rvert} \chi_S(x) \chi_S(y).
$$

The parities are thus the eigenfunctions of every Hamming-isotropic kernel, with one eigenvalue
$\lambda_j$ per order: the kernel's *Walsh eigenvalue* at order $j$, or its *spectrum* over the
orders. The eigenvalue $\lambda_0 = \sum_d b(d) f(d)$ is the kernel's mean against the uniform
distribution, which `uniform_kernel_mean` computes.

### M3. The maximum mean discrepancy and proper scores

Assume every $\lambda_j \ge 0$ and let $\varphi(x)$ be the vector with one entry
$\sqrt{\lambda_{\lvert S \rvert}} \chi_S(x)$ per subset $S$. Then $\kappa(x, y)$ is the inner
product of $\varphi(x)$ and $\varphi(y)$. The *kernel mean embedding* of a distribution is its
mean feature vector $\mu_P = \mathbb E_P[\varphi(X)]$, whose entries are
$\sqrt{\lambda_{\lvert S \rvert}} \hat P(S)$. The maximum mean discrepancy
([reference 1](#references)) is the distance between two embeddings:

$$
\mathrm{MMD}^2_\kappa(P, Q) = \lVert \mu_P - \mu_Q \rVert^2 = \mathbb E \kappa(X, X') + \mathbb E \kappa(Y, Y') - 2 \mathbb E \kappa(X, Y) = \sum_{j=1}^{n} \lambda_j E_j,
$$

$$
E_j = \sum_{\lvert S \rvert = j} \bigl( \hat P(S) - \hat Q(S) \bigr)^2 .
$$

$E_j$ is the mismatch energy at order $j$. The order-0 term is absent because
$\hat P(\emptyset) = \hat Q(\emptyset) = 1$, so $\lambda_0$ never matters. The last equality
holds for any real $\lambda_j$, by expanding the three expectations with the spectrum of M2.

**Why this is a proper way to compare.** Consider the *scoring rule* that charges a model $Q$,
at one observation $x$, the amount $s(Q, x) = \mathbb E \kappa(Y, Y') - 2 \mathbb E \kappa(x, Y)$.
Its expectation over the data is
$\mathbb E_P[s(Q, X)] = \mathrm{MMD}^2_\kappa(P, Q) - \mathbb E \kappa(X, X')$, and the last term
does not involve $Q$. The squared MMD, whose estimates this page calls kernel scores, is thus
the expected charge up to a constant. A scoring rule is *proper* when no model has a better
expected charge than the data's own law. That holds here whenever $\lambda_j \ge 0$ for all
$j \ge 1$, since then $\mathrm{MMD}^2 \ge 0$ with equality at $Q = P$. The rule is *strictly
proper* when the data's law is the only minimizer. That holds when $\lambda_j \gt 0$ for all
$j \ge 1$: a zero MMD then forces every Walsh coefficient of $Q$ to equal that of $P$, hence
$Q = P$ by M1. A kernel with this property is called *characteristic*. A proper score cannot be
improved by moving a model away from the data; a strictly proper one is minimized by the truth
alone.

### M4. The battery

| Kernel | Profile $f(d)$ | Eigenvalue $\lambda_j$ | Squared MMD | Proper |
| --- | --- | --- | --- | --- |
| order $k$ | $R_k(d)$ | $[j = k] / \binom{n}{k}$ | $E_k / \binom{n}{k}$ | yes; blind to every order but $k$ |
| Gaussian | $e^{-d / \sqrt n}$ | $\lambda_0 \rho^j$ | $\lambda_0 \sum_j \rho^j E_j$ | strictly |
| alpha row | $\sum_k \alpha_k R_k(d)$ | $\alpha_j / \binom{n}{j}$, and 0 at $j = 0$ | $\sum_k \alpha_k E_k / \binom{n}{k}$ | yes; strictly when every $\alpha_k \gt 0$ |

**Order kernels.** By orthogonality the profile $R_k$ has the single eigenvalue
$1 / \binom{n}{k}$ at order $k$. Its squared MMD is the mean over the order-$k$ subsets of
$(\hat P(S) - \hat Q(S))^2$: the mean squared error per order-$k$ moment. Each difference lies
in $[-2, 2]$, so the value is at most 4. Against the uniform distribution it is the Fourier
weight of $P$ at order $k$.

**The Gaussian kernel and its bandwidth.** On spins $\lVert x - y \rVert^2 = 4 d_H(x, y)$, so
$e^{-d / \sigma}$ is the Gaussian radial-basis-function kernel
$\exp(-\lVert x - y \rVert^2 / (4 \sigma))$, with *bandwidth* $\sigma$ counted in spin flips.
The kernel factorizes over coordinates. With $a = e^{-1 / \sigma}$, one coordinate contributes
$a^{[x_i \ne y_i]} = \tfrac{1 + a}{2} + \tfrac{1 - a}{2} x_i y_i$, and expanding the product over
the $n$ coordinates gives

$$
\lambda_j = \lambda_0 \rho^j, \qquad \lambda_0 = \Bigl( \frac{1 + a}{2} \Bigr)^n, \qquad \rho = \frac{1 - a}{1 + a} = \tanh \frac{1}{2 \sigma}.
$$

A kernel of the form $a^d$ is geometric in the Hamming distance, like the diffusion kernels of the
hypercube ([reference 4](#references)). Every eigenvalue is positive, so the kernel is strictly
proper. The battery fixes $\sigma = \sqrt n$. For rows with independent coordinates, the Hamming
distance between two independent rows is a sum of $n$ independent indicators. By Hoeffding's
inequality ([reference 3](#references)) it deviates from its mean by more than $t$ with probability
at most $2 e^{-2 t^2 / n}$. Its fluctuations are thus of order $\sqrt n$, with standard deviation
$\sqrt n / 2$ between uniform rows. A bandwidth of that order makes the kernel vary by a constant
factor across the typical pairs of a sample, at every $n$. A much larger bandwidth makes the kernel
nearly linear in $d$, which leaves only order 1; a much smaller one leaves only near-duplicate
pairs.

The bandwidth sets the balance between orders in two ways. The eigenvalue falls by the factor
$\rho \approx 1 / (2 \sqrt n)$ from each order to the next. Multiplied by the $\binom{n}{j}$
parities of each order, the eigenvalues form a binomial law over the orders:
$\binom{n}{j} \lambda_j$ is the probability of $j$ successes in $n$ trials of probability
$(1 - a) / 2$. Its mean is $n (1 - a) / 2 \approx \sqrt n / 2$.

**The alpha row.** By linearity the combination $\sum_k \alpha_k R_k$ has eigenvalue
$\alpha_k / \binom{n}{k}$ at order $k$, and its squared MMD is the same combination of the order
entries. The same holds block by block: the alpha entry of every result equals `alpha @` the
order entries. Its value at distance 0 is $\sum_k \alpha_k$, so weights that sum to 1 give the
unit diagonal of the other kernels. A zero weight switches its order off.

### M5. The blocked estimator

For block $b$, write $x_1, \dots, x_r$ for the reference rows and $y_1, \dots, y_r$ for the
model's rows. The block estimate under a kernel $\kappa$ is

$$
\widehat{\mathrm{MMD}^2_b} = \frac{1}{r (r - 1)} \sum_{i \ne j} \kappa(x_i, x_j) + \frac{1}{r (r - 1)} \sum_{i \ne j} \kappa(y_i, y_j) - \frac{2}{r^2} \sum_{i, j} \kappa(x_i, y_j).
$$

This is the unbiased two-sample estimate of [reference 1](#references), applied to one block.
The first two terms are *U-statistics*: averages of a symmetric function over all pairs of
distinct sample points. Leaving out the pairs $i = j$ is what makes such an average unbiased for
the function's expectation over two independent draws. The score is the mean of the $B$ block
estimates and its standard error their sample standard deviation over $\sqrt B$.

**Property (exact unbiasedness).** Suppose that the rows of each sample are independent draws of
its law, that the two samples are independent of each other, and that the kernel was fixed
without looking at either. Then the expectation of $\widehat{\mathrm{MMD}^2_b}$ is
$\mathrm{MMD}^2_\kappa(P, Q)$ exactly, for every $r \ge 2$ and every profile, proper or not. The
reason is one line: under the assumptions
$\mathbb E \kappa(x_i, x_j) = \mathbb E \kappa(X, X')$ for $i \ne j$, likewise for the $y$, and
$\mathbb E \kappa(x_i, y_j) = \mathbb E \kappa(X, Y)$ for all $i, j$. The blocks hold disjoint
rows, so the $B$ estimates are independent and identically distributed, and their mean has the
usual standard error.

The property can be checked exhaustively on three spins, where a block of two rows has only 64
values. The snippet lays out every pair of blocks as the blocks of one long sample and weights
each by its probability:

```python
import itertools

from dwave.plugins.torch.evaluation import blocked_scores
from dwave.plugins.torch.kernels import kernel_profiles

states = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)), dtype=torch.float64)
p, q = torch.rand(8, dtype=torch.float64), torch.rand(8, dtype=torch.float64)
p, q = p / p.sum(), q / q.sum()                      # two arbitrary laws on three spins
table = kernel_profiles(3)
gram = table[:, ((3 - states @ states.T) / 2).long()]            # (4, 8, 8): every kernel value
population = (torch.einsum("a,kab,b->k", p, gram, p) + torch.einsum("a,kab,b->k", q, gram, q)
              - 2 * torch.einsum("a,kab,b->k", p, gram, q))      # the four squared MMDs

pairs = torch.tensor(list(itertools.product(range(8), repeat=2)))          # every block of 2 rows
x_blocks = pairs.repeat_interleave(64, dim=0)                    # all 64 * 64 pairs of blocks
y_blocks = pairs.repeat(64, 1)
weight = p[x_blocks].prod(dim=1) * q[y_blocks].prod(dim=1)       # probability of each pair
every = blocked_scores(states[x_blocks.flatten()], {"q": states[y_blocks.flatten()]}, 4096, table)
assert torch.allclose(every.scores[:, 0, :] @ weight, population, rtol=0, atol=1e-12)
```

**Spread.** When $Q = P$ the estimate is *degenerate*: its part that is linear in the rows
cancels, and what remains is a sum over pairs. Its variance per block is

$$
\operatorname{Var} \widehat{\mathrm{MMD}^2_b} = v \Bigl( \frac{4}{r (r - 1)} + \frac{4}{r^2} \Bigr), \qquad v = \operatorname{Var} \tilde\kappa(X, X'),
$$

where $\tilde\kappa$ is the kernel centered in each argument,

$$
\tilde\kappa(x, y) = \kappa(x, y) - \mathbb E \kappa(x, X) - \mathbb E \kappa(X, y) + \mathbb E \kappa(X, X') .
$$

The standard error of a perfect model's score is therefore about
$\sqrt{8 v / (\text{rows} \cdot r)}$: this is the noise floor, and larger blocks lower it.
Expanding $\tilde\kappa$ in parities gives

$$
v = \sum_{S, T} \lambda_{\lvert S \rvert} \lambda_{\lvert T \rvert} \operatorname{Cov}_P(\chi_S, \chi_T)^2 .
$$

Under the uniform law the parities are uncorrelated and $v = 1 / \binom{n}{k}$ for the order-$k$
kernel. For other laws $v$ differs: for the toy it is 2 to 25 times that value at orders
1 to 6. In practice the floor is not predicted but measured: score a held-out split of the data
as a model and read its `se`, or use `Calibration.noise`.

The block estimates of a perfect model are skewed, and so is `scores / se`. The table gives the
simulated frequencies of that ratio for an exact model, beside the tails of Student's $t$ with
$B - 1$ degrees of freedom. Each setting has 3,000 draws of 4,096 rows, and all 17 entries
count.

| Law and blocks | below $-2$ | above 2 | above 3 | $t$ above 2 | $t$ above 3 |
| --- | --- | --- | --- | --- | --- |
| toy, 16 blocks | 6.4% | 1.5% | 0.10% | 3.2% | 0.45% |
| toy, 8 blocks | 8.8% | 2.1% | 0.31% | 4.3% | 1.0% |
| uniform, 16 blocks | 4.2% | 2.7% | 0.32% | 3.2% | 0.45% |
| uniform, 8 blocks | 5.8% | 3.7% | 0.83% | 4.3% | 1.0% |

The upper tail stayed below Student's in all four settings and the lower tail above it, and 51%
to 53% of the entries were negative.

The entries of one result are also correlated, since all are computed from the same pairs of
rows. Take two kernels with eigenvalues $\lambda$ and $\lambda'$. Under a perfect model the
covariance of their block estimates is the variance above with
$\lambda_{\lvert S \rvert} \lambda'_{\lvert T \rvert}$ in place of
$\lambda_{\lvert S \rvert} \lambda_{\lvert T \rvert}$. For proper kernels it is never negative.
Under the uniform law it vanishes between two different order entries, but not between the
headline and the orders it weighs. For an exact model of the toy the correlation was about 0.6
to 0.75 between entries two orders apart, about 0.1 between neighbors, and 0.94 between the
headline and order 1.

When $Q \ne P$ the linear part dominates, the variance per block is of order $1 / r$, and the
standard error is of order $1 / \sqrt{\text{rows}}$ whatever the block size.

Blocking costs resolution at the noise floor only. One U-statistic over all rows would have a
floor of $\sqrt{8 v} / \text{rows}$, lower by the factor $\sqrt B$, but it costs
$\text{rows}^2$ kernel evaluations and gives no replicates for a standard error.

**Why the blocks are shared.** In the difference of two models' estimates on block $b$ the
reference's own term cancels exactly. Write $w_1(x)$ and $w_2(x)$ for the mean of $\kappa(x, Y)$
over a row $Y$ of the first and of the second model. Given the reference block, the rest of the
difference has mean $-\tfrac{2}{r} \sum_i \bigl( w_1(x_i) - w_2(x_i) \bigr)$ plus a constant. The
variance of that mean over reference blocks vanishes as $w_1$ approaches $w_2$. This is the
device of common random numbers: both models meet the same draws, so the draws' noise is not
counted twice.

**Why the kernel must be fixed beforehand.** The property needs a kernel that does not depend
on the scored rows. `tests/test_evaluation.py` (`TestBatteryIndependence`) measures the violation
under identical uniform laws. It picks, among six order kernels, the one on which a baseline
scores best. Picked on the scored rows, that kernel shifts the gap to a second model by about
0.7 of its standard error (the test asserts more than 0.5). Picked on a disjoint split, it
leaves the gap at zero within noise.

### M6. The analytic uniform model

For the uniform distribution no sample is needed. Every non-constant parity averages to zero
under $U$, so by the spectrum of M2 the mean of $\kappa(x, Y)$ over a uniform $Y$ is $\lambda_0$
for every $x$, and

$$
\mathrm{MMD}^2_\kappa(P, U) = \mathbb E \kappa(X, X') - \lambda_0 .
$$

The block estimate is the within-block average of the reference alone minus $\lambda_0$. It is
exactly unbiased when the reference rows are independent draws and the kernel was fixed
beforehand. It has no cross term, and its variance at $P = U$ is $2 v / (r (r - 1))$. For an
order kernel $\lambda_0 = 0$, and the estimate is the average of $R_k$ over the distinct pairs
of a block: an unbiased estimate of the Fourier weight.

### M7. Histograms, exact counting and cost

One matrix product per pair of blocks serves the whole battery. The *Gram matrix* of two blocks,
the matrix of inner products of their rows, holds $n - 2 d$ for every pair of rows of hard
spins, so the distances $d$ are exact integers. Their histogram over $d = 0, \dots, n$ is a
sufficient statistic: under a profile $f$, each of the three averages of M5 is the dot product
of $f$ with a normalized histogram. The diagonal of a within-sample average is removed by
subtracting $r$ from the count at distance 0. A table of $K$ profiles costs one
$K \times (n + 1)$ matrix-vector product per histogram.

**Exact counting.** Gram entries reach $n$ and histogram counts reach $r^2$, and both are held
in the samples' floating dtype. They are exact while they stay within the largest integer that
the dtype represents without gaps:

| Dtype | Largest exact integer | Largest `block_size` |
| --- | --- | --- |
| `float32` | $2^{24}$ = 16,777,216 | 4,096 |
| `float64` | $2^{53}$ | 94,906,265 |

Past the limit a count would round silently: $4097^2$ is odd and above $2^{24}$, so a `float32`
block of 4,097 identical rows would count one pair too few. The code raises instead.

**Cost.** Scoring one model takes time of order $\text{rows} \cdot r \cdot n$ for the Gram
matrices plus $B n^2$ for the table products. Memory holds one $r \times r$ Gram matrix (128 MiB
at $r = 4096$ in `float64`), the $(n + 1)^2$ table (176 MiB at $n = 4800$) and the histograms.
The reference's own histograms are computed once per evaluator.

### M8. The profile tables

**Recurrence.** Multiplying $K_k$ by $K_1(d) = n - 2 d = \sum_i x_i y_i$ multiplies every parity
of order $k$ by every single spin. The product is a parity of order $k + 1$ when the spin is new
and of order $k - 1$ when it is not. Each set of size $k + 1$ arises $k + 1$ times and each set
of size $k - 1$ arises $n - k + 1$ times, so
$(n - 2 d) K_k = (k + 1) K_{k+1} + (n - k + 1) K_{k-1}$. In normalized form,

$$
R_0 = 1, \qquad R_1(d) = \frac{n - 2 d}{n}, \qquad R_{k+1}(d) = \frac{(n - 2 d) R_k(d) - k R_{k-1}(d)}{n - k}.
$$

The normalized rows stay in $[-1, 1]$, whereas $K_k$ itself exceeds the range of `float64` once
$\binom{n}{k}$ does.

**Reflection.** Let $\Omega$ be the set of all $n$ spins. The complement of $S$ has the parity
$\chi_{\Omega \setminus S} = \chi_\Omega \chi_S$, and $\chi_\Omega(x) \chi_\Omega(y) = (-1)^d$.
Therefore

$$
R_{n-k}(d) = (-1)^d R_k(d).
$$

`kernel_profiles` runs the recurrence for $k \le \lfloor n / 2 \rfloor$ only and fills the rows
above by this identity, which is exact in floating point. The recurrence itself is unusable past
the middle, where it divides by $n - k \lt k$ and amplifies rounding errors: run to the end at
$n = 100$, it returns $7 \times 10^{10}$ for $R_{100}(1) = -1$.

**Accuracy.** The largest error of any table entry against exact rational arithmetic, measured
for this page, is:

| `dim` | 48 | 200 | 784 | 4800 |
| --- | --- | --- | --- | --- |
| `float64` | $3 \times 10^{-16}$ | $4 \times 10^{-16}$ | $1 \times 10^{-15}$ | $1 \times 10^{-14}$ |
| `float32` | $2 \times 10^{-7}$ | $5 \times 10^{-7}$ | $6 \times 10^{-7}$ | $2 \times 10^{-5}$ |

A block estimate combines three normalized histograms with weights 1, 1 and $-2$, so an entry
error of at most $\delta$ changes a score by at most $4 \delta$. `tests/test_kernels.py` pins
the `float64` tables within $2 \times 10^{-13}$ of the exact values up to `dim = 200` and
checks single entries at `dim = 4800`. `uniform_kernel_mean` forms the binomial law in
logarithms, so it stays finite at any dimension.

### M9. The calibration rule

`calibrate(train, val, ratio, eps, test_blocks)` computes, for every order $k$:

1. **The data's Fourier weight** $f_k$ and its standard error $s_k$ (the fields
   `fourier_weight` and `se`): the mean and standard error, over the pooled blocks of `train`
   and `val`, of their block estimates against the uniform model (M6).
2. **The noise floor** $\nu_k$ (the field `noise`): the standard deviation over blocks of the
   first `len(val)` rows of `train` scored against `val`, divided by $\sqrt{B_{\text{test}}}$
   with $B_{\text{test}}$ = `test_blocks`. Both samples follow the data's law, so this is the
   standard error a perfect model's score would have against a reference of $B_{\text{test}}$
   blocks.
3. **The gate.** Order $k$ is *measurable* when it passes two tests. The *resolution test*,
   $f_k - 3 s_k \gt 0$, asks that the data's Fourier weight be distinguishable from zero. The
   *ratio test*, $\nu_k \gt 0$ and $f_k \ge \text{ratio} \cdot \nu_k$, asks that a model without
   order-$k$ structure, which scores about $f_k$, stand `ratio` noise floors above a perfect
   one.
4. **The weights.** With $m$ measurable orders, $\alpha_k = (1 - \text{eps}) / m$ on them and
   $\alpha_k = \text{eps} / (n - m)$ on the others. When $m = 0$ or $m = n$ the weights are flat,
   $\alpha_k = 1 / n$; the case $m = 0$ also raises a `RuntimeWarning`, because flat weights
   are then a default and not a finding.

The weights sum to 1. Every weight is positive, so the calibrated kernel is strictly proper
(M4). The unmeasurable orders can move a block's headline by at most $4 \cdot \text{eps}$, since
their weights sum to `eps` and every order entry of a block lies in $[-4, 4]$. Neither test
implies the other. Over 200 draws of the toy at the default `ratio`, the resolution test passed
orders 1 to 6 always and order 8 mostly, and the ratio test then removed orders 5 and 8. With
`ratio` near zero only the resolution test acts, and it still rejected about half of the 16
orders.

Rationale. An order whose Fourier weight cannot be told from the noise floor adds only noise to
a headline, and equal weights on the others make the headline the plain average of their mean
squared errors. The rule reads the calibration samples and the block counts only (M5 explains
why), so every model then meets one kernel on the same blocks.

### M10. The loss at real distances

For soft spins the losses replace the Hamming distance by the real number
$d(x, y) = (n - \langle x, y \rangle) / 2$, which lies in $[0, n]$ and equals the Hamming
distance at hard spins. Every profile is evaluated at $d$ by a smooth function $F_k$:

- the Gaussian kernel by $e^{-d / \sqrt n}$;
- the order-$k$ kernel by the polynomial $R_k(d)$ of the recurrence in M8 for
  $k \le \lfloor n / 2 \rfloor$;
- the order-$k$ kernel by $\cos(\pi d) R_{n-k}(d)$ for $k \gt \lfloor n / 2 \rfloor$. The factor
  $\cos(\pi d)$, the *twist*, equals $(-1)^d$ at integers, so this is the reflection of M8.

At hard spins every $F_k$ returns the table value, and the loss is the estimate of M5 with its
unbiasedness. Between hard spins it is a smooth extension, and whether it is still a squared MMD
of the soft points depends on the entry. In terms of the inner product $t = \langle x, y \rangle$,

$$
e^{-d / \sqrt n} = e^{-\sqrt n / 2} e^{t / (2 \sqrt n)}, \qquad R_1 = \frac{t}{n}, \qquad R_2 = \frac{t^2 - n}{n (n - 1)}, \qquad R_3 = \frac{t^3 - (3 n - 2) t}{n (n - 1) (n - 2)}.
$$

The first two are positive-definite kernels on $\mathbb R^n$. So is $t^2$, and the constant in $R_2$
cancels in the three terms of an MMD. Hence the Gaussian entry is a squared MMD of the soft points
as well. So are the order-1 entry for `dim >= 2` and the order-2 entry for `dim >= 4`, the
dimensions from which these rows are the polynomials above and not twisted rows. From order 3 on the
entries are not: $R_3$ subtracts a multiple of the kernel $t$. For `dim >= 6`, two point masses at
$x$ and $-x$ have the order-3 value $4 R_3$ taken at $t = \lVert x \rVert^2$, which is negative
whenever $\lVert x \rVert^4 \lt 3 n - 2$. An alpha headline with weight on such orders shares the
defect, and `calibrate` gives every order a positive weight. Rounding with `straight_through_spins`
keeps the loss at hard spins, where every entry is a kernel score.

The twisted rows are not the polynomials $R_k$ of high degree, which agree with them at integers
only. On grids of 200 points per unit distance, every $F_k$ stayed within $[-1, 1]$ on
$[0, n]$, at every dimension from 1 to 30 and at 48, 49, 100, 101 and 200.

### M11. `KravchukSums`: the backward pass is exact

`KravchukSums.apply(d, dim)` returns $S_i = \sum_e F_i(d_e)$ for $i = 0, \dots, n$, where $e$
runs over the last axis of `d` and $F_0 = R_0 = 1$. Autograd through the recurrence would keep
every row alive for the backward pass: of the order of $n$ tensors of the size of `d`. The
function instead saves only `d` and re-runs the recurrence in the backward pass, carrying
derivatives. A backward pass must return the *vector-Jacobian product*: the gradient of a
downstream loss $L$ with respect to the inputs, given its gradient with respect to the outputs.
The claim is that this hand-written backward pass returns that product for the function the
forward pass evaluates. The claim concerns real-valued functions; in floating point both passes
round.

**What the code computes.** The two static methods of `KravchukSums` in
`dwave/plugins/torch/kernels.py` are restated here, with $h = \lfloor n / 2 \rfloor$. The proof
is about this restatement, and the snippet after it ties the restatement to the shipped code.

- *Twist.* For each distance $d$, with $\ell$ the integer nearest to $d$, the code computes
  $\tau = (-1)^\ell \cos(\pi (d - \ell))$ and $\tau_1 = -\pi (-1)^\ell \sin(\pi (d - \ell))$.
- *Forward.* For each distance $d$: $R_0 = 1$; if $h \ge 1$, $R_1 = (n - 2 d) / n$ and
  $R_{k+1} = ((n - 2 d) R_k - k R_{k-1}) / (n - k)$ for $k = 1, \dots, h - 1$. These are the
  *swept* rows. The outputs are $S_k = \sum_e R_k(d_e)$ for $k = 0, \dots, h$, and the
  *reflected* rows $S_{n-k} = \sum_e \tau(d_e) R_k(d_e)$ for every $k \le h$ with $n - k \gt h$.
- *Backward.* Given $g_i = \partial L / \partial S_i$, recompute the swept rows from the saved
  `d` together with a second sequence: $D_0 = 0$; if $h \ge 1$, $D_1 = -2 / n$ and
  $D_{k+1} = ((n - 2 d) D_k - 2 R_k - k D_{k-1}) / (n - k)$ for $k = 1, \dots, h - 1$. Return,
  for each distance, the sum over $k = 0, \dots, h$ of $g_k D_k$, plus
  $g_{n-k} (\tau D_k + \tau_1 R_k)$ whenever $n - k \gt h$.

**Proof.**

1. *The swept rows are differentiable.* By induction on the recurrence, $R_k$ is a polynomial of
   degree $k$ in $d$.
2. *Every output is written once.* The reflected indices $n - k$ belong to
   $k = 0, \dots, n - h - 1$, and $n - h - 1 \le h$, so they are exactly $h + 1, \dots, n$, each
   once. For even $n$ the middle row $h$ is its own partner and is not reflected. With
   $F_i = R_i$ for $i \le h$ and $F_i = \tau R_{n-i}$ for $i \gt h$, the forward pass therefore
   evaluates $S_i = \sum_e F_i(d_e)$ for every $i$, each exactly once.
3. *The twist is the cosine.* Since $\cos(\pi \ell) = (-1)^\ell$ and $\sin(\pi \ell) = 0$ for
   every integer $\ell$, the angle-addition formulas give $\tau = \cos(\pi d)$ and
   $\tau_1 = -\pi \sin(\pi d) = \tau'$ at every real $d$. This holds whichever integer is taken,
   so ties at half-integers do not matter. Taking the nearest integer only improves the
   arithmetic: at an integer $d$ the difference $d - \ell$ is exactly zero, so $\tau = \pm 1$
   and $\tau_1 = 0$ exactly, in every dtype.
4. *The product to return.* $S_i$ depends on $d_e$ through the single term $F_i(d_e)$, so the
   vector-Jacobian product is $\partial L / \partial d_e = \sum_{i=0}^{n} g_i F_i'(d_e)$. Leading
   batch axes of `d` ride along: $g_i$ then has those axes, and the identity holds for each
   batch element.
5. *The second sequence is the derivative.* $D_0 = 0 = R_0'$ and, when $h \ge 1$,
   $D_1 = -2 / n = R_1'$. If $D_{k-1} = R_{k-1}'$ and $D_k = R_k'$, then differentiating the
   recurrence of $R_{k+1}$ with the product rule gives the recurrence of $D_{k+1}$, so
   $D_{k+1} = R_{k+1}'$.
6. *Assembly.* By steps 3 and 5 the backward pass returns $g_k R_k'(d_e)$ for every swept row
   and $g_{n-k} (\tau R_k' + \tau' R_k)(d_e)$ for every reflected row. The latter is
   $g_{n-k} F_{n-k}'(d_e)$ by the product rule. By step 2 these terms cover every index
   $0, \dots, n$ exactly once, so their sum is the product of step 4. $\square$

The integer `dim` receives no gradient. The snippet ties the restatement to the shipped code,
for both parities of $n$ and for the edge cases $n = 1, 2, 3$. It compares the backward pass
with autograd through the forward restatement, written out in plain operations, and with a
central finite difference along a random direction. Its last lines check step 3 at integer
distances in `float32`:

```python
import math


def unrolled(d, n):
    """The forward restatement of M11 in plain differentiable operations."""
    half = n // 2
    rows = [torch.ones_like(d)]
    if half >= 1:
        rows.append((n - 2 * d) / n)
    for k in range(1, half):
        rows.append(((n - 2 * d) * rows[k] - k * rows[k - 1]) / (n - k))
    twist = torch.cos(math.pi * d)
    sums = [None] * (n + 1)
    for j, row in enumerate(rows):
        sums[j] = row.sum(-1)
        if n - j > half:
            sums[n - j] = (twist * row).sum(-1)
    return torch.stack(sums)


for n in (1, 2, 3, 8, 9, 24, 25):
    d = torch.rand(40, dtype=torch.float64) * n
    g = torch.randn(n + 1, dtype=torch.float64)                  # an arbitrary upstream gradient
    hand, plain = d.clone().requires_grad_(), d.clone().requires_grad_()
    (KravchukSums.apply(hand, n) @ g).backward()                 # the hand-written backward pass
    (unrolled(plain, n) @ g).backward()                          # autograd through the same rows
    assert torch.allclose(hand.grad, plain.grad, rtol=1e-9, atol=1e-11)
    step = 1e-6 * torch.randn_like(d)                            # a central finite difference
    with torch.no_grad():
        change = (KravchukSums.apply(d + step, n) - KravchukSums.apply(d - step, n)) @ g / 2
    assert abs(float(change - hand.grad @ step)) <= 1e-6 * float(hand.grad.norm() * step.norm())

d = torch.tensor([4704.0, 17.0, 0.0, 4800.0], requires_grad=True)    # float32 integer distances
row_n = KravchukSums.apply(d, 4800)[4800]                        # row n is the twist alone
row_n.backward()
assert row_n.item() == 2.0                                       # tau = +1, -1, +1, +1 exactly
assert torch.equal(d.grad, torch.zeros(4))                       # and its derivative is zero
```

In a one-off measurement on a GPU at `dim = 784` with 200,000 distances, the backward pass
peaked at 18 tensors of the size of `d`, against about 1,200 for autograd through `unrolled`.
Both passes take time proportional to the number of distances times $n$.

### M12. The leave-one-out gradient

Let $s_1, \dots, s_M$ be independent samples of an Ising model
$p_\theta(s) \propto e^{-H_\theta(s)}$ with energy $H_\theta(s) = \langle \theta, T(s) \rangle$,
where $\theta$ collects the biases and $T(s)$ the spins and their products along the edges. Let
$\Phi$ be a statistic that is symmetric in the samples, such as `SquaredMMD`. Since
$\nabla_\theta \log p_\theta(s) = \mathbb E[T] - T(s)$,

$$
\nabla_\theta \mathbb E[\Phi] = \sum_{i} \mathbb E\bigl[ \Phi \, \nabla_\theta \log p_\theta(s_i) \bigr] = - \sum_{i} \operatorname{Cov}\bigl( \Phi, T(s_i) \bigr).
$$

This is a *score-function* gradient: it differentiates the sampling distribution, not the
samples. `expectation` estimates it with *leave-one-out* values. Write $\Phi_{-i}$ for the
statistic of all samples but $s_i$, and $\bar\Phi_{-}$ for the mean of these $M$ values. The
attached gradient is

$$
\hat g = - \sum_{i} w_i T(s_i), \qquad w_i = (\Phi - \Phi_{-i}) - \frac{1}{M} \sum_{j} (\Phi - \Phi_{-j}) = \bar\Phi_{-} - \Phi_{-i} .
$$

**Property.** $\hat g$ is unbiased for the gradient of the expected statistic of $M - 1$
samples. A U-statistic has the same expectation at every sample size, so for it $\hat g$ is
unbiased for $\nabla_\theta \mathbb E[\Phi]$ itself. The reason: $\Phi_{-i}$ does not involve
$s_i$, so $\mathbb E[\Phi_{-i} T(s_i)] = \mathbb E[\Phi_{-}] \, \mathbb E[T]$, where
$\mathbb E[\Phi_{-}]$ is the expected statistic of $M - 1$ samples. For $j \ne i$,
$\mathbb E[\Phi_{-j} T(s_i)] = \mathbb E[\Phi_{-}] \, \mathbb E[T] + \gamma$. Here $\gamma$ is the
covariance of a statistic of $M - 1$ samples with $T$ of one of them, the same for every pair
by symmetry. Summing,
$\mathbb E[\hat g] = \sum_i \mathbb E[(\Phi_{-i} - \bar\Phi_{-}) T(s_i)] = -(M - 1) \gamma$, which
is the display above for $M - 1$ samples. The weights sum to zero. That removes the intractable
$\mathbb E[T]$, which is minus the gradient of the log normalizing constant.

`SquaredMMD` is the estimate of M5 with unequal sample sizes: $M$ samples against a reference
$z_1, \dots, z_R$. Each entry is a U-statistic of degree 2 in the samples, so the property
applies to every profile. Its leave-one-out values are closed form. With $a_i$ the mean of
$\kappa(s_i, s_j)$ over $j \ne i$, $b_i$ the mean of $\kappa(s_i, z_r)$ over $r$, and $c_z$ the
mean of $\kappa(z_r, z_{r'})$ over $r \ne r'$,

$$
\Phi = \frac{1}{M} \sum_{i} a_i - \frac{2}{M} \sum_{i} b_i + c_z, \qquad \Phi_{-i} = \frac{\sum_j a_j - 2 a_i}{M - 2} - \frac{2 \bigl( \sum_j b_j - b_i \bigr)}{M - 1} + c_z ,
$$

which needs $M \ge 3$. The row means $a_i$ and $b_i$ come from sweeps of `KravchukSums` over
the Gram matrices. All $M$ leave-one-out values therefore cost one more evaluation of the row
means, not one evaluation of the statistic per sample. `tests/test_ising.py` (`TestExpectation`)
verifies the unbiasedness exactly, by enumerating every set of samples of a three-spin model.

## Limitations

**Assumptions the caller must meet.** Nothing checks them, and each violation moves every entry
by a known amount. Write $c = f(0) - \mathbb E \kappa(Z, Z')$ for two independent rows $Z, Z'$
of the law in question; it is about 0.8 to 1 for the toy's kernels.

- **Independent rows.** A model whose rows each repeat the previous row with probability $u$, as
  in an unthinned Markov chain, gains about $2 u c / ((1 - u) r)$, with $c$ taken under the
  model's law. At $u = 0.5$ and $r = 256$ that is about 0.007: roughly 7 to 35 standard errors
  of an exact model at the toy's headline and orders 1 to 4.
- **Unstructured storage order.** Rows sorted by a label, or grouped by the hardware run that
  produced them, turn the blocks into different laws. Sorting an exact model's rows by one spin
  raised its headline by more than a hundred of those standard errors. Permute such a sample
  once, and keep that order.
- **A model sample independent of the reference.** A row-aligned copy of the reference scores
  $-2 c / r$, not 0, with $c$ taken under the data's law.
- **A Boltzmann sampler, for the score-function gradient.** `expectation` is unbiased for
  independent samples of the law $e^{-H_\theta}$. A sampler at another inverse temperature,
  which draws from $e^{-\beta H_\theta}$, returns the gradient divided by $\beta$. An annealer's
  samples are neither exactly of this form nor at $\beta = 1$ ([reference 5](#references)).

**What a score cannot show.**

- **Equality.** A score at the noise floor shows that no mismatch is visible at this sample
  size. Structure below the floor, where the high orders of the example lie, is invisible to the
  per-order entries and adds nothing reliable to a headline.
- **Which moments are wrong.** The order-$k$ entry divides the mismatch energy by
  $\binom{n}{k}$, so one badly wrong pair correlation among thousands barely moves it. Moments
  are raw, not cumulants: an error in the means propagates to every order.
- **Every order at once.** What the Gaussian headline responds to depends on the dimension
  ([Which orders a kernel sees](#which-orders-a-kernel-sees)), and a calibrated headline follows
  the orders named in `shares`. Report per-order entries beside any headline. Headlines under
  different kernels, dimensions or calibrations are not comparable.
- **Novelty.** A model that replays $N$ memorized rows of the data's law has an expected score
  of $c / N$, with $c$ taken under the data's law. That is below one standard error of the toy
  once $N$ reaches a few thousand. A kernel
  score against held-out data cannot detect memorization of the training set.
- **A distance between soft spins.** Away from hard spins, the loss entries beyond order 2 are
  smooth interpolations that can be negative in the population
  ([M10](#m10-the-loss-at-real-distances)). Only their values at hard spins are kernel scores.

**Statistical and numerical limits.**

- **Standard errors are rough.** They rest on as few as 7 degrees of freedom, and near a match
  the ratio `scores / se` is skewed and its entries are correlated
  ([M5](#m5-the-blocked-estimator)). Nothing corrects for reading `dim + 1` entries at once.
- **A calibration is an estimate.** Orders that barely pass or fail a test change sides between
  draws of the calibration samples, so two calibrations give two kernels. With no measurable order
  the weights are flat and a warning says so.
- **Memory grows with the square of the dimension and of the block**
  ([M7](#m7-histograms-exact-counting-and-cost)). The table is built per evaluator, and
  `calibrate` builds two more evaluators for its samples.
- **Single precision is exact in its counts, not in its tables.** `float32` tables carry the
  errors of [M8](#m8-the-profile-tables). In checks at 16, 48 and 200 spins the `float32` and
  `float64` scores of the same samples differed by about $10^{-8}$.

## References

1. Arthur Gretton, Karsten M. Borgwardt, Malte J. Rasch, Bernhard Schölkopf and Alexander Smola
   (2012). A Kernel Two-Sample Test. *Journal of Machine Learning Research* 13(25):723-773.
   <https://jmlr.org/papers/v13/gretton12a.html>. Used for the squared maximum mean discrepancy
   and its unbiased estimate from two samples, a sum of two U-statistics and a sample average
   (M3, M5).
2. Ryan O'Donnell (2014). *Analysis of Boolean Functions*. Cambridge University Press.
   <https://doi.org/10.1017/CBO9781139814782>; free author edition arXiv:2105.10386 (2021). Used
   for Definition 1.19 of the arXiv edition: the Fourier weight of a function at degree $k$,
   the sum of its squared Fourier coefficients of that degree (M1).
3. Wassily Hoeffding (1963). Probability Inequalities for Sums of Bounded Random Variables.
   *Journal of the American Statistical Association* 58(301):13-30.
   <https://doi.org/10.1080/01621459.1963.10500830>. Used for the tail bound on the Hamming
   distance behind the bandwidth (M4).
4. Risi Imre Kondor and John Lafferty (2002). Diffusion Kernels on Graphs and Other Discrete
   Input Spaces. *Proceedings of the Nineteenth International Conference on Machine Learning
   (ICML 2002)*, pp. 315-322. Morgan Kaufmann. Its section 4.4 gives the diffusion kernel on the
   hypercube in closed form: a constant between 0 and 1, the hyperbolic tangent of the diffusion
   parameter, raised to the power of the Hamming distance. The Gaussian kernel of this page
   belongs to that family of kernels geometric in the distance, with the constant
   $e^{-1 / \sigma}$ (M4). Its spectrum and the eigenvalue ratio $\rho$ are derived in M4 and are
   not taken from the paper.
5. Jack Raymond, Sheir Yarkoni and Evgeny Andriyash (2016). Global Warming: Temperature
   Estimation in Annealers. *Frontiers in ICT* 3:23. <https://doi.org/10.3389/fict.2016.00023>.
   Used for the estimation of the inverse temperature of an annealer's samples (Limitations).

## Code and tests

| Code | Contents | Tests |
| --- | --- | --- |
| `dwave/plugins/torch/kernels.py` | `kernel_profiles`, `uniform_kernel_mean`, `kernel_means`, `KravchukSums` | `tests/test_kernels.py`: tables against exact integers and rationals, spectra by enumeration, the backward pass against finite differences and unrolled autograd |
| `dwave/plugins/torch/evaluation/estimator.py` | `blocked_scores`, `BlockedScores`, `UNIFORM`, `Uniform`, `validate_spin_matrix` | `tests/test_evaluation.py`: the histogram estimator against a per-pair reference, closed-form block variances, the counting guard |
| `dwave/plugins/torch/evaluation/evaluator.py` | `Evaluator`, `Calibration` | `tests/test_evaluation.py`: the evaluator against `blocked_scores`, casts and devices, the calibration rule recomputed by hand, kernel selection |
| `dwave/plugins/torch/evaluation/visualize.py` | `plot_fourier_weights`, `plot_kernel_spectra` | `tests/test_evaluation.py` (`TestVisualize`) |
| `dwave/plugins/torch/nn/functional.py` | `maximum_mean_discrepancy_loss`, `straight_through_spins`, `expectation`, `leave_one_out` | `tests/test_functional.py`, `tests/test_ising.py` |
| `dwave/plugins/torch/nn/modules/loss.py`, `statistics.py`, `ising.py` | `MaximumMeanDiscrepancyLoss`, `SquaredMMD`, `Ising` | `tests/test_loss.py`, `tests/test_ising.py` |
| `examples/evaluation.py` | The README's example, then the worked example of this page; it writes the figures of both to `docs/media/` | run as shown above |

Run the tests from the repository root:

```sh
python -m unittest tests.test_kernels tests.test_evaluation tests.test_functional \
    tests.test_loss tests.test_ising
```

`tests/test_documentation.py` executes the code blocks of this page, in order and in one
namespace.

Some numbers on this page are pinned by no test and come from one-off checks made when the
page was written. They are the simulated frequencies and correlations of M5, the draws behind
M9 and Limitations, and the grids of M10. The memory measurement of M11, the `dim = 784` and
`dim = 4800` columns of M8, and the comparison of `float32` with `float64` scores are of the
same kind.
