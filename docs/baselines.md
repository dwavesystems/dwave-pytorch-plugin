# Baseline models of spins: fair coins, independent spins and the dichotomized Gaussian

This page is the formal reference of the baseline models of `dwave.plugins.torch.models`: the
input and output contract, the definitions, the method of the dichotomized Gaussian with its
proofs, the limitations and the bibliography. The quick start, with a runnable example and its
figure, is the section [Baselines](../dwave/plugins/torch/models/README.md#baselines) of the
module's README.

A kernel score measures how far the samples of a generative model of binary data sit from
held-out data. Here it is the squared maximum mean discrepancy (MMD) that
[evaluation.md](evaluation.md) defines. On its own, the score cannot tell structure that a model
had to learn from structure that comes for free. The means of the variables and their pairwise
correlations can, as a rule, be matched without any training, by a model that knows nothing
else. The module `dwave.plugins.torch.models.baselines` supplies three such models of *spins*
(binary variables coded $-1$ or $+1$) behind one `fit` / `sample` interface. `UniformBernoulli`
matches nothing. `IndependentBernoulli` matches the mean of every spin. `DichotomizedGaussian`,
the signs of a correlated normal vector, matches the means and, when its fit is *clean*, the
$2 \times 2$ table of every pair of spins. A clean fit is one whose record, `fit_info`, counts
no single-sign column, no pair capped or unsolved and no projection; *Diagnostics* below explains
each. Use the baselines whenever a score is offered as evidence that a model under evaluation,
the *candidate*, has learned structure. Fit them to the data the candidate was trained on, and
score their samples exactly as you score the candidate's. Then report the candidate's score as a
*margin*: a baseline's score minus its own, under each kernel of the evaluation. A candidate
that beats the dichotomized Gaussian nowhere has shown nothing that a thresholded normal vector
with the data's means and pairwise correlations does not already explain.

## Example data

The snippets of this page run in order and share their names. They share one synthetic law of
eight spins. The first snippet draws from it twice: `train` is the data that the baselines are
fitted to, and `test` is the reference that samples are scored against. Nothing is seeded, so
the digits change a little from run to run.

```python
import torch


def draw(rows):
    """Synthetic data: 8 spins with unequal means, pairwise correlations and a three-spin term."""
    latent = 0.8 * torch.randn(rows, 1) + 0.6 * torch.randn(rows, 8) + torch.linspace(-0.6, 0.6, 8)
    spins = torch.where(latent >= 0, 1.0, -1.0)
    keep = torch.where(torch.rand(rows) < 0.9, 1.0, -1.0)
    spins[:, 7] = spins[:, 0] * spins[:, 1] * keep  # spin 0 times spin 1, flipped in 10% of rows
    return spins.double()


train, test = draw(8192), draw(8192)               # fit to the first, score against the second
```

## Input and output contract

The five public names, `UniformBernoulli`, `IndependentBernoulli`, `DichotomizedGaussian`,
`Baseline` and `BASELINES`, are importable from `dwave.plugins.torch.models`, which re-exports the
module. The three classes subclass `torch.nn.Module` and expose the same two methods,
`fit(spins)` and `sample(num_samples, generator=None)`. Below, `N` is the number of rows of the
data and `dim` the number of spins per row. *Latent* quantities belong to the normal vector
behind the signs, and *smoothed* frequencies carry a small pseudo-count (*Methods*).

### The three classes

| | `UniformBernoulli(dim)` | `IndependentBernoulli(dim)` | `DichotomizedGaussian(dim)` |
|---|---|---|---|
| Name in `BASELINES` | `"uniform"` | `"bernoulli"` | `"dichotomized"` |
| A drawn row | independent fair coins | independent spins, spin `i` being $+1$ with probability `p[i]` | the signs of a correlated normal vector with mean vector `mu` and correlation matrix `corr` |
| `fit` stores | nothing: it only validates its input | `p`, the frequency of $+1$ in each column, unsmoothed | `mu` and `corr`, matched to the smoothed frequencies and, in a clean fit, to the smoothed pairwise tables, and the diagnostics `fit_info` |
| `state_dict()` holds | `anchor`, an empty float32 buffer that only carries the device | the buffer `p`, `(dim,)` float32 | the buffers `mu`, `(dim,)` float64, and `corr`, `(dim, dim)` float64 |
| Draws before any `fit` | fair coins | fair coins: every entry of `p` starts at one half | fair coins: `mu` starts at zero, `corr` at the identity |

Before any `fit`, the three models are the same one: fair coins. Every class stores `dim` as an
integer attribute, which `repr(model)` shows, and validates it: `dim < 1` raises `ValueError`.
The state of every class is in buffers. No class has a trainable parameter, so
`model.parameters()` is empty, and constructing a model draws no random number. Every model is
created on torch's default device, like any module, and `.to(device)` moves it. Only
`DichotomizedGaussian` has `fit_info`. It is the one record of a fit, and only of a fit made by
`fit` on that object: a model restored with `load_state_dict` has an empty one until you set it.

### `fit(spins)`

- **Input.** `spins` holds the data: a `torch.Tensor` of shape `(N, dim)` with `N >= 1`, in any
  floating-point dtype, on any device. Every entry must be exactly `-1` or `+1`. This is the
  spin convention of the whole package, and the package's one checker,
  `dwave.plugins.torch.spins.validate_spins`, enforces it. `fit` does not convert: turn bits `b`
  into spins yourself, as `2.0 * b - 1`, and cast integer spins with `.float()`. The float
  literal matters, because an unsigned integer tensor would wrap.
- **Effect.** `fit` returns `None` and replaces whatever an earlier `fit` stored; nothing
  accumulates across calls. It draws no random number, so the same data give the same fit.
- **Errors.** `TypeError` when `spins` is not a tensor: convert a list or a NumPy array first.
  `ValueError` when `spins` has an integer or boolean dtype, when it is not two-dimensional
  with `dim` columns, when it has no rows, or when any entry is not $\pm 1$. Zeros, soft values
  strictly between the two spins, and NaN all count as such entries, and the message says so
  when the tensor holds bits. The check comes first, so a rejected input leaves the previous
  fit untouched.
- **Devices and dtypes.** `spins` may live on another device than the model, and in another
  floating-point dtype. `DichotomizedGaussian` computes on its own device, in the dtype of its
  buffers (float64 as constructed). It converts the data 4,096 rows at a time (0.3 GiB per
  batch at 10,000 spins), which is exact for spins. Data too large for the GPU can therefore
  stay on the CPU.

### `sample(num_samples, generator=None)`

- **Output.** `num_samples` is the number of rows to draw, an integer of zero or more; a
  negative one raises `ValueError`. The result is a new `(num_samples, dim)` float32 tensor
  whose entries are `-1.0` or `+1.0`, on the model's device, detached from autograd.
  `DichotomizedGaussian` maps a latent value of exactly zero to `+1`.
- **Generator.** `generator` is an optional `torch.Generator`; `None`, the default, uses torch's
  global generator. It must live on the model's device, which is the device of `corr`, `p` or
  `anchor`; otherwise torch raises `RuntimeError`. A draw advances the generator, and a generator
  put back into the same state returns the same rows. A seeded generator therefore repeats a draw
  on its device; torch's CPU and GPU generators produce different streams.
- **Repeated draws.** `DichotomizedGaussian` computes the Cholesky factor of `corr` at the first
  draw and keeps it until `corr` changes: after a `fit`, a `load_state_dict`, a move to another
  device, or a write into the buffer. If you overwrite `corr` with a matrix that is not positive
  definite (one with an eigenvalue at or below zero), `sample` raises `RuntimeError`.

A fitted model, a generator on its device, and a repeated draw:

```python
from dwave.plugins.torch.models import DichotomizedGaussian

model = DichotomizedGaussian(8)
model.fit(train)
generator = torch.Generator(device=model.corr.device)  # a generator on the model's device
state = generator.get_state()
first = model.sample(4, generator=generator)           # the draw advances the generator
generator.set_state(state)
assert torch.equal(first, model.sample(4, generator=generator))  # same state, same rows
assert first.shape == (4, 8) and first.dtype == torch.float32
```

### Diagnostics: `fit_info`

`DichotomizedGaussian.fit` records what it met in the data and what its solver and its projection
did. `fit` sets aside the columns that hold a single sign, and solves one equation per remaining
pair of spins for the pair's latent correlation, which it caps at 0.9999 in magnitude. It then
replaces the matrix of solutions by the nearest *valid* correlation matrix: symmetric, with a
unit diagonal and every eigenvalue at least $10^{-4}$. This projection runs in iterations.
`fit_info` is an empty `dict` before the first `fit`. Afterwards it holds seven Python numbers,
in this order:

| Key | Type | Meaning | In a clean fit |
|---|---|---|---|
| `constant_columns` | `int` | Columns of the data that hold a single sign. Each keeps a latent mean from its smoothed frequency, and its correlations with every other spin are left at zero. | `0` |
| `boundary_pairs` | `int` | Pairs whose table asks for a latent correlation beyond the cap. Each is stored at the cap. | `0` |
| `nonconverged_pairs` | `int` | Pairs whose solve had not converged after its limit of 100 rounds. | `0` |
| `max_probability_residual` | `float` | Largest gap, over the pairs, between the probability of two $+1$ that a pair's solved correlation gives and the smoothed frequency it was solved for. It is measured before the projection, and a pair stored at the cap contributes zero whatever its true gap. It says how well the solver worked, not how well the stored model fits. | at most `1e-12`; up to `6e-10` for a pair that stopped on its bracket width (*Methods*) |
| `projection_iterations` | `int` | Iterations of the projection. `0` means that the matrix of solutions was already valid and is stored unchanged. | `0` |
| `projection_residual` | `float` | Relative change of the last iteration: `0.0` without one, at most `1e-8` after convergence, larger only when the limit of 2,000 iterations was reached. | `0.0` |
| `projection_max_change` | `float` | Largest absolute difference between a pair's solution and the latent correlation stored in `corr`: what the projection moved. It does not include what the cap or a single-sign column changed. Above $(\pi/2)/\sqrt{N}$, `fit` warns (*Warnings*). | `0.0` |

A fit is *clean*, and every smoothed pairwise table of the data is matched, when its four
counts are zero: `constant_columns`, `boundary_pairs`, `nonconverged_pairs` and
`projection_iterations`. The record alone tells:

```python
info = model.fit_info
for key, value in info.items():
    print(f"{key:26s}{value}")
counts = ("constant_columns", "boundary_pairs", "nonconverged_pairs", "projection_iterations")
clean = all(info[key] == 0 for key in counts)
assert clean  # the fit of the example data matches every pairwise table
```

```text
constant_columns          0
boundary_pairs            0
nonconverged_pairs        0
max_probability_residual  1.7486012637846216e-15
projection_iterations     0
projection_residual       0.0
projection_max_change     0.0
```

### Warnings

Only `DichotomizedGaussian.fit` warns. Each warning is a `RuntimeWarning`, the fit completes in
every case, and `fit_info` records each case. The absence of a warning does not mean a clean fit:
a projection that moves every latent correlation by at most $(\pi/2)/\sqrt{N}$ is silent.

| Message begins | Cause | What the fit stored | Recorded in `fit_info` as |
|---|---|---|---|
| `columns of the data that hold only one sign: m` | `m` columns of the data are constant | A latent mean at the smoothed frequency, which gives the missing sign the probability $1 / (2(N + 1))$, and zero correlation with every other spin | `constant_columns` |
| `tetrachoric inversion reached the correlation boundary for b pairs and did not converge for c pairs` | In the per-pair solve, `b` pairs of spins are nearly identical or nearly opposite, and `c` solves ran out of rounds | $\pm 0.9999$ for a boundary pair, the last iterate for an unconverged one | `boundary_pairs`, `nonconverged_pairs` |
| `the correlation projection stopped after 2000 iterations` | The projection reached its limit of iterations short of its tolerance | A positive definite correlation matrix that is not the nearest valid one | `projection_iterations` at 2000, `projection_residual` above `1e-8` |
| `the correlation projection moved a latent correlation by c` | The projection moved some latent correlation by `c`, more than $(\pi/2)/\sqrt{N}$: more than the sampling noise of one pairwise solution explains (*Pairwise solutions need not fit together*) | The nearest valid correlation matrix, whose pairwise tables are not those of the data | `projection_max_change` at `c` |

The message of the fourth warning gives both numbers, the move `c` and the threshold
$(\pi/2)/\sqrt{N}$ at the `N` of the fit. Two flaws planted in the example data raise the first
two:

```python
import inspect
import warnings

flawed = train.clone()
flawed[:, 2] = 1.0             # a column with a single sign
flawed[:, 5] = flawed[:, 4]    # two identical columns
probe = DichotomizedGaussian(8)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    line_of_call = inspect.currentframe().f_lineno + 1
    probe.fit(flawed)
for warning in caught:
    print(f"{warning.category.__name__}: {warning.message}")

assert len(caught) == 2
assert all(warning.lineno == line_of_call for warning in caught)  # both point at the call of fit
assert probe.fit_info["constant_columns"] == 1 and probe.fit_info["boundary_pairs"] == 1
rows = probe.sample(8192)
agreement = float((rows[:, 4] == rows[:, 5]).float().mean())
assert 0.99 < agreement < 1.0  # the model's two copies differ in about 0.5% of rows
```

```text
RuntimeWarning: columns of the data that hold only one sign: 1; their means are regularized by the Jeffreys prior and their correlations are set to zero
RuntimeWarning: tetrachoric inversion reached the correlation boundary for 1 pairs and did not converge for 0 pairs; inspect fit_info
```

Python attributes each of these warnings to the line that called `fit`, as the snippet checks.
Its default filter then shows a warning once for each calling line and message text. Two fits on
two lines warn twice. A loop that fits many data sets from one line shows a repeated message
once, and shows it again only when the text differs, for example in its count.
`warnings.simplefilter("always", RuntimeWarning)` shows every repeat. In a loop over fits, do not
rely on the warnings: read `fit_info` after every fit.

### Devices and dtypes

The models are created on torch's default device and move like any module: `.to(device)` moves
the state, and `sample` then draws on that device. `fit_info` is kept through a move and through
`copy.deepcopy`. A sketch, in which `dim`, `data_on_cpu` and `num_samples` stand for your own
values:

```
model = DichotomizedGaussian(dim).to("cuda")
model.fit(data_on_cpu)                             # rows travel to the GPU 4,096 at a time
rows = model.sample(num_samples, generator=torch.Generator(device="cuda"))
```

Keep the buffers of `DichotomizedGaussian` in float64, as constructed. After `.float()` the model
still samples, but `fit` runs its projection in float32, where the stopping tolerance of `1e-8`
lies below rounding: a projection that is needed then exhausts its 2,000 iterations and warns.
`.double()` casts the buffers back. An `Evaluator` casts the float32 samples to its reference's
dtype and moves them to its device, which is exact for spins.

### Saving and loading

A fit of `DichotomizedGaussian` is saved as its `state_dict()`, plus two things that the state
does not hold: `dim`, which the shape of `mu` gives back, and `fit_info`, which you save beside
the tensors. A model that loads the state samples without refitting, on whatever device it
lives on.

```python
import json
import pathlib
import tempfile

with tempfile.TemporaryDirectory() as folder:
    folder = pathlib.Path(folder)
    torch.save(model.state_dict(), folder / "dichotomized.pt")         # mu and corr
    (folder / "fit_info.json").write_text(json.dumps(model.fit_info))  # the diagnostics

    state = torch.load(folder / "dichotomized.pt", map_location="cpu")
    restored = DichotomizedGaussian(state["mu"].shape[0])              # dim, read from the state
    restored.load_state_dict(state)
    restored.fit_info = json.loads((folder / "fit_info.json").read_text())

assert torch.equal(restored.mu, model.mu) and torch.equal(restored.corr, model.corr)
assert restored.fit_info == model.fit_info and restored.sample(3).shape == (3, 8)
```

`map_location` lets torch read a file that was written on a device the loading process lacks.
Loading `mu`, `corr` or `p` into a model of another `dim` raises `RuntimeError`.
`load_state_dict` leaves `fit_info` as it was, so set it whenever you load into a model that was
fitted before. `IndependentBernoulli` saves the same way, and the shape of `p` gives back its
`dim`. `UniformBernoulli` has no state beyond its device: keep its `dim` yourself.

### `Baseline` and `BASELINES`

`Baseline` is the interface the three classes share, written as a `typing.Protocol`: any object
with `fit(spins) -> None` and `sample(num_samples, generator=None) -> torch.Tensor` satisfies
it. Use it as a type annotation. It is not runtime-checkable, so `isinstance(model, Baseline)`
raises `TypeError`. `BASELINES` is a `dict` from the names `"uniform"`, `"bernoulli"` and
`"dichotomized"`, in that order, to the three classes themselves. Each is called with `dim`
alone, as in the next section.

## What each baseline's score adds

The snippet fits every baseline to the example data, draws samples from it, and scores them
against the reference with the package's `Evaluator`.

```python
from dwave.plugins.torch.evaluation import Evaluator, captured_share
from dwave.plugins.torch.models import BASELINES

evaluator = Evaluator(test, block_size=512)        # the reference, in 16 blocks of 512 rows

samples = {}
for name, make in BASELINES.items():               # "uniform", "bernoulli", "dichotomized"
    model = make(8)                                # each constructor takes dim, the spin count
    model.fit(train)                               # an (N, dim) tensor whose entries are -1 or +1
    samples[name] = model.sample(8192)             # an (8192, 8) float32 tensor of -1.0 and +1.0
samples["fresh data"] = draw(8192)                 # stands in for a perfect candidate

result = evaluator.blocked(samples)                # a Scores record: 4 models, 9 kernels, 16 blocks
share, standard_error = captured_share(result)     # (4, 9) each: the headline, then orders 1 to 8
print(f"{'':14s}{'headline':>15s}  order 1  order 2  order 3")
for name, row, error in zip(result.names, share, standard_error):
    head = f"{row[0]:6.3f} +- {error[0]:.3f}"
    print(f"{name:14s}{head:>15s}" + "".join(f"{v:9.2f}" for v in row[1:4].tolist()))
captured = dict(zip(result.names, share))          # by name, for the checks below
```

One run printed:

```text
                     headline  order 1  order 2  order 3
uniform        0.026 +- 0.018     0.02     0.04    -0.01
bernoulli      0.509 +- 0.011     0.99     0.04     0.02
dichotomized   0.988 +- 0.005     1.00     1.00     0.79
fresh data     1.005 +- 0.004     1.01     1.00     1.01
```

`evaluator.blocked` scores the samples of every model against the same 16 blocks of the
reference and returns one record, a `Scores`. Its `scores` hold one score per model and per
kernel, and smaller is better. Kernel $k \ge 1$ compares the samples and the reference on their
order-$k$ moments $E[\prod_{i \in I} s_i]$, one for each set $I$ of $k$ spins: the means at
$k = 1$, the means of pairwise products at $k = 2$. Kernel 0, the headline, is a Gaussian kernel
that weighs every order; `kernel_names` lists all nine. The evaluator estimates each score on
every block (`blocks`): `scores` are the means over the blocks and `standard_errors` their
standard errors. The kernels and their estimates are defined in [evaluation.md](evaluation.md).

A score means something only against a yardstick, and the record carries one.
`uniform_blocks` holds, block by block, the score of the reference against the uniform
distribution: what a model without any structure misses. Its mean over the blocks is the
*data's own score*, the term of [evaluation.md](evaluation.md). For $k \ge 1$ it is the mean
square of the data's order-$k$ moments, the data's *weight* at order $k$ (its Fourier weight, in
the words of the `Evaluator` docstrings). `captured_share` returns the *captured share*, one
minus a model's score over the data's own score, with a standard error that pairs the two block
by block. The share is 0 for a model no closer to the data than fair coins, and 1 for a model
whose samples cannot be told from fresh data. It is an estimate: noise can carry it past either
end, and a model worse than fair coins reads below 0. Here the data's own headline score is
about 0.065 and the dichotomized Gaussian's headline score stays below 0.002, which gives
captured shares of 0.98 to 0.99.

Read the table from the top. Fair coins capture nothing. The means alone carry about half of the
data's own headline score and all of order 1. Means and pairwise tables together carry nearly
all of the headline, 0.98 to 0.99, and all of order 2. They carry only about 80% of order 3:
`draw` plants a three-spin term that no pairwise fit can see. Fresh data reach 1 at every order.
The `+-` column is the standard error of the headline share: the dichotomized Gaussian and the
fresh data sit a few of them apart, between one and seven in our runs. A candidate with a
headline share of 0.97 would look excellent against the data alone, and would still fall short
of a fit of means and pairs that needed no training. The same reading as code, with bounds wide
enough to hold in every run:

```python
assert abs(captured["uniform"][0]) < 0.15     # fair coins capture nothing, up to sampling noise
assert 0.35 < captured["bernoulli"][0] < 0.7  # the means alone: about half of the headline ...
assert captured["bernoulli"][1] > 0.9         # ... and all of order 1
assert captured["dichotomized"][0] > 0.95     # means and pairs: nearly all of the headline
assert captured["dichotomized"][2] > 0.95 > captured["dichotomized"][3]  # order 2, not order 3
```

Before you trust the dichotomized row, check that its fit was clean (*Diagnostics* above). A fit
that had to bend the pairwise tables is a weaker baseline, and it flatters the candidate.

The table reads each score against two yardsticks: the data's own score, `uniform_score()`,
which is what a model with no structure scores, and the sampling noise of fresh data. The fitted
baselines add rungs between the two, and each baseline answers one question.

| Baseline | Matches | Its captured share answers | A candidate's margin over it shows |
|---|---|---|---|
| `UniformBernoulli` | nothing | Is the scoring sound? Its score is a sampled estimate of what `uniform_score()` computes exactly, so its captured share must read 0 within noise at every order. | that the candidate learned anything |
| `IndependentBernoulli` | the `dim` per-spin means | How much of the data's own score comes from unequal means alone? | dependence between spins |
| `DichotomizedGaussian` | the means and, in a clean fit, the `dim * (dim - 1) / 2` pairwise tables | How much do the means and pairwise correlations explain, together with the higher orders that a thresholded normal vector derives from them? | structure beyond what a thresholded normal vector with those pairs implies (*Limitations*) |

Include `DichotomizedGaussian` whenever the claim is that a model captures dependence among
spins: it is the strongest of the three and needs no training. Add `IndependentBernoulli` when
the means are far from zero, to separate what they carry. Keep `UniformBernoulli` as a control.
Ranking two candidates against each other needs no baseline. Saying what either has learned does.

Four rules keep the comparison fair.

1. Fit every baseline to the data the candidate was trained on, never to the reference.
2. Read `fit_info` after every fit of `DichotomizedGaussian` and apply the clean-fit rule of
   *Diagnostics*. If the fit is not clean, the baseline is weaker than its name says: report its
   nonzero counts and `projection_max_change` with the margin.
3. Draw as many rows from a baseline as from the candidate. The `Evaluator` wants whole blocks,
   at least eight of them and at most as many rows as the reference holds, and raises
   `ValueError` otherwise.
4. Read a captured share only at orders where the data have weight. `evaluator.uniform_score()`
   returns the data's own score as the `scores` of a record of its own, with its
   `standard_errors`. Where the data's own score at an order lies within a few of its standard
   errors of zero, the ratio is noise.

A margin is best read block by block. The record holds the scores of every model on the same
blocks of the reference, so the difference between two models cancels the reference's noise. The
fresh data of the table, the stand-in for a perfect candidate, beat the dichotomized
Gaussian at order 3 by about 0.2 of the data's own score there, many standard errors. At the
headline their margin is about 0.01 of the data's own score, often within two or three standard
errors of zero. With data this close to pairwise, the room above the baseline is small: it is
visible at single orders, not at the headline.

```python
candidate, baseline = result.names.index("fresh data"), result.names.index("dichotomized")
gain = result.blocks[baseline] - result.blocks[candidate]  # (9, 16): baseline minus candidate
own = result.uniform_blocks.mean(dim=1)                    # (9,): the data's own score
margin = gain.mean(dim=1) / own                            # in units of the data's own score
margin_error = gain.std(dim=1) / result.num_blocks**0.5 / own  # its standard error
print(f"order 3:  {margin[3]:.2f} +- {margin_error[3]:.2f}")
print(f"headline: {margin[0]:.3f} +- {margin_error[0]:.3f}")
assert margin[3] > 3 * margin_error[3]
```

```text
order 3:  0.22 +- 0.02
headline: 0.016 +- 0.005
```

## The dichotomized Gaussian: signs of a correlated normal vector

A *dichotomized Gaussian* is the law of the signs of a multivariate normal vector. Draw a normal
vector $X$ with mean vector $\mu$ and correlation matrix $R$, and keep only the sign of each
coordinate. The latent mean $\mu_i$ sets how often spin $i$ is $+1$, and the latent correlation
$\rho_{ij} = R_{ij}$ sets how strongly spins $i$ and $j$ agree. The model can reproduce the
$2 \times 2$ table of any one pair of spins, and a draw costs one normal vector per row.

Taking signs weakens a correlation. The function that turns a latent correlation into a spin
correlation is the model's *link*. At zero latent means it is $r = (2/\pi) \arcsin \rho$
(Figure 1, left): a latent 0.5 becomes 0.33, and weak correlations shrink by the factor
$2/\pi \approx 0.64$. To reproduce a spin correlation $r$, the fit must therefore ask for the
stronger latent correlation $\rho = \sin(\pi r / 2)$. The latent correlation that a pair's table
implies under this model is the pair's *tetrachoric correlation*. Giving every pair its own is
the *tetrachoric match* of the figures, and it is what `fit` does. Away from zero means the link
has no closed form, and `fit` solves one scalar equation per pair (*Methods*).

The right panel shows what the inversion buys. The shortcut is to hand the spins' own mean and
covariance to the sampler as if they were the latent parameters; `examples/baselines.py` calls it
the *spin-space match*. It realizes $(2/\pi) \arcsin r$ where $r$ was asked for, so every
correlation comes out too weak.

![Two panels. Left: spin correlation against latent correlation; the solid curve runs from (-1, -1) through the origin to (1, 1), below the dashed identity line for positive latent correlation and above it for negative. Right: realized against target spin correlation; the tetrachoric match is the diagonal, and the spin-space match is a flatter dash-dotted curve that meets it only at -1, 0 and 1.](media/link_function.png)

**Figure 1.** The link at zero latent means, plotted from its closed form by
`examples/baselines.py`. Left: the link (solid) against the identity (dashed); the two agree only
at $0$ and $\pm 1$. Right: the spin correlation that each match realizes for a target $r$. The
tetrachoric match lands on the target (solid diagonal); the spin-space match falls short of it
(dash-dotted).

The example data show the gap. `draw` builds spins 0 and 1 from latent normals with
correlation $0.8^2 = 0.64$. The link would give their spins a correlation of 0.44 at zero means;
at the means of these two spins it gives 0.42. The fit recovers the latent value:

```python
pair = DichotomizedGaussian(2)
pair.fit(train[:, :2])
spin_correlation = float(torch.corrcoef(train[:, :2].T)[0, 1])
latent_correlation = float(pair.corr[0, 1])
print(f"spins {spin_correlation:.2f}, latent {latent_correlation:.2f}")
assert abs(spin_correlation - 0.424) < 0.06 and abs(latent_correlation - 0.64) < 0.08
```

```text
spins 0.42, latent 0.64
```

## In the model, the pairs determine every higher order

The dichotomized Gaussian has no parameter beyond the means and the pairwise correlations, so
its moments of order three and above follow from them. For data that come from the family, a
correct pairwise match is then a match at every order, and an incorrect one loses more at each
order. Figure 2 shows both on synthetic data. The tetrachoric match captures all of the
data's weight at the orders 2, 4 and 6: the example prints 1.00 at order 2 and 1.00 at order 4.
The spin-space match captures 0.87 at order 2 and 0.70 at order 4, and less again at order 6.
Each of its latent correlations is too weak by a factor near $2/\pi$, and an order-$k$ moment
multiplies $k/2$ of them (*Methods*).

![Line chart of the captured share of the data's order-k weight at interaction orders 2, 4 and 6. The tetrachoric match stays at 1.0 at orders 2 and 4 and reads 1.09 at order 6, where its error bar reaches from 0.95 to 1.23; the bars widen as the order grows. The spin-space match falls from about 0.87 at order 2 to about 0.70 at order 4 and 0.45 at order 6, close to a dotted heuristic curve.](media/captured_by_order.png)

**Figure 2.** Captured share of the data's order-$k$ weight for two matches fitted to the same
synthetic data by `examples/baselines.py`. The data are a dichotomized Gaussian of 12 spins
with zero latent means; three shared random factors and independent noise make up its latent
correlation matrix. The matches are fitted to 32,768 rows. As many rows, drawn independently,
are the reference, scored in 16 blocks of 2,048 rows. The figure shows the *resolved* orders:
those, among the orders 1 to 8 that the example examines, where the data's own weight exceeds
three of its standard errors. Here they are 2, 4 and 6: odd orders vanish at zero means, and
order 8 is not resolved at this number of rows.
Bars reach two standard errors of the captured share to either side (`captured_share`).
Triangles: `DichotomizedGaussian.fit`. Diamonds: the spin-space match. Crosses: the
weak-correlation heuristic $1 - (1 - (2/\pi)^{k/2})^2$ for the spin-space match.

For data outside the family, the same mechanism sets what the baseline can and cannot do. In a
clean fit it reproduces orders 1 and 2; the next section says when it cannot. At higher orders it
carries the structure that a thresholded normal vector with those pairs would have. Whatever
else the data hold, it misses, as it misses the planted three-spin term of the example data.

## Pairwise solutions need not fit together: the projection

`fit` solves each pair on its own, and nothing forces the `dim * (dim - 1) / 2` solutions to be
the correlations of one normal vector. A *correlation matrix* is symmetric with a unit diagonal
and no negative eigenvalue (positive semidefinite). `fit` asks a little more of the matrix it
stores: every eigenvalue must be at least $10^{-4}$, the *eigenvalue floor*. When the matrix of
pairwise solutions fails that, `fit` stores the nearest matrix that passes. Finding it is the
*nearest-correlation-matrix problem*; "nearest" is meant in the Frobenius norm, the root of the
summed squared entry differences.

The pairwise solutions fail to fit together for three reasons. The first is structural: some
sets of tables cannot come from any normal vector. Take four spins whose rows are the six
configurations with exactly two $+1$, equally often. Every pair of spins has correlation $-1/3$
and a tetrachoric correlation close to $-1/2$. Four normal variables cannot all be correlated at
$-1/2$: their correlation matrix would have the eigenvalue $1 + 3 \cdot (-1/2) \lt 0$, and $-1/3$
is the limit. The projection, 14 iterations in our run, moves every latent correlation by 0.165, to
$-0.3333$. The model's spins then correlate at $-0.216$ instead of $-0.333$. The move is larger
than 0.09, the sampling error of one pairwise solution at 300 rows, so the fit warns:

```python
import itertools

two_plus = [
    [1.0 if spin in plus else -1.0 for spin in range(4)]
    for plus in itertools.combinations(range(4), 2)
]
data = torch.tensor(two_plus).repeat(50, 1)  # 300 rows: each of the six configurations 50 times
tight = DichotomizedGaussian(4)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    tight.fit(data)                          # the projection converges, and it warns
print(f"{caught[0].category.__name__}: {caught[0].message}")
info = tight.fit_info
print(info["projection_iterations"], round(info["projection_max_change"], 3))
print(round(float(tight.corr[0, 1]), 4))
assert len(caught) == 1 and "moved a latent correlation by 0.165" in str(caught[0].message)
assert info["projection_iterations"] > 0 and abs(float(tight.corr[0, 1]) + 0.3333) < 1e-4
```

```text
RuntimeWarning: the correlation projection moved a latent correlation by 0.165, more than the sampling error of one pairwise solution, (pi/2)/sqrt(N) = 0.0907 at N = 300 rows: the model does not match every pairwise table of the data (fit_info['projection_max_change'] carries the move)
14 0.165
-0.3333
```

The second reason is sampling noise. Each pairwise solution carries its own estimation error, and
enough independent errors make the matrix indefinite even when the data do come from a normal
vector. This is the common case for wide data (*Limitations*).

The third reason is a pair stored at the cap. Such a pair puts the smallest eigenvalue at or
below the floor. The projection then runs, unless rounding leaves that eigenvalue exactly at the
floor, as it can for exact copies of a column: those cost at most one iteration and a change
near $10^{-15}$. For near-copies it took about ten iterations in our runs and moved no
correlation by more than $10^{-4}$.

Whatever the reason, `projection_max_change` is the largest move of a latent correlation. Hold it
against the estimation error of one pairwise solution. For uncorrelated spins that are
*balanced*, each $+1$ with probability one half, that error is $(\pi/2)/\sqrt{N}$ (*Limitations*).
`fit` makes this comparison and warns when the move is the larger of the two. The projection has
then changed a pairwise table by more than the sampling noise of one pair explains, as it does
for the four spins above. A smaller move is silent, and `fit_info` still records it. The
projection never changes the means.

The warning does not say which of the three reasons applies, and with few rows per spin sampling
noise alone raises it. We fitted 140 seeded data sets drawn from the model's own family, where
only noise can make the pairwise solutions disagree. `N` ran from 100 to 4,000, with 2 to 16
rows per spin and at most 500 spins. The projection ran in 88 of the fits. For independent
balanced spins the move stayed below the threshold, at most 0.59 of it. The other family is a
variant of the one of Figure 2. Its latent correlation matrix is built the same way, from three
shared random factors and independent noise. It differs in its number of spins, 6 to 500 in
place of 12, and in its latent means, spread evenly from $-0.6$ to $0.6$ in place of zero. For
this family the move stayed below the threshold at 8 and 16 rows per spin, at most 0.96 of it.
At 2 rows per spin it exceeded the threshold in 10 of 15 fits, and at 4 rows per spin in 2 of
15. The largest move was 1.39 times the threshold, and those 12 fits warned. A warning on data
with about four rows per spin or fewer may therefore be noise.

## Methods

`DichotomizedGaussian.fit` takes four steps. It smooths the counts of the data into target
probabilities and sets each latent mean from its target. It then solves each pair for its latent
correlation, except the pairs of a single-sign column, and projects the matrix of solutions onto
the nearest valid correlation matrix. This section defines the model and derives what each step
solves.

**Notation.** A row is $s \in \lbrace -1, +1 \rbrace^d$ with $d$ = `dim`, and the data have
$N$ rows $s_\ell$. $\varphi$ and $\Phi$ are the standard normal density and distribution
function. For standard normal $Z_1, Z_2$ with correlation $\rho$,
$\Phi_2(a, b; \rho) = P(Z_1 \le a, Z_2 \le b)$ is the bivariate normal distribution function, and
its density is

$$
\varphi_2(a, b; \rho) = \frac{1}{2\pi\sqrt{1 - \rho^2}}
\exp\left(-\frac{a^2 - 2\rho a b + b^2}{2(1 - \rho^2)}\right).
$$

### The model and its one- and two-spin laws

**Definition.** The dichotomized Gaussian (Emrich and Piedmonte 1991; Macke et al. 2009) with
latent means $\mu \in \mathbb R^d$ and latent correlation matrix $R$ is the law of
$s_i = \operatorname{sign}(X_i)$ for $X \sim \mathcal N(\mu, R)$, with
$\operatorname{sign}(0) = +1$. The unit diagonal of $R$ loses no generality, because rescaling
$X_i$ does not change its sign. `sample` draws exactly this: a standard normal vector
$\varepsilon$ in float64, then $X = \mu + L\varepsilon$ with the Cholesky factor $L L^\top = R$.

Write $X = \mu + Z$ with $Z \sim \mathcal N(0, R)$ and $\rho_{ij} = R_{ij}$. Then

$$
P(s_i = +1) = P(Z_i \ge -\mu_i) = \Phi(\mu_i),
$$

$$
P(s_i = +1, s_j = +1) = P(-Z_i \le \mu_i, -Z_j \le \mu_j) = \Phi_2(\mu_i, \mu_j; \rho_{ij}),
$$

because $(-Z_i, -Z_j)$ has the law of $(Z_i, Z_j)$. The other three cells of the pair's table
follow from the two marginals, so the table has three free numbers and the pair law three
parameters. In moments, $E[s_i] = 2\Phi(\mu_i) - 1$ and

$$
E[s_i s_j] = 4\Phi_2(\mu_i, \mu_j; \rho_{ij}) - 2\Phi(\mu_i) - 2\Phi(\mu_j) + 1 .
$$

### The tetrachoric correlation exists and is unique

**Plackett's identity.** $\partial \Phi_2(a, b; \rho) / \partial \rho = \varphi_2(a, b; \rho)$.

*Proof.* The pair $(Z_1, Z_2)$ has the characteristic function
$\exp(-(\xi^2 + 2\rho \xi \eta + \eta^2)/2)$, so its density is the Fourier integral

$$
\varphi_2(u, v; \rho) = \frac{1}{4\pi^2} \iint
\exp\left(-i(\xi u + \eta v) - \frac{\xi^2 + 2\rho \xi \eta + \eta^2}{2}\right) d\xi d\eta .
$$

Differentiating once in $\rho$ multiplies the integrand by $-\xi\eta$, and so does
differentiating once in $u$ and once in $v$. Hence
$\partial \varphi_2 / \partial \rho = \partial^2 \varphi_2 / \partial u \partial v$, and
integrating over $u \le a$, $v \le b$ gives the identity. $\blacksquare$

The density is positive, so $\Phi_2(a, b; \rho)$ increases strictly in $\rho$. As $\rho$ runs
over $(-1, 1)$ it covers the open interval between the *Fréchet-Hoeffding bounds*
$\max(0, \Phi(a) + \Phi(b) - 1)$ and $\min(\Phi(a), \Phi(b))$, which bound the joint probability
of any two events with these marginals. For marginals $p_i, p_j$ and any joint probability
$p_{ij}$ strictly between the bounds, exactly one $\rho$ solves

$$
\Phi_2\left(\Phi^{-1}(p_i), \Phi^{-1}(p_j); \rho\right) = p_{ij} .
$$

**Definition.** That root is the *tetrachoric correlation* of the table (Pearson's term).

**A single integral for $\Phi_2$.** At $\rho = 0$ the variables are independent. Integrating
Plackett's identity from there over the correlation gives a single integral, which Genz (2004)
reports from Drezner and Wesolowsky (1990). The substitution $\rho' = \sin\theta$ turns it into

$$
\Phi_2(a, b; \rho) = \Phi(a)\Phi(b) + \frac{1}{2\pi} \int_0^{\arcsin \rho}
\exp\left(-\frac{a^2 - 2ab\sin\theta + b^2}{2\cos^2\theta}\right) d\theta .
$$

This is equation (3) of Genz (2004), who writes it for the upper-orthant probability
$L(h, k, \rho) = P(Z_1 \gt h, Z_2 \gt k) = \Phi_2(-h, -k; \rho)$. The equation number was checked
in the author's preprint.

**Zero thresholds.** In the fit the arguments $a = \mu_i$ and $b = \mu_j$ are the latent means,
also called *thresholds*. At $a = b = 0$ the integrand is one, so
$\Phi_2(0, 0; \rho) = 1/4 + \arcsin(\rho) / (2\pi)$, and the moment formula above reduces to the
link of Figure 1, $E[s_i s_j] = (2/\pi) \arcsin \rho_{ij}$. This is Sheppard's theorem.

### The targets: smoothed tables

Let $n_i$ count the rows with $s_i = +1$ and $n_{ij}$ the rows with $s_i = s_j = +1$. Both come
from the column sums $c_i = \sum_\ell s_{\ell i}$ and the Gram matrix
$G_{ij} = \sum_\ell s_{\ell i} s_{\ell j}$, which `fit` accumulates in one pass:
$n_i = (N + c_i)/2$ and $n_{ij} = (N + c_i + c_j + G_{ij})/4$. The targets add a pseudo-count of
$1/4$ to each of the four cells of every pair's table:

$$
p_i = \frac{n_i + 1/2}{N + 1}, \qquad p_{ij} = \frac{n_{ij} + 1/4}{N + 1} .
$$

The smoothing has three properties.

1. *Each marginal gets the Jeffreys estimate.* $p_i$ is the posterior mean of a binomial frequency
   under the Jeffreys prior $\mathrm{Beta}(1/2, 1/2)$.
2. *Every table is proper and interior.* The four smoothed cells of a pair agree with the two
   smoothed marginals, sum to one, and are each at least $1 / (4(N + 1))$. So $0 \lt p_i \lt 1$,
   the latent mean $\mu_i = \Phi^{-1}(p_i)$ is finite, and $p_{ij}$ lies strictly between the
   Fréchet-Hoeffding bounds: the tetrachoric correlation exists even for a table with empty
   cells.
3. *The moments shrink by one part in $N + 1$.* With the moments of the data
   $\hat m_i = c_i / N$ and $\hat q_{ij} = G_{ij} / N$, the targets satisfy
   $2p_i - 1 = \tfrac{N}{N+1} \hat m_i$ and
   $4p_{ij} - 2p_i - 2p_j + 1 = \tfrac{N}{N+1} \hat q_{ij}$. The model is fitted to the first and
   second moments of the data, each multiplied by $N / (N + 1)$.

`IndependentBernoulli` does not smooth: its `p` holds $n_i / N$.

### Solving one pair

For each pair, `fit` solves $F(\rho) = \Phi_2(\mu_i, \mu_j; \rho) - p_{ij} = 0$ by a safeguarded
Newton iteration, 32,768 pairs at a time.

- **Start.** $\rho_0 = \sin(\pi \hat r / 2)$, where
  $\hat r = (p_{ij} - p_i p_j) / \sqrt{p_i (1 - p_i) p_j (1 - p_j)}$ is the Pearson correlation
  of the two spins under the smoothed table (its *phi coefficient*). By Sheppard's theorem this
  start is the exact root at zero thresholds.
- **Bracket.** The root is sought in $[-0.9999, 0.9999]$. Each round evaluates $F$ at the current
  $\rho$ and moves one end of the bracket there, according to the sign of $F$. This is valid
  because $F$ increases.
- **Step.** The Newton step $\rho - F(\rho) / \varphi_2(\mu_i, \mu_j; \rho)$ uses Plackett's
  identity for the derivative. It is taken when it is finite and falls strictly inside the
  bracket; otherwise the round bisects the bracket.
- **Stop.** A pair stops when $\lvert F(\rho) \rvert \le 10^{-12}$, or when its bracket is at
  most $10^{-10}$ wide. In the second case it takes the midpoint, where its gap can reach
  $6 \times 10^{-10}$: half the width times the largest density at the cap, 11.3. A pair that
  has done neither after 100 rounds counts in `nonconverged_pairs`.
- **Cap.** When the probability at $\pm 0.9999$ still misses the target by more than $10^{-12}$,
  the pair is not iterated on: it is stored at $\pm 0.9999$ and counts in `boundary_pairs`.
- **Single-sign columns.** A pair that involves a column with a single sign is not solved, and
  its latent correlation is set to zero. Its smoothed table does have a root, but the column
  carries no information on the pair: the root would reflect the pseudo-counts alone.
  `constant_columns` counts these columns.

The constants have these roles. The tolerance $10^{-12}$ is a probability, far below the sampling
error of any table cell. The bracket width $10^{-10}$ is a correlation, five orders of magnitude
below the resolution $1/\sqrt{N}$ of data of fewer than $10^{10}$ rows. Bisection alone
narrows the bracket to that width in 35 rounds, so the limit of 100 is a safety margin. In our
scans of 800,000 pairs the slowest took 22 rounds, and typical fits took 5 to 10. The cap keeps
the solve away from $\lvert \rho \rvert = 1$, where the density $\varphi_2$ is singular. It
equals the correlation at which a pair on its own reaches the eigenvalue floor of the projection,
$1 - 0.9999 = 10^{-4}$.

### Evaluating $\Phi_2$

Each evaluation of $F$ takes the single integral above with a 96-node Gauss-Legendre rule on
$[0, \arcsin \rho]$, then clamps the result to the Fréchet-Hoeffding bounds, so that rounding
cannot produce an impossible table. We measured the error against two independent oracles: Owen's
T function (Owen 1956, in the form of Patefield and Tandy 2000), which the tests also use, and a
30-digit integration of $\int_{-\infty}^{a} \varphi(u) \Phi((b - \rho u)/\sqrt{1 - \rho^2}) du$.
For thresholds within $\pm 4$ and correlations drawn uniformly up to the cap, the error stayed
below $10^{-15}$; the tests bound it by $10^{-13}$. The hard case is a pair of nearly equal
thresholds near $\rho = 1$, or nearly opposite ones near $\rho = -1$, where the integrand has a
thin boundary layer. There the number of nodes and the cap decide the accuracy together:

| Nodes | $\lvert \rho \rvert = 0.999$ | $0.9999$, the cap | $0.99999$ | $0.999999$ |
|---|---|---|---|---|
| 64 | below $10^{-15}$ | $6 \times 10^{-11}$ | $6 \times 10^{-8}$ | $2 \times 10^{-6}$ |
| 96, as used | below $10^{-15}$ | $9 \times 10^{-15}$ | $4 \times 10^{-10}$ | $1 \times 10^{-7}$ |
| 128 | below $10^{-15}$ | $3 \times 10^{-15}$ | $3 \times 10^{-12}$ | $6 \times 10^{-9}$ |

Each entry is the largest error over 400,000 threshold pairs within $\pm 5$, half of them nearly
equal or nearly opposite. The 96 nodes are what keeps the quadrature below the solver's tolerance
up to the cap; neither constant can be loosened alone.

### From pairwise solutions to a correlation matrix

Let $\tilde R$ be the symmetric, unit-diagonal matrix of pairwise solutions. `fit` stores the
solution of the nearest-correlation-matrix problem with the eigenvalue floor $\delta = 10^{-4}$:

$$
\min_R \lVert R - \tilde R \rVert_F \quad \text{subject to} \quad
R = R^\top, \quad R_{ii} = 1, \quad \lambda_{\min}(R) \ge \delta .
$$

The feasible set is the intersection of two closed convex sets: the symmetric matrices whose
eigenvalues are at least $\delta$, and those with a unit diagonal. Each has an explicit
projection. $P_S$ replaces every eigenvalue below $\delta$ by $\delta$; $P_U$ resets the diagonal
to one. The code runs Algorithm 3.3 of Higham (2002), alternating projections with Dykstra's
correction, with the eigenvalue floor in place of the positive semidefinite cone. From
$Y_0 = W_0 = \tilde R$ and $D_0 = 0$, iteration $t$ computes

$$
A_t = Y_{t-1} - D_{t-1}, \qquad W_t = P_S(A_t), \qquad
D_t = W_t - A_t, \qquad Y_t = P_U(W_t) .
$$

The correction $D$ makes the iterations converge to the nearest point of the intersection, where
plain alternation would stop at some point of it. The loop ends when the largest of the relative
changes $\lVert W_t - W_{t-1} \rVert_F / \lVert W_t \rVert_F$,
$\lVert Y_t - Y_{t-1} \rVert_F / \lVert Y_t \rVert_F$ and
$\lVert Y_t - W_t \rVert_F / \lVert Y_t \rVert_F$ is at most $10^{-8}$, or after 2,000
iterations, with a warning. The last $Y_t$ is passed once more through $P_S$ and rescaled to a
unit diagonal. The stored matrix is therefore always symmetric, with an exact unit diagonal, and
positive definite, so that `sample` can take its Cholesky factor. After convergence its smallest
eigenvalue is $\delta$ up to the stopping tolerance.

Three properties follow.

1. *A valid matrix is left alone.* If $\lambda_{\min}(\tilde R) \ge \delta$, no iteration runs
   and `corr` equals $\tilde R$ exactly.
2. *The projection does not move away from any valid matrix.* For every correlation matrix $C$
   with $\lambda_{\min}(C) \ge \delta$, the solution $R$ satisfies
   $\lVert R - C \rVert_F \le \lVert \tilde R - C \rVert_F$, as for any projection onto a convex
   set. If the data are a dichotomized Gaussian whose latent matrix has no eigenvalue below
   $\delta$, that matrix is such a $C$: the projection cannot move the estimate away from it.
3. *The means survive, the tables do not.* The diagonal stays one, so
   $P(s_i = +1) = \Phi(\mu_i) = p_i$ after the projection. A pair whose latent correlation moved
   by $\Delta\rho$ has its joint probability moved by about
   $\varphi_2(\mu_i, \mu_j; \rho_{ij}) \Delta\rho$.

### What the fit matches

| Quantity of the fitted model | Equals | Exceptions |
|---|---|---|
| $P(s_i = +1) = \Phi(\mu_i)$ | the smoothed marginal $p_i$, to rounding | none: it holds for single-sign columns and after a projection |
| $P(s_i = +1, s_j = +1) = \Phi_2(\mu_i, \mu_j; R_{ij})$ | the smoothed cell $p_{ij}$, to the solver's stopping rule | the cases that the clean-fit rule of *Diagnostics* excludes: pairs at the cap, pairs with a single-sign column, unconverged pairs, and every pair once the projection has run |
| Moments of order three and above | whatever $\mu$ and $R$ imply | they are not fitted |

"Equals" is a statement about the model's law. A finite draw from it carries its own sampling
noise.

### Beyond order two

**Every order is determined.** The probability of a row $s$ is the probability that $X$ falls in
the orthant that $s$ names, the region where every coordinate has the sign that $s$ gives it. It
is a function of $\mu$ and $R$ alone. The family has $d + d(d - 1)/2$ parameters, and orders one
and two use them all.

**Zero means.** If $\mu = 0$, then $X$ and $-X$ have the same law, and so do $s$ and $-s$: every
moment of odd order vanishes. For a set $I$ of even size $k$ and weak correlations,

$$
E\left[\prod_{i \in I} s_i\right] \approx \left(\frac{2}{\pi}\right)^{k/2}
\sum_{\text{pairings of } I} \prod_{\text{pairs } \lbrace i, j \rbrace} \rho_{ij} .
$$

The sum runs over the $(k - 1)!!$ ways to split $I$ into pairs. It arises as follows. Expand the
sign function in Hermite polynomials: its first coefficient is $E\lvert Z \rvert = \sqrt{2/\pi}$,
and the lowest power of the correlations in the product comes from that term in every factor.
What remains is the mean of a product of $k$ jointly normal variables, which is the sum over
pairings of the products of their correlations. The pattern is that of a normal vector: a moment
of order $k$ is built from pair correlations. The first correction lowers the moment by the
relative amount $k(k - 2)\rho / 6$ for equal positive correlations $\rho$, which we confirmed
against an exact integral at $k = 4, 6, 8$. The formula therefore describes weakly correlated
spins, and low orders best.

**The spin-space match loses a factor per order.** It uses the spin correlations
$r_{ij} \approx (2/\pi) \rho_{ij}$ as latent correlations. Each pairing then shrinks by
$(2/\pi)^{k/2}$, so its order-$k$ moments are about $\gamma_k = (2/\pi)^{k/2}$ times those of the
data. The order-$k$ score is the mean squared difference of the order-$k$ moments, and the data's
weight is their mean square. A model whose moments are $\gamma$ times the data's therefore
captures $1 - (1 - \gamma)^2$: 0.868, 0.646 and 0.449 at $k = 2, 4, 6$, the dotted line of
Figure 2. Stronger correlations lose less: at equal latent correlations of 0.2 the order-4 factor
is 0.44, not 0.41. This is why the measured point at order 4 sits above the line.

**Nonzero means.** Moments of odd order are then present too, again as functions of $\mu$ and
$R$ alone.

## Limitations

- **A margin over the dichotomized Gaussian is not a pure measure of higher-order learning.** The
  model is one distribution with the fitted means and pairwise tables, chosen because it is cheap
  to fit and to sample. It is not the maximum-entropy distribution with those moments. That one
  is the exponential family with one parameter per spin and one per pair, known as the Ising
  model or as a Boltzmann machine without hidden units. The two can differ at the higher orders,
  in either direction. On the law of the example data they barely do: the maximum-entropy
  model captures 0.80 of order 3 and 0.86 of order 4, the dichotomized Gaussian 0.80 and 0.84.
- **The baselines give samples, not probabilities.** No method returns the probability of a row,
  so a baseline can be scored only through its samples.
- **The pairwise match holds only in a clean fit, and an unclean fit can be silent.** The targets
  are the smoothed tables. The match is lost at the cap, at unsolved pairs, at single-sign
  columns and whenever the projection runs. A projection that moves every latent correlation by
  at most $(\pi/2)/\sqrt{N}$ raises no warning, so read `fit_info` after every fit and apply the
  clean-fit rule of *Diagnostics*.
- **Wide data trigger the projection.** Sampling noise alone makes the matrix of pairwise
  solutions indefinite once `dim` is not small against `N`. For independent balanced spins the
  onset is near `dim = 0.16 N`. There the smallest eigenvalue of the correlation matrix of the
  data is close to $(1 - \sqrt{d/N})^2$, and the inverse link $\sin(\pi r / 2)$, of slope $\pi/2$ at
  zero, stretches its distance from one by $\pi/2$. Our fits agreed: at `N = 4000` the projection
  never ran at 620 spins and always at 660. Correlated spins reach the onset sooner, and how much
  sooner depends on the data. In one synthetic family, three latent factors with unequal means,
  the projection never ran at `dim = N/82` and always from `dim = N/47` on. A dataset of 784
  spins and 60,000 rows, at `dim = N/77`, is near that onset. The largest move of a latent
  correlation stayed below 0.03 at the onset. It ranged from 0.01 to 0.2 for `N` between four
  and ten times `dim`, and reached 0.3 to 0.4 once `N` fell below `dim`. A move above
  $(\pi/2)/\sqrt{N}$ raises a warning, whatever its cause (*Warnings*).
- **Nearly identical or opposite spins are decorrelated slightly.** The cap admits a spin
  correlation of at most 0.991 at balanced means. Two balanced spins that disagree in fewer than
  0.45% of rows are stored at the cap, as are identical balanced columns from 112 rows on. The
  model's copies of them then disagree in 0.45% of rows. A spin that implies another one is
  solved normally when their frequencies are far apart, as 20% and 60% were in our check.
- **A column with a single sign becomes an independent spin.** `DichotomizedGaussian` draws its
  missing sign with probability $1/(2(N + 1))$ and counts the column in `constant_columns`;
  `IndependentBernoulli` keeps the column constant.
- **Rare spins have noisy latent correlations.** For uncorrelated spins the delta method gives a
  pairwise solution the standard error
  $\sqrt{p_i (1 - p_i) p_j (1 - p_j)} / (\varphi(\mu_i) \varphi(\mu_j) \sqrt{N})$. That is
  $(\pi/2)/\sqrt{N} \approx 1.6/\sqrt{N}$ for balanced spins, and $2.9/\sqrt{N}$, $4.5/\sqrt{N}$
  and $8.4/\sqrt{N}$ when both spins are $+1$ in 10%, 5% and 2% of rows. A simulation at
  $N = 4096$ agreed within 4%.
- **Cost grows with the square and the cube of `dim`.** The statistics take one pass of
  $O(N d^2)$ operations, the solve handles $d(d - 1)/2$ pairs in 5 to 10 rounds of quadrature,
  and every iteration of the projection is an eigendecomposition of $O(d^3)$. Our timings come
  from synthetic correlated spins with unequal means at 16,384 rows, where the projection ran
  for about 20 to 60 iterations. On four threads of a server CPU, a fit took 4 to 7 s at 1,000
  spins and
  about 40 s at 2,000 spins. On one NVIDIA L4 GPU it took 2 to 4 s and 8 to 16 s. The projection
  held about ten `(dim, dim)` float64 matrices at its peak, measured at 2,000 and 3,000 spins; at
  10,000 spins that count gives 7.5 GiB. The pair solve held about 0.15 GiB, whatever `N` and
  `dim`, plus three such matrices. `sample(num_samples)` holds two `(num_samples, dim)` float64
  tensors while it draws: draw in batches when `num_samples * dim` is large.

## References

- Drezner, Z., and Wesolowsky, G. O. (1990). On the computation of the bivariate normal
  integral. *Journal of Statistical Computation and Simulation* 35(1-2):101-107.
  DOI [10.1080/00949659008811236](https://doi.org/10.1080/00949659008811236).
  A single integral over the correlation for the bivariate normal distribution function, known
  here through the account of Genz (2004).
- Emrich, L. J., and Piedmonte, M. R. (1991). A Method for Generating High-Dimensional
  Multivariate Binary Variates. *The American Statistician* 45(4):302-304.
  DOI [10.1080/00031305.1991.10475828](https://doi.org/10.1080/00031305.1991.10475828).
  Cited for the dichotomized Gaussian by the package's docstring and by Macke et al. (2009).
- Genz, A. (2004). Numerical computation of rectangular bivariate and trivariate normal and t
  probabilities. *Statistics and Computing* 14(3):251-260.
  DOI [10.1023/B:STCO.0000035304.20635.31](https://doi.org/10.1023/B:STCO.0000035304.20635.31).
  Equation (3), checked in the author's preprint, is the single integral in the angle, written
  for the upper-orthant probability.
- Higham, N. J. (2002). Computing the nearest correlation matrix—a problem from finance.
  *IMA Journal of Numerical Analysis* 22(3):329-343.
  DOI [10.1093/imanum/22.3.329](https://doi.org/10.1093/imanum/22.3.329).
  Algorithm 3.3 is the alternating projection with Dykstra's correction that `fit` runs.
  Section 2 gives, after Theorem 2.5, the three-by-three example that the tests reproduce
  (checked in the author's eprint).
- Macke, J. H., Berens, P., Ecker, A. S., Tolias, A. S., and Bethge, M. (2009). Generating
  Spike Trains with Specified Correlation Coefficients. *Neural Computation* 21(2):397-423.
  DOI [10.1162/neco.2008.02-08-713](https://doi.org/10.1162/neco.2008.02-08-713).
  Models binary population patterns with the dichotomized Gaussian, under that name (p. 398).
- Owen, D. B. (1956). Tables for Computing Bivariate Normal Probabilities. *The Annals of
  Mathematical Statistics* 27(4):1075-1090.
  DOI [10.1214/aoms/1177728074](https://doi.org/10.1214/aoms/1177728074).
  The T function behind the tests' oracle.
- Patefield, M., and Tandy, D. (2000). Fast and Accurate Calculation of Owen's T Function.
  *Journal of Statistical Software* 5(5):1-25.
  DOI [10.18637/jss.v005.i05](https://doi.org/10.18637/jss.v005.i05).
  The form of Owen's formula that the tests use.

## Code and tests

`dwave/plugins/torch/models/baselines.py` holds the module: the three classes, `Baseline`,
`BASELINES`, and the private bivariate-normal solver and projection behind `fit`.
`examples/baselines.py` is the runnable example: `python examples/baselines.py --outdir docs/media`
prints the captured shares quoted above and writes the two figures of this page, and the
figure of the quick start beside them.
`tests/test_baselines.py` holds the tests; run them from the repository root with
`python -m unittest tests.test_baselines`. The table lists the claims of this page that they pin.
`tests/test_documentation.py` executes every `python` block of this page, in order. The other
measurements quoted here ("we measured", "in our runs") come from one-off checks made while this
page was written.

| Claim | Tests |
|---|---|
| Quadrature against Owen's T function, to $10^{-13}$, and to $10^{-12}$ at the cap | `TestBivariateNormalCdf.test_matches_owens_t_on_a_random_scan`, `test_matches_owens_t_on_nearly_equal_and_opposite_thresholds_at_the_cap` |
| Plackett's identity | `TestBivariateNormalCdf.test_pdf_is_the_correlation_derivative_of_the_cdf` |
| The solve returns its target to $10^{-12}$ and flags only unreachable targets | `TestBivariateNormalInvert` |
| Smoothed means, and the closed form $\sin(\tfrac{\pi}{2} \tfrac{N}{N+1} r)$ on balanced columns | `TestDichotomizedGaussian.test_estimate_means_are_jeffreys_smoothed_probit_frequencies`, `test_estimate_on_balanced_columns_is_the_sine_closed_form` |
| Higham's three-by-three example (Higham 2002, Section 2, after Theorem 2.5), and the two-plus configurations that force the projection | `TestNearestCorrelation.test_higham_2002_example`, `TestDichotomizedGaussian.test_symmetric_two_plus_configurations_force_the_projection` |
| Single-sign columns warn, decouple and are counted; the warnings point at the line that called `fit` | `TestDichotomizedGaussian.test_degenerate_column_warns_and_decouples`, `test_boundary_warning_is_attributed_to_the_caller` |
| A projection warns when it moves a latent correlation by more than $(\pi/2)/\sqrt{N}$ and is silent below; the message gives both numbers | `TestDichotomizedGaussian.test_projection_warns_beyond_the_sampling_error_of_a_pair` |
| `fit` refuses bits, integers, booleans and anything but a tensor; `sample` refuses a negative `num_samples`; before `fit`, every baseline draws fair coins | `TestCheckFitInput`, `TestRegistry.test_every_baseline_checks_its_inputs`, `TestIndependentBernoulli.test_an_unfitted_baseline_is_the_uniform_one` |
| `fit_info` holds the seven keys of *Diagnostics* | `TestDichotomizedGaussian.test_fit_stores_a_projected_correlation_matrix_and_diagnostics` |
| A known dichotomized Gaussian is recovered, and samples reproduce the fitted moments | `TestDichotomizedGaussian.test_recovers_a_known_dichotomized_gaussian`, `test_samples_reproduce_the_fitted_moments` |
| The factor is kept between draws; a loaded state samples without refitting | `TestDichotomizedGaussian.test_cholesky_factor_is_kept_until_the_correlations_change`, `test_state_dict_round_trip_samples_without_refitting` |
| The registry and the shared interface | `TestRegistry` |
