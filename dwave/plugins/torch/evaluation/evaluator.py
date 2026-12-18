# Copyright 2026 D-Wave
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The kernel-score battery as an evaluation score.

One :class:`Evaluator` holds a reference, a matrix of spins in float32 or float64 that is
typically the test split of a dataset, blocked once. It scores samples of generative models
against the reference with the battery of :mod:`dwave.plugins.torch.kernels`:

- ``score(spins)`` and ``blocked(samples)`` are the exactly unbiased blocked estimates of
  :mod:`dwave.plugins.torch.evaluation.estimator` for one sample and for several samples
  against the reference, and ``uniform_score()`` is the reference's own score against the
  analytic uniform distribution. All three return one record,
  :class:`~dwave.plugins.torch.evaluation.Scores`, with standard errors over blocks;
- :func:`calibrate` fits weights for the headline kernel on two splits of the data and returns
  them in a :class:`Calibration` record. It changes nothing: the caller assigns the weights,
  ``evaluator.alpha = calibration.alpha``.

Every result has one entry per *profile* along its kernel axis: ``[0]`` the headline kernel
(the Gaussian kernel, or the alpha row, a nonnegative combination of the order kernels with
weights ``alpha``, while kernel weights are held) and ``[k]`` the order-``k`` kernel for
``k = 1..dim``. The weights that :func:`calibrate` fits follow the two-level rule: equal weights
on the orders a sample of the reference's size can measure (resolved on the calibration data,
and at least ``ratio`` times the per-order noise floor of real data scored against real data),
and a small weight on every other order. The rule reads the two calibration splits and two
numbers, the block size and the block count of the reference. It never reads the rows of a
reference, so the kernel is not chosen from the rows it scores against.

The computation runs in the dtype of the reference on its device: samples to score are checked
as passed, then cast and moved there, which is exact for spins. As a differentiable training
loss, the same battery is
:func:`~dwave.plugins.torch.nn.functional.maximum_mean_discrepancy_loss`, which takes the
weights an evaluator holds as its ``alpha``. ``docs/evaluation.md`` carries definitions,
preconditions, figures, and references.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch

from dwave.plugins.torch.evaluation.estimator import (
    UNIFORM,
    Scores,
    Uniform,
    blocked_scores,
    distance_counts,
    unchecked_blocked_scores,
)
from dwave.plugins.torch.kernels import kernel_profiles, validate_alpha
from dwave.plugins.torch.spins import validate_spins

__all__ = ["Calibration", "Evaluator", "calibrate"]

# The least number of blocks of a reference or a sample: each block standard deviation then
# rests on at least seven degrees of freedom
_MIN_BLOCKS = 8
# The tensors of a Scores record: copied when the record that an evaluator keeps is handed out
_TENSOR_FIELDS = (
    "scores",
    "standard_errors",
    "blocks",
    "uniform_blocks",
    "sample_duplicates",
    "cross_duplicates",
)


def _validate_spin_matrix(spins: torch.Tensor, name: str, *, dim: int | None = None) -> None:
    """Raise unless ``spins`` is a non-empty ``(rows, dim)`` matrix of spins in float32 or
    float64.

    :func:`~dwave.plugins.torch.spins.validate_spins` checks the type, the floating dtype, the
    two dimensions and the values. The two further conditions are those of the estimator, which
    counts Hamming distances in the dtype of the spins and is wrong in half precision. They are
    checked here as well, under the argument's own name and before a sample is cast.
    """
    validate_spins(spins, name, dim=dim, ndim=2)
    if spins.dtype not in (torch.float32, torch.float64):
        raise ValueError(
            f"{name} must be float32 or float64, got {spins.dtype}: the scores count Hamming "
            "distances with torch.histc, which misplaces half-precision values (wrong scores "
            "from about 300 spins). Cast it with `.float()` or `.double()`."
        )
    if spins.numel() == 0:
        raise ValueError(
            f"{name} must be a non-empty (rows, dim) matrix, got shape {tuple(spins.shape)}."
        )


def _validate_count(count: int, name: str, *, minimum: int = 1) -> int:
    """Return ``count`` as an ``int``, and raise :class:`ValueError` unless it is a whole
    number of at least ``minimum``.

    A fraction, such as a block size of 32.5, is refused and not truncated: the scores would be
    those of another count than the caller asked for. A float that holds a whole number is
    accepted.
    """
    try:
        whole = int(count)
    except (TypeError, ValueError, OverflowError, RuntimeError):  # None, NaN, inf, a tensor
        whole = None
    if whole is None or whole != count or whole < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {count!r}")
    return whole


def _count_blocks(spins: torch.Tensor, name: str, block_size: int) -> int:
    """The number of blocks of ``block_size`` rows that ``spins`` holds.

    Raises:
        ValueError: If the rows are not a whole number of at least :data:`_MIN_BLOCKS` blocks.
    """
    rows = spins.shape[0]
    num_blocks = rows // block_size
    # Too few rows first: the advice to trim would otherwise name fewer rows than eight blocks,
    # and no rows at all for a matrix shorter than one block
    if num_blocks < _MIN_BLOCKS:
        raise ValueError(
            f"too few blocks: {name} has {rows} rows at block_size={block_size}, "
            f"B={num_blocks} < {_MIN_BLOCKS}; lower block_size, or supply "
            f">= {_MIN_BLOCKS * block_size} rows"
        )
    if rows % block_size:
        raise ValueError(
            f"{name} has {rows} rows, not a whole number of blocks of block_size={block_size}: "
            f"trim it to {num_blocks * block_size} rows, or choose a block size dividing its "
            "rows"
        )
    return num_blocks


@dataclass(frozen=True)
class Calibration:
    """What :func:`calibrate` fitted: the two-level kernel weights and what set them.

    Every tensor is on the device of ``train`` and holds one entry per order ``1..dim``:
    ``alpha``, ``fourier_weight``, ``standard_error``, ``noise`` and ``shares`` in the dtype of
    ``train``, and the boolean mask ``measurable``.

    Attributes:
        alpha (torch.Tensor): The kernel weights that were fitted. Nothing holds them yet:
            assign them to an evaluator, ``evaluator.alpha = calibration.alpha``, or pass them
            to its constructor or to a loss. They sum to 1, so the calibrated alpha row has the
            unit diagonal of every fixed kernel. Two levels: ``(1 - floor) / m`` on each of the
            ``m`` measurable orders and ``floor / (dim - m)`` on each other order; flat when no
            order, or every order, is measurable.
        fourier_weight (torch.Tensor): The calibration data's per-coefficient Fourier weight
            per order: its score against the uniform distribution, pooled over the ``train``
            and ``val`` blocks.
        standard_error (torch.Tensor): The standard error of ``fourier_weight`` over the pooled
            blocks.
        measurable (torch.Tensor): The measurable orders, a boolean mask, the gate that sets
            the weights: an order is measurable when its weight is resolved,
            ``fourier_weight - 3 * standard_error > 0``, and reaches the noise floor ``ratio``
            times over, ``fourier_weight >= ratio * noise`` with ``noise > 0``.
        noise (torch.Tensor): The noise floor per order: the standard error, over
            ``test_blocks`` blocks, of real data scored against real data (the first
            ``val``-sized rows of ``train`` against the ``val`` blocks), what a sample that
            reproduces the law scores at that order.
        ratio (float): How many times the noise floor the data's weight had to reach, as passed.
        test_blocks (int): The block count the noise floor was scaled to, as passed.
        floor (float): ``eps``, the total weight the unmeasurable orders share, as passed: a
            floor of the weights, not the noise floor.
        effective_floor (float): The weight floor in force: ``eps`` when some but not all orders
            are measurable, 1 when none is (flat weights by default), 0 when all are.
        shares (torch.Tensor): Each order's part of the alpha row's baseline on the calibration
            data, ``alpha_k f_k / sum_j alpha_j f_j``, where the headline's baseline lives. The
            parts sum to 1; NaN when that baseline is not positive.
        num_blocks (int): The number of pooled calibration blocks.
    """

    alpha: torch.Tensor
    fourier_weight: torch.Tensor
    standard_error: torch.Tensor
    measurable: torch.Tensor
    noise: torch.Tensor
    ratio: float
    test_blocks: int
    floor: float
    effective_floor: float
    shares: torch.Tensor
    num_blocks: int


def calibrate(
    *,
    train: torch.Tensor,
    val: torch.Tensor,
    block_size: int,
    test_blocks: int,
    ratio: float = 10.0,
    eps: float = 1e-3,
) -> Calibration:
    """Fit the two-level kernel weights of a headline on two splits of the data.

    The function changes nothing. It returns the weights in a record, and the caller puts them
    to use, ``evaluator.alpha = calibration.alpha``. Every argument is passed by keyword, since
    two tensors of spins meet here.

    Order by order, the rule asks whether a sample of the reference's size that *misses* the
    order's structure can be told from one that reproduces it, and weights the orders where it
    can equally. Three steps:

    1. ``f_k`` and ``s_k``: the per-order scores of ``train`` and ``val`` against the analytic
       uniform distribution are pooled block by block, and these are their mean and their
       standard error over the pooled blocks. The resolution gate is ``f_k - 3 s_k > 0``: an
       order whose estimate is within three standard errors of zero carries no demonstrable
       structure;
    2. the noise floor ``noise_k``, the per-order standard error, over ``test_blocks`` blocks,
       of real data scored against real data: the first ``val``-sized rows of ``train`` are
       scored against the ``val`` blocks, each order's block standard deviation is taken, and
       it is scaled by ``1 / sqrt(test_blocks)``. A sample that reproduces the law scores at
       about this level at order ``k`` (a degenerate U-statistic); one that misses the order's
       structure scores about ``f_k``;
    3. the gate: order ``k`` is *measurable* when it is resolved and ``f_k >= ratio *
       noise_k`` with ``noise_k > 0``. Both conditions are needed: an unresolved ``f_k`` is
       estimation noise, yet at the middle orders it still exceeds the noise floor by chance.
       The measurable orders share ``1 - eps`` equally and every other order shares ``eps``,
       so the row stays characteristic; with no measurable order the weights are flat (a
       :class:`RuntimeWarning` says so), and with every order measurable they are flat.

    The weights depend on the two calibration splits, ``block_size`` and ``test_blocks`` alone.
    Every sample then meets one kernel on the same blocks, and the kernel was not chosen from
    the rows it scores against, as long as the reference is not one of the two splits. They
    are the training and validation splits of the data the reference was held out from. The
    computation runs in the dtype of ``train`` on its device: ``val`` is checked as passed,
    then cast and moved there, which is exact for spins.

    Args:
        train (torch.Tensor): The first calibration split, a matrix of spins in float32 or
            float64, in a whole number of at least eight blocks, and with at least as many
            rows as ``val``; typically the split models are fit on.
        val (torch.Tensor): The second calibration split, with the columns of ``train``,
            likewise typed and blocked.
        block_size (int): Rows per block: the block size of the evaluator that will hold the
            weights, an integer of at least 2.
        test_blocks (int): The number of blocks of the reference the weights will score
            against, ``evaluator.num_blocks``; an integer of at least 1.
        ratio (float): How many times the noise floor the data's weight must reach; finite and
            positive. Defaults to 10.
        eps (float): The total weight of the unmeasurable orders, spread evenly over them, the
            floor of the weights; in ``(0, 1)``. Defaults to ``1e-3``.

    Raises:
        TypeError: If ``train`` or ``val`` is not a tensor.
        ValueError: If ``ratio`` is not a finite positive number, ``eps`` is not in ``(0, 1)``,
            ``block_size`` is not an integer of at least 2, ``test_blocks`` is not an integer
            of at least 1, ``train`` or ``val`` is not a matrix of spins in float32 or float64
            in whole blocks, ``val`` has other columns than ``train``, or ``train`` holds fewer
            rows than ``val`` (the noise floor scores as many rows of ``train`` as ``val``
            holds).

    Warns:
        RuntimeWarning: If no order is measurable (the calibration data carry no resolved
            structure that a sample of ``test_blocks`` blocks can see above its noise floor),
            so the weights are flat by default, not by choice.

    Returns:
        Calibration: ``alpha`` (the weights; they sum to 1), ``fourier_weight`` and
        ``standard_error``, ``measurable`` (the measurable orders), ``noise`` (the noise floor
        per order), ``ratio`` and ``test_blocks`` as passed, ``floor`` (``eps``),
        ``effective_floor`` (``eps``; 1 with no measurable order, 0 with every order
        measurable), ``shares``, and ``num_blocks``.
    """
    if not (math.isfinite(ratio) and ratio > 0.0):
        raise ValueError(f"ratio must be a finite number > 0, got {ratio!r}")
    if not (0.0 < eps < 1.0):
        raise ValueError(f"eps must lie in (0, 1), got {eps!r}")
    block_size = _validate_count(block_size, "block_size", minimum=2)
    test_blocks = _validate_count(test_blocks, "test_blocks")
    _validate_spin_matrix(train, "train")
    dim = int(train.shape[1])
    # Validated as passed and only then cast: a value that would round to a spin in the dtype of
    # train is refused
    _validate_spin_matrix(val, "val", dim=dim)
    val = val.to(train)
    train_blocks = _count_blocks(train, "train", block_size)
    val_blocks = _count_blocks(val, "val", block_size)
    val_rows = val.shape[0]
    if train.shape[0] < val_rows:
        raise ValueError(
            f"train has {train.shape[0]} rows but val has {val_rows}: the noise floor scores "
            "the first val-sized rows of train against val, so train must hold at least that"
        )

    table = kernel_profiles(dim, train.dtype, train.device)
    # Two calls give all three block scores: train against the uniform distribution, and real
    # data against real data, whose record also carries val against the uniform distribution
    on_train = blocked_scores(train, {"uniform": UNIFORM}, train_blocks, table)
    real = blocked_scores(val, {"real": train[:val_rows]}, val_blocks, table)
    pooled = torch.cat([on_train.uniform_blocks[1:], real.uniform_blocks[1:]], dim=1)
    num_pooled = int(pooled.shape[1])
    fourier_weight = pooled.mean(dim=1)
    standard_error = pooled.std(dim=1) / math.sqrt(num_pooled)
    resolved = fourier_weight - 3.0 * standard_error > 0
    # the noise floor: the spread of real against real, per order, as a reference of test_blocks
    # blocks sees it
    noise = real.blocks[0, 1:].std(dim=1) / math.sqrt(test_blocks)
    measurable = resolved & (noise > 0) & (fourier_weight >= ratio * noise)
    m = int(measurable.sum())
    if m == 0:
        warnings.warn(
            "calibrate: no order is measurable (the calibration data carry no resolved"
            f" structure at {ratio:g} times the noise floor a sample of {test_blocks} blocks"
            " sees), so the weights are flat by default, not by choice",
            RuntimeWarning,
            stacklevel=2,
        )
    if m == 0 or m == dim:
        alpha = torch.full_like(fourier_weight, 1.0 / dim)
        effective_floor = 1.0 if m == 0 else 0.0
    else:
        high = torch.tensor(
            (1.0 - eps) / m, dtype=fourier_weight.dtype, device=fourier_weight.device
        )
        low = torch.tensor(
            eps / (dim - m), dtype=fourier_weight.dtype, device=fourier_weight.device
        )
        alpha = torch.where(measurable, high, low)
        effective_floor = eps
    baseline = alpha @ fourier_weight
    shares = (
        alpha * fourier_weight / baseline
        if baseline > 0
        else torch.full_like(fourier_weight, math.nan)
    )
    return Calibration(
        alpha=alpha,
        fourier_weight=fourier_weight,
        standard_error=standard_error,
        measurable=measurable,
        noise=noise,
        ratio=float(ratio),
        test_blocks=test_blocks,
        floor=eps,
        effective_floor=effective_floor,
        shares=shares,
        num_blocks=num_pooled,
    )


class Evaluator:
    """A blocked reference, the kernel battery in force, and the scores against it.

    Construction validates the reference (spins in float32 or float64), cuts it into blocks
    of ``block_size`` rows (it must hold a whole number of at least eight blocks, so that each
    block standard deviation rests on at least seven degrees of freedom), counts the distances
    between the rows of every block and allocates the fixed profile table in the dtype of the
    reference on its device. The counts are the part of every score that depends on the
    reference alone. They are kept, so scoring many samples against one evaluator pays for them
    once. The entries of the reference are checked at construction and never again, and each
    sample is checked once, when it is scored. The kept counts and the single check are why the
    reference, which is held as passed, must not be modified in place. Blocks are cut in storage
    order and nothing is shuffled: like every sample scored, the reference must hold independent
    and identically distributed (IID) rows in an unstructured order, so rows whose order is
    structured (sorted by label, grouped by hardware run) are permuted once before they are
    handed over.

    The reference is held out from whatever produced the samples it scores: typically the test
    split of a dataset, whose training and validation splits calibrate the headline kernel
    (:func:`calibrate`). Another reference is another evaluator, which shares the calibrated
    kernel through ``alpha=``. A reference that the calibration read, such as the validation
    split, is then scored under a kernel fitted to its own rows: that serves the choice between
    models during training, not a score to report.

    Args:
        reference (torch.Tensor): The fixed side of every comparison, typically held-out data:
            a ``(rows, dim)`` matrix of spins in float32 or float64.
        block_size (int): Rows per block, ``r``: an integer of at least 2 that divides the rows
            and leaves at least eight blocks. It has no default, because no size suits every
            reference: 256 cuts a reference of 4,096 rows into 16 blocks, and 4096, the largest
            block of a float32 reference, cuts 60,000 rows trimmed to 57,344 into 14. Work is
            ``O(rows * r * dim)`` per sample, and the smallest resolvable misfit scales like
            ``1 / sqrt(rows * r)``.
        alpha (torch.Tensor, optional): Kernel weights over orders ``1..dim`` to hold from the
            start, for example the ``alpha`` of a :class:`Calibration`; see the :attr:`alpha`
            property. Defaults to ``None``, the Gaussian headline.

    Attributes:
        reference (torch.Tensor): The reference: the tensor that was passed, not a copy. The
            distances between its rows are counted at construction and the counts are kept, so
            do not modify it in place: a later score would combine the counts of the old rows
            with the new rows.
        dim (int): The number of spins.
        block_size (int): Rows per block.
        num_blocks (int): ``B``, the number of blocks of the reference.

    Raises:
        TypeError: If ``reference`` is not a tensor.
        ValueError: If ``reference`` is not a non-empty 2-D matrix of entries ``-1`` and ``+1``
            in float32 or float64, ``block_size`` is not an integer of at least 2, the rows are
            not a whole number of at least eight blocks, the dtype cannot count ``dim`` or
            ``block_size^2`` exactly, or ``alpha`` is invalid.
    """

    def __init__(
        self,
        reference: torch.Tensor,
        block_size: int,
        alpha: torch.Tensor | None = None,
    ) -> None:
        if not (isinstance(reference, torch.Tensor) and reference.ndim == 2):
            validate_spins(reference, "reference", ndim=2)  # not a matrix: this raises
        self.reference = reference
        self.dim = int(reference.shape[1])
        self.block_size = _validate_count(block_size, "block_size", minimum=2)
        self.num_blocks = _count_blocks(reference, "reference", self.block_size)
        if alpha is not None:
            validate_alpha(alpha, self.dim)  # before the pairs are counted: a wrong weight is cheap
        # The one check of the entries of the reference, and its part of every score. Counting
        # also refuses a dtype that cannot count dim or block_size^2 exactly, before the table
        # below is allocated
        self._counts = distance_counts(reference, self.num_blocks)
        # Row 0 of the fixed rows is the Gaussian kernel, never the alpha row; row k the order-k
        # profile. Allocated in the dtype of the reference on its device.
        self._fixed_rows = kernel_profiles(self.dim, reference.dtype, reference.device)
        self._order_names = tuple(f"order {k}" for k in range(1, self.dim + 1))
        self._alpha: torch.Tensor | None = None
        self._profiles = self._fixed_rows  # the table in force: another one while weights are held
        self._uniform: Scores | None = None  # the data's own score under the table in force
        self.alpha = alpha

    # -- the battery in force -----------------------------------------------------------

    @property
    def alpha(self) -> torch.Tensor | None:
        """The kernel weights over orders ``1..dim`` in force, or ``None``.

        While weights are held, profile 0 is the alpha row ``sum_k alpha_k K_k / C(dim, k)``,
        whose Walsh eigenvalue at order ``k`` is ``alpha_k / C(dim, k)``: proper for every
        admissible ``alpha``, strictly proper exactly when every weight is positive, and a zero
        weight switches its order off. Nothing is normalized: the row's scale is the weights'
        own (its value at distance 0 is ``sum_k alpha_k``), and only the weights that
        :func:`calibrate` fits sum to 1. By linearity every alpha-row per-block score is the
        same combination of the order rows', up to rounding; the alpha row's standard error is
        the spread of those combined block scores, not a combination of the order rows'
        standard errors. Assigning ``None`` returns profile 0 to the Gaussian kernel. The tensor
        is held as a copy in the dtype of the reference on its device, so weights that were
        saved, or fitted on other data by :func:`calibrate`, are assigned as they are. Reading
        returns a copy as well: the alpha row is formed when the weights are assigned, so
        nothing but an assignment changes the weights.

        Raises:
            ValueError: On assignment, if the value is not a 1-D tensor of ``dim`` finite,
                nonnegative entries with at least one positive.
        """
        return None if self._alpha is None else self._alpha.clone()

    @alpha.setter
    def alpha(self, weights: torch.Tensor | None) -> None:
        if weights is None:
            self._alpha, self._profiles, self._uniform = None, self._fixed_rows, None
            return
        validate_alpha(weights, self.dim)
        self._alpha = weights.detach().to(self._fixed_rows, copy=True)
        head = self._alpha @ self._fixed_rows[1:]
        self._profiles = torch.cat([head[None], self._fixed_rows[1:]], dim=0)
        self._uniform = None  # the data's own score belongs to the table that was in force

    @property
    def profiles(self) -> torch.Tensor:
        """The ``(dim + 1, dim + 1)`` profile table in force, row ``j`` the profile of entry ``j``.

        Row 0 is the alpha row while weights are held, else the Gaussian kernel; rows
        ``1..dim`` are the order kernels of :func:`~dwave.plugins.torch.kernels.kernel_profiles`.
        This is the table the evaluator scores with, not a copy: treat it as read-only. An
        evaluator that holds weights keeps a second table for them.
        """
        return self._profiles

    @property
    def profile_names(self) -> tuple[str, ...]:
        """The row names of :attr:`profiles`: the headline, then ``"order k"`` for ``k = 1..dim``.

        The headline is ``"alpha"`` while weights are held, else ``"gaussian"``. Every result
        carries these names as its ``kernel_names``.
        """
        return ("gaussian" if self._alpha is None else "alpha", *self._order_names)

    # -- the samples scored against the reference ----------------------------------------

    def _cast_samples(
        self, samples: Mapping[str, torch.Tensor | Uniform]
    ) -> tuple[dict[str, torch.Tensor | Uniform], int]:
        """Validate the samples once, then cast them to the dtype of the reference on its
        device; the uniform marker passes through.

        A sample is validated as passed and only then cast: a value that would round to a spin
        in the dtype of the reference, such as a float64 ``1 - 1e-9`` against a float32
        reference, is refused.

        Returns:
            tuple[dict[str, torch.Tensor | Uniform], int]: The samples by name, and the number
            of blocks they are scored on: their common block count, or the reference's when
            every one of them is the uniform marker.
        """
        if not isinstance(samples, Mapping):
            raise TypeError(
                "samples must be a mapping from a name to a sample or UNIFORM, got "
                f"{type(samples).__name__}: score one sample with `score`."
            )
        if not samples:
            raise ValueError("samples must name at least one sample")
        cast: dict[str, torch.Tensor | Uniform] = {}
        rows = None
        for name, sample in samples.items():
            if isinstance(sample, Uniform):
                cast[name] = sample
                continue
            _validate_spin_matrix(sample, name, dim=self.dim)  # once, not per block
            sample = sample.to(device=self.reference.device, dtype=self.reference.dtype)
            _count_blocks(sample, f"sample {name!r}", self.block_size)
            if sample.shape[0] > self.reference.shape[0]:
                raise ValueError(
                    f"sample {name!r} has {sample.shape[0]} rows, more than the "
                    f"{self.reference.shape[0]} of the reference: score at most that many"
                )
            if rows is not None and sample.shape[0] != rows:
                raise ValueError(
                    f"sample {name!r} has {sample.shape[0]} rows, the samples before it {rows}: "
                    "samples scored together meet the same blocks, so they hold the same "
                    "number of rows"
                )
            rows = sample.shape[0]
            cast[name] = sample
        return cast, self.num_blocks if rows is None else rows // self.block_size

    # -- evaluation --------------------------------------------------------------------

    def blocked(self, samples: Mapping[str, torch.Tensor | Uniform]) -> Scores:
        """Scores of several samples against the reference, under the battery in force.

        Every sample is scored against the same blocks, which pairs every comparison between
        them: per-block differences between two samples cancel the noise of the reference.
        Samples with fewer rows than the reference are scored against its leading blocks.

        Args:
            samples (Mapping[str, torch.Tensor | Uniform]): The samples to score, by name: a
                matrix of spins in float32 or float64 with ``dim`` columns, on any device,
                whose rows are a whole number of at least eight blocks and at most the rows of
                the reference, the same for every sample; or
                :data:`~dwave.plugins.torch.evaluation.UNIFORM` for the analytic uniform
                distribution. A sample is checked as passed, then cast to the dtype of the
                reference and moved to its device.

        Raises:
            TypeError: If ``samples`` is not a mapping, or a sample is not a tensor.
            ValueError: If ``samples`` is empty, or a sample is not such a matrix of spins.

        Returns:
            Scores: The record of the estimates: one sample per key of ``samples``, in its
            order, ``dim + 1`` kernels named by :attr:`profile_names`, and ``B`` blocks, the
            number of blocks of the samples.
        """
        cast, num_blocks = self._cast_samples(samples)  # the one check of every sample
        rows = num_blocks * self.block_size
        result = unchecked_blocked_scores(
            self.reference[:rows], cast, num_blocks, self._profiles,
            counts=self._counts[:num_blocks],
        )
        return replace(result, kernel_names=self.profile_names)

    def score(self, spins: torch.Tensor) -> Scores:
        """Blocked ``MMD^2`` estimate of one sample against the reference, with its standard
        error.

        Smaller is better; the population value is zero exactly when the sample's law matches
        the reference's on every order the kernel sees, and at entry ``k`` the unit is the mean
        squared error per order-``k`` parity coefficient (bounded by 4). Read it against the
        data's own score, the ``uniform_blocks`` of the result:
        :func:`~dwave.plugins.torch.evaluation.captured_share` gives the share of that score
        which the sample captured, with a standard error that counts both. A sample at noise
        level has captured all that this sample size resolves. The coefficients are raw
        moments, not cumulants: a law with nonzero means has nonzero moments at every order, so
        a model of independent spins at the data's means can capture part of the weight at
        orders above 1 without modelling any interaction. Near an exact match the per-block
        estimates are degenerate U-statistics, so ``scores / standard_errors`` is a descriptive
        signal-to-noise ratio, not an exact test statistic. Estimates are unbiased, hence
        sometimes negative; nothing is clipped.

        Args:
            spins (torch.Tensor): The sample to score: a matrix of spins in float32 or float64
                with ``dim`` columns, on any device, independent of the reference, with IID rows
                in an unstructured storage order. It is checked as passed, then cast to the
                dtype of the reference and moved to its device, which is exact for spins. Its
                rows are a whole number of at least eight blocks and at most the rows of the
                reference; a sample with fewer rows than the reference is scored against the
                reference's leading blocks, with a standard error over that many blocks.

        Raises:
            TypeError: If ``spins`` is not a tensor.
            ValueError: If ``spins`` is not such a matrix of spins.

        Returns:
            Scores: The record of one sample, named ``"sample"``: ``scores[0]`` and
            ``standard_errors[0]`` are the ``(dim + 1,)`` estimates and their standard errors
            over the blocks.
        """
        result = self.blocked({"spins": spins})  # an error of a wrong input names the argument
        return replace(result, names=("sample",))

    def uniform_score(self) -> Scores:
        """The reference's own score against the analytic uniform distribution, with standard
        errors.

        At entry ``k`` this is the data's *Fourier weight* at order ``k``, the mean squared
        order-``k`` Walsh coefficient: the structure the data carry there, which is what a
        sample without structure at that order scores. It is estimated without a sample of the
        uniform distribution and without the noise of a term across two samples (the
        :data:`~dwave.plugins.torch.evaluation.UNIFORM` case of
        :func:`~dwave.plugins.torch.evaluation.blocked_scores`), over all blocks of the
        reference. An order where this weight sits within its standard error of zero carries no
        measurable structure at this sample size. The Fourier weights of any matrix of spins
        are those of an evaluator that holds it as its reference.

        Returns:
            Scores: The record of one sample, named ``"uniform"``: ``scores[0]`` and
            ``standard_errors[0]`` are the ``(dim + 1,)`` estimates and their standard errors
            over the blocks of the reference, and ``blocks[0]`` equals ``uniform_blocks``.
        """
        if self._uniform is None:  # once per table in force: no row is read again
            self._uniform = self.blocked({"uniform": UNIFORM})
        kept = self._uniform
        return replace(kept, **{name: getattr(kept, name).clone() for name in _TENSOR_FIELDS})
