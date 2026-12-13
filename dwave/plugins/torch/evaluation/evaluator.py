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

One :class:`Evaluator` holds a reference sample of floating spins in ``{-1, +1}``, typically the
test split of a dataset, blocked once, and scores samples of generative models against it with
the battery of :mod:`dwave.plugins.torch.kernels`:

- ``score(xquery)`` and ``blocked(xqueries)`` are the exactly unbiased blocked estimates of
  :mod:`dwave.plugins.torch.evaluation.estimator` for a sample against the reference, with
  standard errors over blocks, read against ``uniform_score()``, the reference's own distance
  from the analytic uniform distribution;
- ``calibrate(train, val)`` fits the weights of the headline kernel on two calibration samples
  and holds them.

Every result is indexed by *profile*: ``[0]`` the headline kernel (the Gaussian kernel, or the
alpha row, a nonnegative combination of the order kernels with weights ``alpha``, while kernel
weights are held) and ``[k]`` the order-``k`` kernel for ``k = 1..dim``. The weights follow the
two-level rule: equal weights on the orders a sample of the reference's size can measure
(resolved on the calibration data, and at least ``ratio`` times the per-order noise floor of real
data scored against real data), a small weight on every other order, returned as a
:class:`Calibration` record; the reference enters the calibration only through its block count,
never through its rows, so the kernel is not chosen from the rows it scores against.

The computation runs in the reference's dtype on its device: samples to score and calibration
samples are cast and moved there, which is exact for spins. As a differentiable training loss,
the same battery is
:func:`~dwave.plugins.torch.nn.functional.maximum_mean_discrepancy_loss`, which takes the
weights an evaluator holds as its ``alpha``. ``docs/evaluation.md`` carries definitions,
preconditions, figures, and references.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from dwave.plugins.torch.evaluation.estimator import (
    BlockedScores,
    Uniform,
    _block_histograms,
    _check_exact_counting,
    _Histograms,
    _reference_histograms,
    _scores_from_histograms,
    validate_spin_matrix,
)
from dwave.plugins.torch.kernels import _validate_alpha, kernel_profiles

__all__ = ["Calibration", "Evaluator"]

# The least number of blocks of a sample: each block standard deviation then rests on at least
# seven degrees of freedom
_MIN_BLOCKS = 8


def _mean_se(per_block: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and standard error of the mean over axis 1 of ``(K, B)`` per-block estimates."""
    return per_block.mean(dim=1), per_block.std(dim=1) / math.sqrt(per_block.shape[1])


def _count_blocks(sample: torch.Tensor, name: str, block_size: int) -> int:
    """The number of blocks of ``block_size`` rows that ``sample`` holds.

    Raises:
        ValueError: If the rows are not a whole number of at least :data:`_MIN_BLOCKS` blocks.
    """
    rows = sample.shape[0]
    if rows % block_size:
        raise ValueError(
            f"{name} has {rows} rows, not a whole number of blocks of block_size={block_size}: "
            f"trim it to {rows - rows % block_size} rows, or choose a block size dividing its "
            "rows"
        )
    if rows // block_size < _MIN_BLOCKS:
        raise ValueError(
            f"too few blocks: {name} has {rows} rows at block_size={block_size}, "
            f"B={rows // block_size} < {_MIN_BLOCKS}; lower block_size, or supply "
            f">= {_MIN_BLOCKS * block_size} rows"
        )
    return rows // block_size


@dataclass(frozen=True)
class Calibration:
    """What :meth:`Evaluator.calibrate` fitted: the two-level kernel weights and what set them.

    Every tensor is on the reference's device and holds one entry per order ``1..dim``:
    ``alpha``, ``fourier_weight``, ``se``, ``noise`` and ``shares`` in the reference's dtype, and
    the boolean mask ``measurable``.

    Attributes:
        alpha (torch.Tensor): The kernel weights the evaluator now holds; they sum to 1, so the
            calibrated alpha row has the unit diagonal of every fixed kernel. Two levels:
            ``(1 - floor) / m`` on each of the ``m`` measurable orders and ``floor / (dim - m)``
            on each other order; flat when no order, or every order, is measurable.
        fourier_weight (torch.Tensor): The calibration data's per-coefficient Fourier weight
            per order, its ``uniform_score`` pooled over the ``train`` and ``val`` blocks.
        se (torch.Tensor): The standard error of ``fourier_weight`` over the pooled blocks.
        measurable (torch.Tensor): The measurable orders, a boolean mask, the gate that sets
            the weights: an order is measurable when its weight is resolved,
            ``fourier_weight - 3 se > 0``, and reaches the noise floor ``ratio`` times over,
            ``fourier_weight >= ratio * noise`` with ``noise > 0``.
        noise (torch.Tensor): The noise floor per order: the standard error, over
            ``test_blocks`` blocks, of real data scored against real data (the first
            ``val``-sized rows of ``train`` against the ``val`` blocks), what a sample that
            reproduces the law scores at that order.
        ratio (float): How many times the noise floor the data's weight had to reach, as passed.
        test_blocks (int): The block count the noise floor was scaled to.
        floor (float): ``eps``, the total weight the unmeasurable orders share, as passed: a
            floor of the weights, not the noise floor.
        effective_floor (float): The weight floor in force: ``eps`` when some but not all orders
            are measurable, 1 when none is (flat weights by default), 0 when all are.
        shares (torch.Tensor): Each order's share of the alpha row's baseline on the calibration
            data, ``alpha_k f_k / sum_j alpha_j f_j``, where the headline's baseline lives; NaN
            when that baseline is not positive.
        num_blocks (int): The number of pooled calibration blocks.
    """

    alpha: torch.Tensor
    fourier_weight: torch.Tensor
    se: torch.Tensor
    measurable: torch.Tensor
    noise: torch.Tensor
    ratio: float
    test_blocks: int
    floor: float
    effective_floor: float
    shares: torch.Tensor
    num_blocks: int


class Evaluator:
    """A blocked reference sample, the kernel battery in force, and the scores against it.

    Construction validates the reference (floating spins in ``{-1, +1}``), cuts it into blocks
    of ``block_size`` rows (it must hold a whole number of at least eight blocks, so that each
    block standard deviation rests on at least seven degrees of freedom) and allocates the fixed
    profile table in its dtype on its device. The reference half of every score (the blocks' own
    histograms and their distance from the uniform distribution) is computed on first use and
    cached, so scoring many samples against one evaluator pays for it once. Blocks are cut in
    storage order and nothing is shuffled: like every sample scored, the reference must hold
    independent and identically distributed (IID) rows in an unstructured order, so a sample
    whose order is structured (sorted by label, grouped by hardware run) is permuted once
    before it is handed over.

    The reference is held out from whatever produced the samples it scores: typically the test
    split of a dataset, whose training and validation splits calibrate the headline kernel
    (:meth:`calibrate`). Another reference is another evaluator, which shares the calibrated
    kernel through ``alpha=``. A reference that the calibration read, such as the validation
    split, is then scored under a kernel fitted to its own rows: that serves the choice between
    models during training, not a score to report.

    Args:
        reference (torch.Tensor): The reference sample, a ``(rows, dim)`` floating spin matrix.
        block_size (int): Rows per block, ``r``. Defaults to 4096, which is sized for large
            samples (a 60,000-row sample trimmed to 57,344 rows gives 14 blocks); smaller
            samples want a smaller block. Work is ``O(rows * r * dim)`` per model, and the smallest
            resolvable misfit scales like ``1 / sqrt(rows * r)``.
        alpha (torch.Tensor, optional): Kernel weights over orders ``1..dim`` to hold from the
            start, for example the ``alpha`` of a :class:`Calibration`; see the :attr:`alpha`
            property. Defaults to ``None``, the Gaussian headline.

    Attributes:
        reference (torch.Tensor): The reference sample, as passed.
        dim (int): The number of spins.
        block_size (int): Rows per block.
        num_blocks (int): ``B``, the number of blocks of the reference.

    Raises:
        ValueError: If the reference fails
            :func:`~dwave.plugins.torch.evaluation.validate_spin_matrix`, ``block_size`` is
            below 2, the rows are not a whole number of at least eight blocks, the dtype cannot
            count ``dim`` or ``block_size^2`` exactly, or ``alpha`` is invalid.
    """

    def __init__(
        self,
        reference: torch.Tensor,
        block_size: int = 4096,
        alpha: torch.Tensor | None = None,
    ) -> None:
        validate_spin_matrix(reference, "reference")
        self.reference = reference
        self.dim = int(reference.shape[1])
        if block_size < 2:
            raise ValueError(f"block_size must be >= 2, got {block_size!r}")
        self.block_size = int(block_size)
        self.num_blocks = _count_blocks(reference, "reference", self.block_size)
        _check_exact_counting(reference.dtype, self.dim, self.block_size)
        # Row 0 of the fixed rows is the Gaussian kernel, never the alpha row; row k the order-k
        # profile. Allocated in the reference's dtype on its device.
        self._fixed_rows = kernel_profiles(self.dim, reference.dtype, reference.device)
        self._xx: torch.Tensor | None = None  # the blocks' own histograms
        self._uniform_fixed: torch.Tensor | None = None  # (dim + 1, B) uniform arm
        self._alpha: torch.Tensor | None = None
        self.alpha = alpha

    # -- the battery in force -----------------------------------------------------------

    @property
    def alpha(self) -> torch.Tensor | None:
        """The kernel weights over orders ``1..dim`` in force, or ``None``.

        While weights are held, profile 0 is the alpha row ``sum_k alpha_k K_k / C(dim, k)``,
        whose Walsh eigenvalue at order ``k`` is ``alpha_k / C(dim, k)``: proper for every
        admissible ``alpha``, strictly proper exactly when every weight is positive, and a zero
        weight switches its order off. Nothing is normalized: the row's scale is the weights'
        own (its value at distance 0 is ``sum_k alpha_k``), and only the weights
        :meth:`calibrate` fits sum to 1. By linearity every alpha-row per-block score is the
        same combination of the order rows'; the alpha row's standard error is the spread of
        those combined block scores, not a combination of the order rows' standard errors.
        Assigning ``None`` returns profile 0 to the Gaussian kernel. The tensor is held as a
        copy in the reference's dtype on its device, so weights that were saved, or fitted by
        another evaluator, are assigned as they are.

        Raises:
            ValueError: On assignment, if the value is not a 1-D tensor of ``dim`` finite,
                nonnegative entries with at least one positive.
        """
        return self._alpha

    @alpha.setter
    def alpha(self, weights: torch.Tensor | None) -> None:
        if weights is None:
            self._alpha = None
            return
        _validate_alpha(weights, self.dim)
        self._alpha = weights.detach().to(self._fixed_rows, copy=True)

    @property
    def profiles(self) -> torch.Tensor:
        """The ``(dim + 1, dim + 1)`` profile table in force, row ``j`` the profile of entry ``j``.

        Row 0 is the alpha row while weights are held, else the Gaussian kernel; rows
        ``1..dim`` are the order kernels of :func:`~dwave.plugins.torch.kernels.kernel_profiles`.
        """
        if self._alpha is None:
            return self._fixed_rows
        head = self._alpha @ self._fixed_rows[1:]
        return torch.cat([head[None], self._fixed_rows[1:]], dim=0)

    @property
    def profile_names(self) -> tuple[str, ...]:
        """The row names of :attr:`profiles`: the headline, then ``"order k"`` for ``k = 1..dim``.

        The headline is ``"alpha"`` while weights are held, else ``"gaussian"``.
        """
        head = "gaussian" if self._alpha is None else "alpha"
        return (head, *(f"order {k}" for k in range(1, self.dim + 1)))

    def _with_headline(self, scores: torch.Tensor) -> torch.Tensor:
        """Swap the alpha combination of the order entries into entry 0 while weights are held.

        ``scores`` is profile-indexed on axis 0, ``(dim + 1, ...)``, and comes back unchanged
        when no weights are held.
        """
        if self._alpha is None:
            return scores
        head = torch.einsum("k,k...->...", self._alpha, scores[1:])
        return torch.cat([head[None], scores[1:]], dim=0)

    def calibrate(
        self,
        train: torch.Tensor,
        val: torch.Tensor,
        ratio: float = 10.0,
        eps: float = 1e-3,
        test_blocks: int | None = None,
    ) -> Calibration:
        """Fit the two-level kernel weights on two calibration samples and hold them.

        Order by order, the rule asks whether a sample of the reference's size that *misses*
        the order's structure can be told from one that reproduces it, and weights the orders
        where it can equally. Three steps:

        1. ``f_k`` and ``se_k``, the per-order scores of ``train`` and ``val`` against the
           analytic uniform distribution, pooled block by block, with their mean and standard
           error over the pooled blocks, and the resolution gate ``f_k - 3 se_k > 0``: an order
           whose estimate is within three standard errors of zero carries no demonstrable
           structure;
        2. the noise floor ``noise_k``, the per-order standard error, over ``test_blocks``
           blocks, of real data scored against real data: the first ``val``-sized rows of
           ``train`` are scored against the ``val`` blocks, each order's block standard
           deviation is taken, and it is scaled by ``1 / sqrt(test_blocks)``. A sample that
           reproduces the law scores at about this level at order ``k`` (a degenerate
           U-statistic); one that misses the order's structure scores about ``f_k``;
        3. the gate: order ``k`` is *measurable* when it is resolved and ``f_k >= ratio *
           noise_k`` with ``noise_k > 0``. Both conditions are needed: an unresolved ``f_k`` is
           estimation noise, yet at the middle orders it still exceeds the noise floor by
           chance. The measurable orders share ``1 - eps`` equally and every other order shares
           ``eps``, so the row stays characteristic; with no measurable order the weights are
           flat (a :class:`RuntimeWarning` says so), and with every order measurable they are
           flat.

        The weights depend on the calibration samples alone (the reference enters only through
        its block count), so every model then meets one kernel on the same blocks, and the
        kernel was not chosen from the rows it scores against. The calibration samples are the
        training and validation splits of the data the reference was held out from; they are
        cast to the reference's dtype and moved to its device.

        Args:
            train (torch.Tensor): The first calibration sample, a spin matrix with ``dim``
                columns in a whole number of at least eight blocks, and at least as many rows as
                ``val``; typically the split models are fit on.
            val (torch.Tensor): The second calibration sample, likewise blocked.
            ratio (float): How many times the noise floor the data's weight must reach; finite
                and positive. Defaults to 10.
            eps (float): The total weight of the unmeasurable orders, spread evenly over them,
                the floor of the weights; in ``(0, 1)``. Defaults to ``1e-3``.
            test_blocks (int, optional): Blocks of the sample the weights will score against;
                at least 1. Defaults to ``None``, the reference's count.

        Raises:
            ValueError: If ``ratio`` is not a finite positive number, ``eps`` is not in
                ``(0, 1)``, ``test_blocks`` is below 1, a calibration sample is not a spin
                matrix of ``dim`` columns in whole blocks, or ``train`` holds fewer rows than
                ``val`` (no real sample of ``val``'s size to score against it). The weights held
                are then unchanged.

        Warns:
            RuntimeWarning: If no order is measurable (the calibration samples carry no resolved
                structure a reference-sized sample can see above its noise floor), so the weights
                held are flat by default, not by choice.

        Returns:
            Calibration: ``alpha`` (the weights now held; they sum to 1), ``fourier_weight`` and
            ``se``, ``measurable`` (the measurable orders), ``noise`` (the noise floor per order),
            ``ratio`` and ``test_blocks`` as used, ``floor`` (``eps``), ``effective_floor``
            (``eps``; 1 with no measurable order, 0 with every order measurable), ``shares``,
            and ``num_blocks``.
        """
        if not (math.isfinite(ratio) and ratio > 0.0):
            raise ValueError(f"ratio must be a finite number > 0, got {ratio!r}")
        if not (0.0 < eps < 1.0):
            raise ValueError(f"eps must lie in (0, 1), got {eps!r}")
        blocks_to_score = self.num_blocks if test_blocks is None else int(test_blocks)
        if blocks_to_score < 1:
            raise ValueError(f"test_blocks must be >= 1, got {test_blocks!r}")
        # The calibration samples are references of their own: blocked and validated alike
        calibration = {}
        for name, sample in (("train", train), ("val", val)):
            sample = sample.to(device=self.reference.device, dtype=self.reference.dtype)
            validate_spin_matrix(sample, name)
            if sample.shape[1] != self.dim:
                raise ValueError(
                    f"{name} must have dim={self.dim} columns like the reference, got "
                    f"{sample.shape[1]}"
                )
            _count_blocks(sample, name, self.block_size)
            calibration[name] = Evaluator(sample, self.block_size)
        n_val = calibration["val"].reference.shape[0]
        if calibration["train"].reference.shape[0] < n_val:
            raise ValueError(
                f"train has {calibration['train'].reference.shape[0]} rows but val has {n_val}: "
                "the noise floor scores the first val-sized rows of train against val, so train "
                "must hold at least that"
            )
        n = self.dim

        blocks = torch.cat(
            [evaluator._reference_half()[1][1:] for evaluator in calibration.values()], dim=1
        )
        fourier_weight, se = _mean_se(blocks)
        resolved = fourier_weight - 3.0 * se > 0
        # the noise floor: real data against real data, per order, as a reference-sized sample
        # sees it
        real = calibration["train"].reference[:n_val]
        per_block = calibration["val"].blocked({"real": real}).scores[1:, 0, :]
        noise = per_block.std(dim=1) / math.sqrt(blocks_to_score)
        measurable = resolved & (noise > 0) & (fourier_weight >= ratio * noise)
        m = int(measurable.sum())
        if m == 0:
            warnings.warn(
                "Evaluator.calibrate: no order is measurable (the calibration samples carry no"
                f" resolved structure at {ratio:g} times the noise floor a sample of"
                f" {blocks_to_score} blocks sees), so the weights held are flat by default, not"
                " by choice",
                RuntimeWarning,
                stacklevel=2,
            )
        if m == 0 or m == n:
            alpha = torch.full_like(fourier_weight, 1.0 / n)
            effective_floor = 1.0 if m == 0 else 0.0
        else:
            high = torch.tensor(
                (1.0 - eps) / m, dtype=fourier_weight.dtype, device=fourier_weight.device
            )
            low = torch.tensor(
                eps / (n - m), dtype=fourier_weight.dtype, device=fourier_weight.device
            )
            alpha = torch.where(measurable, high, low)
            effective_floor = eps
        self.alpha = alpha  # held as a copy; the record below carries the same values
        baseline = alpha @ fourier_weight
        shares = (
            alpha * fourier_weight / baseline
            if baseline > 0
            else torch.full_like(fourier_weight, math.nan)
        )
        return Calibration(
            alpha=alpha,
            fourier_weight=fourier_weight,
            se=se,
            measurable=measurable,
            noise=noise,
            ratio=float(ratio),
            test_blocks=blocks_to_score,
            floor=eps,
            effective_floor=effective_floor,
            shares=shares,
            num_blocks=int(blocks.shape[1]),
        )

    # -- the cached reference half, and the samples scored against it --------------------

    def _reference_half(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The cached reference half: its within-block histograms and its uniform arm.

        Returns the ``(B, dim + 1)`` histograms and the ``(dim + 1, B)`` per-block fixed-battery
        scores of the reference against the analytic uniform distribution, computed on first
        use.
        """
        if self._xx is None or self._uniform_fixed is None:
            xx = _reference_histograms(self.reference, self.num_blocks)
            reference_only = _Histograms(("uniform",), xx, {}, {}, self.block_size)
            self._xx = xx
            self._uniform_fixed = _scores_from_histograms(self._fixed_rows, reference_only)[
                :, 0, :
            ]
        return self._xx, self._uniform_fixed

    def _queries(
        self, xqueries: Mapping[str, torch.Tensor | Uniform]
    ) -> tuple[dict[str, torch.Tensor | None], int]:
        """Validate the query models once, cast to the reference's dtype on its device; ``None``
        marks the analytic uniform model.

        Returns:
            tuple[dict[str, torch.Tensor | None], int]: The samples by name, and the number of
            blocks they are scored on: the common block count of the sampled queries, or the
            reference's when every query is the uniform marker.
        """
        if not xqueries:
            raise ValueError("xqueries must name at least one model")
        samples: dict[str, torch.Tensor | None] = {}
        rows = None
        for name, y in xqueries.items():
            if isinstance(y, Uniform):
                samples[name] = None
                continue
            y = y.to(device=self.reference.device, dtype=self.reference.dtype)
            validate_spin_matrix(y, name)  # validate once, not per block
            if y.shape[1] != self.dim:
                raise ValueError(
                    f"model {name!r} must have dim={self.dim} columns like the reference, got "
                    f"{y.shape[1]}"
                )
            _count_blocks(y, f"model {name!r}", self.block_size)
            if y.shape[0] > self.reference.shape[0]:
                raise ValueError(
                    f"model {name!r} has {y.shape[0]} rows, more than the "
                    f"{self.reference.shape[0]} of the reference: score at most that many"
                )
            if rows is not None and y.shape[0] != rows:
                raise ValueError(
                    f"model {name!r} has {y.shape[0]} rows, the models before it {rows}: models "
                    "scored together meet the same blocks, so their samples hold the same "
                    "number of rows"
                )
            rows = y.shape[0]
            samples[name] = y
        return samples, self.num_blocks if rows is None else rows // self.block_size

    # -- evaluation --------------------------------------------------------------------

    def blocked(self, xqueries: Mapping[str, torch.Tensor | Uniform]) -> BlockedScores:
        """Per-block scores of several query models against the reference, under the battery in
        force.

        Every query is scored against the same blocks, which pairs every comparison between
        them: per-block differences between two models cancel the noise of the reference.
        Samples with fewer rows than the reference are scored against its leading blocks.

        Args:
            xqueries (Mapping[str, torch.Tensor | Uniform]): Query models by name: a spin matrix
                with ``dim`` columns, of any dtype and on any device, whose rows are a whole
                number of at least eight blocks and at most the rows of the reference, the same
                for every sample; or :data:`~dwave.plugins.torch.evaluation.UNIFORM` for the
                analytic uniform distribution.

        Raises:
            ValueError: If ``xqueries`` is empty, or a query is not such a spin matrix.

        Returns:
            BlockedScores: A record whose ``scores`` has shape ``(dim + 1, M, B)``,
            profile-indexed, ``B`` being the number of blocks of the samples.
        """
        samples, num_blocks = self._queries(xqueries)
        xx, _ = self._reference_half()
        reference = self.reference[: num_blocks * self.block_size]
        histograms = _block_histograms(reference, samples, num_blocks, xx=xx[:num_blocks])
        fixed = _scores_from_histograms(self._fixed_rows, histograms)  # (dim + 1, M, B)
        return BlockedScores(
            histograms.model_names, self._with_headline(fixed), num_blocks, self.block_size
        )

    def score(self, xquery: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Blocked ``MMD^2`` estimate of one sample against the reference, with its standard
        error.

        Smaller is better; the population value is zero exactly when the sample's law matches
        the reference's on every order the kernel sees, and at entry ``k`` the unit is the mean
        squared error per order-``k`` parity coefficient (bounded by 4). Read it against
        :meth:`uniform_score`: a model whose score at order ``k`` equals the data's weight there
        has captured nothing at that order (``1 - scores[k] / data[k]`` is the fraction of the
        weight it captured), and one at noise level has captured all of it this sample size
        resolves. On that scale ``se[k] / data[k]`` is the standard error of the score alone: it
        leaves out the error of ``data[k]``, so the fraction is read only where ``data[k]``
        stands many standard errors above zero. The coefficients are raw moments, not cumulants:
        a law with nonzero means has nonzero moments at every order, so a model of independent
        spins at the data's means can capture part of the weight at orders above 1 without
        modelling any interaction. Near an exact match the per-block estimates are degenerate
        U-statistics, so ``scores / se`` is a descriptive signal-to-noise ratio, not an exact
        test statistic. Estimates are unbiased, hence sometimes negative; nothing is clipped.

        Args:
            xquery (torch.Tensor): The generated sample: a spin matrix with ``dim`` columns, of
                any dtype and on any device, independent of the reference, with IID rows in an
                unstructured storage order. Its rows are a whole number of at least eight
                blocks and at most the rows of the reference; a sample with fewer rows than the
                reference is scored against the reference's leading blocks, with a standard
                error over that many blocks.

        Raises:
            ValueError: If ``xquery`` is not such a spin matrix.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``(scores, se)``, two ``(dim + 1,)`` tensors in
            the reference's dtype on its device, the per-profile estimates and their standard
            errors over the blocks.
        """
        blocked = self.blocked({"xquery": xquery})
        return _mean_se(blocked.scores[:, 0, :])

    def uniform_score(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The reference's own distance from the analytic uniform distribution, with standard
        errors.

        At entry ``k`` this is the data's *Fourier weight* at order ``k``, the mean squared
        order-``k`` Walsh coefficient: the structure the data carry there, which is what a model
        without structure at that order scores, estimated without a sample of the uniform
        distribution and without cross-term noise (the
        :data:`~dwave.plugins.torch.evaluation.UNIFORM` arm of
        :func:`~dwave.plugins.torch.evaluation.blocked_scores`), then cached. An order where this
        weight sits within its standard error of zero carries no measurable structure at this
        sample size. The Fourier weights of any sample are those of an evaluator that holds it
        as its reference.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: ``(scores, se)`` as in :meth:`score`.
        """
        _, uniform_fixed = self._reference_half()
        return _mean_se(self._with_headline(uniform_fixed))
