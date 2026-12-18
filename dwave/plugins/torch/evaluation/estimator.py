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
"""Blocked, exactly unbiased kernel-score estimation on spins from distance counts.

Every score here is a squared maximum mean discrepancy (MMD), ``MMD^2_kappa(P, Q)``, for a
Hamming-isotropic kernel ``kappa(s, t) = f(d_H(s, t))`` given by its profile row ``f``, one
value per Hamming distance ``0..dim`` (see :mod:`dwave.plugins.torch.kernels`). The population
value is zero when ``Q`` matches ``P`` on every interaction order the kernel sees; smaller is
better. The reference is cut once into ``B`` blocks of ``r`` rows and every sample is scored
against the *same* blocks, so per-block differences between samples cancel the noise of the
reference (the common-random-numbers device). Each block yields the estimate
:func:`~dwave.plugins.torch.kernels.unbiased_mmd` of three mean kernel values: the two means
within the reference and within the sample run over the ``r (r - 1)`` ordered pairs of distinct
rows, and the mean across the two over all ``r^2`` pairs. The estimate is exactly unbiased when
the rows of each are independent and identically distributed (IID) and the two are independent
of each other, so the ``B`` values carry a standard error.

Each block pair is reduced to its *distance counts*, the number of row pairs at every Hamming
distance, from one Gram matrix of spins. Every kernel's mean is then a dot product of its
profile row with those counts: the whole battery costs one matrix-vector product per block pair.
Nothing is cast or moved: the computation runs in the dtype of the reference, float32 or
float64, on its device, exactly while ``dim`` and ``r^2`` stay within the limits of
:func:`blocked_scores`. A tensor of another dtype or on another device raises
:class:`ValueError`.

Public units: :func:`blocked_scores` and its result :class:`Scores`; :func:`captured_share`,
which reads a result on the scale of the data's own score; :data:`UNIFORM` (the
:class:`Uniform` marker for the analytic uniform distribution, scored without a sample);
:func:`distance_counts`, the part of a score that depends on the reference alone; and
:func:`unchecked_blocked_scores`, the arithmetic of :func:`blocked_scores` without its checks,
for a caller that has checked its spins already. The
:class:`~dwave.plugins.torch.evaluation.Evaluator` is such a caller: it checks its reference
once, keeps the reference's distance counts, and checks and casts each sample once;
``docs/evaluation.md`` carries definitions, preconditions, and references.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from dwave.plugins.torch.kernels import unbiased_mmd, uniform_kernel_mean
from dwave.plugins.torch.spins import validate_spins

__all__ = [
    "UNIFORM",
    "Scores",
    "Uniform",
    "blocked_scores",
    "captured_share",
    "distance_counts",
    "unchecked_blocked_scores",
]


def _validate_spin_matrix(spins: torch.Tensor, name: str, *, dim: int | None = None) -> None:
    """Raise unless ``spins`` is a non-empty ``(rows, dim)`` matrix of spins in float32 or
    float64.

    :func:`~dwave.plugins.torch.spins.validate_spins`, the package's one check of spins, checks
    the type, the floating dtype, the two dimensions and the values. This module adds two
    conditions. The matrix holds at least one entry, because a score needs rows. Its dtype is
    float32 or float64, because the scores count Hamming distances with :func:`torch.histc` in
    the dtype of the spins, and that function misplaces half-precision distances from 256 spins
    on: a float16 reference gave wrong scores from about 300 spins.

    Raises:
        TypeError: If ``spins`` is not a tensor.
        ValueError: If ``spins`` is not 2-D, is empty, is not float32 or float64, has another
            number of columns than ``dim``, or holds an entry other than ``-1`` and ``+1``.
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

    A fraction, such as 2.5 blocks, is refused and not truncated: the scores would be those of
    another count than the caller asked for. A float that holds a whole number is accepted.
    """
    try:
        whole = int(count)
    except (TypeError, ValueError, OverflowError, RuntimeError):  # None, NaN, inf, a tensor
        whole = None
    if whole is None or whole != count or whole < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {count!r}")
    return whole


def _check_matches(tensor: torch.Tensor, name: str, reference: torch.Tensor) -> None:
    """Raise unless ``tensor`` has the dtype and the device of ``reference``.

    :func:`blocked_scores` casts and moves nothing, so a mismatch is named here instead of
    failing inside a matrix product.
    """
    if tensor.dtype != reference.dtype or tensor.device != reference.device:
        raise ValueError(
            f"{name} must have the dtype and the device of reference, {reference.dtype} on "
            f"{reference.device}, got {tensor.dtype} on {tensor.device}: blocked_scores casts "
            "nothing, so convert it with `.to(reference)`."
        )


def _validate_samples(
    samples: Mapping[str, torch.Tensor | Uniform], reference: torch.Tensor
) -> None:
    """Validate the samples, once each.

    Every sample must pass :func:`_validate_spin_matrix` and have exactly the shape, the dtype
    and the device of the reference, so block ``b`` of every sample holds the same row range;
    the :class:`Uniform` marker needs no rows. Raises :class:`TypeError` when ``samples`` is
    not a mapping or a sample is not a tensor, and :class:`ValueError` on an empty mapping or
    any other violation.
    """
    if not isinstance(samples, Mapping):
        raise TypeError(
            "samples must be a mapping from a name to a sample or UNIFORM, got "
            f"{type(samples).__name__}."
        )
    if not samples:
        raise ValueError("samples must name at least one sample")
    for name, sample in samples.items():
        if isinstance(sample, Uniform):
            continue
        _validate_spin_matrix(sample, name, dim=reference.shape[1])  # once, not per block
        _check_matches(sample, f"sample {name!r}", reference)
        if sample.shape != reference.shape:
            raise ValueError(
                f"sample {name!r} must have the same shape as reference: got "
                f"{tuple(sample.shape)} vs {tuple(reference.shape)}"
            )


def _check_exact_counting(dtype: torch.dtype, dim: int, block_size: int) -> None:
    """Refuse a ``(dtype, dim, block_size)`` at which the Gram matrices or the counts would
    round.

    A Gram entry is a sum of ``dim`` terms ``+-1`` and a count holds up to ``block_size^2``
    pairs; both are exact only while they stay within the largest integer the dtype represents
    contiguously, ``2 / eps`` (``2^24`` in float32, ``2^53`` in float64; ``eps`` is a power of
    two, so the quotient is exact). Past it ``torch.histc`` rounds its increments away silently
    (a 4097-row float32 block already miscounts by one), so ``block_size = 4096`` is the float32
    ceiling, and float64 never binds in practice.

    The number of bins, ``dim + 1``, is held to a quarter of that integer. ``torch.histc``
    places a distance ``d`` by scaling ``d + 1/2`` with the number of bins and with the width of
    the range. Each of the two operations rounds by at most one part in ``2 / eps``, so the
    result stays inside the bin of ``d`` while ``dim + 1 <= (2 / eps) / 4``, which is ``2^22``
    in float32. A scan of float32 distances found none misplaced within this bound and
    thousands at 6,000,001 spins.

    Raises:
        ValueError: If ``block_size^2`` exceeds the limit, or ``dim + 1`` a quarter of it.
    """
    limit = int(2.0 / torch.finfo(dtype).eps)  # eps is a power of two, so this is exact
    if max(4 * (dim + 1), block_size * block_size) > limit:
        raise ValueError(
            f"{dtype} counts exactly only up to {limit}: block_size^2={block_size * block_size} "
            f"must stay within it and dim + 1={dim + 1} within a quarter of it. Lower block_size "
            f"(<= {int(limit**0.5)} here) or use float64 spins"
        )


def _block_size(spins: torch.Tensor, num_blocks: int) -> int:
    """The rows per block when ``spins`` is cut into ``num_blocks`` blocks.

    Raises:
        ValueError: If ``num_blocks`` does not divide the rows or leaves fewer than two rows per
            block, or the dtype of ``spins`` cannot count ``dim`` or the squared block size
            exactly.
    """
    rows, dim = spins.shape
    if rows % num_blocks:
        raise ValueError(f"rows={rows} not divisible by num_blocks={num_blocks}")
    block_size = rows // num_blocks
    if block_size < 2:
        raise ValueError("need at least 2 rows per block for the U-statistic")
    _check_exact_counting(spins.dtype, dim, block_size)
    return block_size


@torch.no_grad()
def _pair_counts(left: torch.Tensor, right: torch.Tensor, dim: int) -> torch.Tensor:
    """Counts over ``d = 0..dim`` of the Hamming distances between the rows of two blocks.

    One Gram matrix ``left @ right.T`` gives every pairwise agreement count exactly (sums of
    ``+-1`` in the blocks' dtype), so ``d = (dim - agreement) / 2`` is an exact integer, formed
    in place; ``torch.histc`` then counts the distances into ``dim + 1`` unit bins centered on
    the integers. Returns the counts as a ``(dim + 1,)`` tensor in the blocks' dtype on their
    device. ``left @ left.T`` counts every row against itself at distance 0; the caller drops
    that diagonal.
    """
    agreement = left @ right.T
    distances = agreement.sub_(dim).mul_(-0.5)  # (dim - agreement) / 2
    return torch.histc(distances.reshape(-1), bins=dim + 1, min=-0.5, max=dim + 0.5)


def _within_counts(spins: torch.Tensor, block_size: int) -> torch.Tensor:
    """Distance counts within every block of ``spins``, with the diagonal removed.

    Returns a ``(B, dim + 1)`` table whose row ``b`` counts the ``r (r - 1)`` ordered pairs of
    distinct rows of block ``b``, the pairs of the unbiased mean kernel value within a block.
    """
    dim = spins.shape[1]
    counts = torch.stack(
        [_pair_counts(block, block, dim) for block in spins.split(block_size)]
    )
    counts[:, 0] -= block_size  # drop the diagonal (distance 0): no row is paired with itself
    return counts


def _cross_counts(
    reference: torch.Tensor, sample: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Distance counts across block ``b`` of the reference and block ``b`` of the sample, for
    every ``b``.

    Returns a ``(B, dim + 1)`` table whose row ``b`` counts all ``r^2`` pairs of a row of one
    block with a row of the other.
    """
    dim = reference.shape[1]
    pairs = zip(reference.split(block_size), sample.split(block_size), strict=True)
    return torch.stack([_pair_counts(left, right, dim) for left, right in pairs])


def _standard_error(per_block: torch.Tensor) -> torch.Tensor:
    """The standard error of the mean over the last axis, the blocks: their sample standard
    deviation (denominator ``B - 1``) over ``sqrt(B)``. One block has no spread, so its
    standard error is NaN."""
    num_blocks = per_block.shape[-1]
    if num_blocks < 2:
        return torch.full_like(per_block[..., 0], math.nan)
    return per_block.std(dim=-1) / math.sqrt(num_blocks)


# --------------------------------------------------------------------------------------
# Blocked paired scores
# --------------------------------------------------------------------------------------


class Uniform:
    """Marker for the analytic uniform distribution on ``{-1, +1}^dim``; see :data:`UNIFORM`.

    Pass :data:`UNIFORM` where a sample is expected (``{"uniform": UNIFORM}``) to score the
    uniform distribution without sampling it: the kernel's mean against any point is the
    closed-form :func:`~dwave.plugins.torch.kernels.uniform_kernel_mean` of the profile, so the
    per-block score is the mean kernel value within the reference block minus that constant,
    with no term across two samples and none of its noise. At the order-``k`` row this is the
    Fourier weight of the reference at order ``k``, what a sample without structure at that
    order scores there.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNIFORM"


#: The analytic uniform distribution in the place of a sample (:class:`Uniform`'s one instance).
UNIFORM = Uniform()


@dataclass(frozen=True)
class Scores:
    """Unbiased score estimates of ``M`` samples under ``K`` kernels, on ``B`` shared blocks.

    The one result of the evaluation: :func:`blocked_scores` and the three scoring methods of
    :class:`~dwave.plugins.torch.evaluation.Evaluator` return it. Every tensor is in the dtype
    of the reference on its device and carries no gradient. The sample axis is always there:
    a single sample is the case ``M = 1``, read as ``result.scores[0]``. The record is not a
    tuple and does not unpack like one. :func:`captured_share` reads it on the scale of the
    data's own score.

    The three duplicate rates are fractions of pairs of rows that are at Hamming distance 0:
    two equal rows. For independent samples of one distribution the three agree up to sampling
    noise. A rate of the sample far above the reference's own points to rows that repeat, as
    in a Markov chain that was not thinned. A rate across the two far above it points to rows
    that were copied from the reference. Both break the conditions under which a score is
    unbiased. A sample of another distribution has a rate of its own, higher when it spreads
    over fewer configurations, with no fault in its rows. Between independent samples, the
    rate across the two still stays within the larger of the two rates within, up to sampling
    noise. Rows in a structured order raise a rate only where equal rows are common: once they
    are rare, sorted rows read rates of zero, like a sound sample, and nothing in the record
    shows them (``docs/evaluation.md``, Limitations).

    Attributes:
        names (tuple[str, ...]): The names of the ``M`` samples: the keys of the mapping that
            was scored, in its order; ``("sample",)`` from ``Evaluator.score`` and
            ``("uniform",)`` from ``Evaluator.uniform_score``.
        kernel_names (tuple[str, ...]): The names of the ``K`` kernels: ``"kernel j"`` for row
            ``j`` of a profile table handed to :func:`blocked_scores`; from an evaluator,
            ``"gaussian"`` or ``"alpha"`` for the headline and ``"order k"`` for
            ``k = 1..dim``.
        scores (torch.Tensor): ``(M, K)``: the estimates of the squared MMD between each sample
            and the reference, the means of ``blocks`` over the blocks. Smaller is better, and
            an estimate may be negative.
        standard_errors (torch.Tensor): ``(M, K)``: the standard errors of ``scores``, the
            sample standard deviation of ``blocks`` over the blocks divided by ``sqrt(B)``; NaN
            when there is one block.
        blocks (torch.Tensor): ``(M, K, B)``: entry ``[i, j, b]`` is the estimate for sample
            ``names[i]`` against block ``b`` of the reference under kernel ``kernel_names[j]``.
        uniform_blocks (torch.Tensor): ``(K, B)``: the reference's own score against the
            uniform distribution on the same blocks, what a sample without any structure would
            score. It is the row of ``blocks`` of a sample given as :data:`UNIFORM`.
        num_blocks (int): ``B``, the number of blocks.
        block_size (int): ``r``, the rows per block.
        reference_duplicates (float): The fraction of the ordered pairs of distinct rows within
            a block of the reference that are two equal rows.
        sample_duplicates (torch.Tensor): ``(M,)``: the same fraction within the blocks of each
            sample; NaN for :data:`UNIFORM`, which has no rows.
        cross_duplicates (torch.Tensor): ``(M,)``: the fraction of the pairs of a row of a
            reference block with a row of the sample's block of the same index that are two
            equal rows; NaN for :data:`UNIFORM`.
    """

    names: tuple[str, ...]
    kernel_names: tuple[str, ...]
    scores: torch.Tensor
    standard_errors: torch.Tensor
    blocks: torch.Tensor
    uniform_blocks: torch.Tensor
    num_blocks: int
    block_size: int
    reference_duplicates: float
    sample_duplicates: torch.Tensor
    cross_duplicates: torch.Tensor


def distance_counts(reference: torch.Tensor, num_blocks: int) -> torch.Tensor:
    """Count, within every block of the reference, the pairs of rows at each Hamming distance.

    These counts are the part of a score that depends on the reference alone. Pass them to
    :func:`blocked_scores` as ``counts=`` to score against one reference many times and count
    its pairs once, as an :class:`~dwave.plugins.torch.evaluation.Evaluator` does. Row ``b`` of
    the result divided by ``r (r - 1)`` is the distribution of the Hamming distance between two
    rows of block ``b``, and its entry 0 counts the pairs of equal rows.

    Args:
        reference (torch.Tensor): A ``(rows, dim)`` matrix of spins in float32 or float64.
        num_blocks (int): ``B``, an integer that divides ``rows`` and leaves at least two rows
            per block.

    Raises:
        TypeError: If ``reference`` is not a tensor.
        ValueError: If ``reference`` is not a non-empty 2-D matrix of entries ``-1`` and ``+1``
            in float32 or float64, ``num_blocks`` is not an integer of at least 1, does not
            divide the rows, or leaves fewer than two rows per block, or the dtype cannot count
            ``dim`` or ``block_size^2`` exactly.

    Returns:
        torch.Tensor: A ``(B, dim + 1)`` tensor in the dtype of ``reference`` on its device:
        entry ``[b, d]`` is the number of ordered pairs of distinct rows of block ``b`` at
        Hamming distance ``d``. Every row sums to ``r (r - 1)``, with ``r = rows / B``.
    """
    _validate_spin_matrix(reference, "reference")
    num_blocks = _validate_count(num_blocks, "num_blocks")
    return _within_counts(reference, _block_size(reference, num_blocks))


def _check_counts(
    counts: torch.Tensor, reference: torch.Tensor, num_blocks: int, block_size: int
) -> None:
    """Raise unless ``counts`` can be the :func:`distance_counts` of ``reference`` in
    ``num_blocks`` blocks: its type, shape, dtype, device and row sums are checked, not its
    entries."""
    if not isinstance(counts, torch.Tensor):
        raise TypeError(f"counts must be a torch.Tensor, got {type(counts).__name__}.")
    expected = (num_blocks, reference.shape[1] + 1)
    if tuple(counts.shape) != expected:
        raise ValueError(
            f"counts must be distance_counts(reference, num_blocks), of shape {expected}, got "
            f"shape {tuple(counts.shape)}."
        )
    _check_matches(counts, "counts", reference)
    pairs = block_size * (block_size - 1)
    if not bool((counts.sum(dim=1) == pairs).all()):
        raise ValueError(
            "counts must be distance_counts(reference, num_blocks): every row then sums to the "
            f"{pairs} ordered pairs of distinct rows of a block of {block_size} rows."
        )


def blocked_scores(
    reference: torch.Tensor,
    samples: Mapping[str, torch.Tensor | Uniform],
    num_blocks: int,
    profiles: torch.Tensor,
    *,
    counts: torch.Tensor | None = None,
) -> Scores:
    """Score every sample against the same ``num_blocks`` blocks of the reference.

    Rows are consumed in storage order: block ``b`` holds rows ``[b r, (b + 1) r)`` of the
    reference and of every sample. Rows whose storage order is structured (sorted by label,
    grouped by writer, the reads of one hardware submission) must be permuted once by the
    caller, and that order kept: consumed as stored, their blocks follow different
    distributions and every score inflates. Unbiasedness and valid standard errors need IID
    rows within the reference and within each sample, and samples that are independent of the
    reference (see the module docstring). Nothing is cast or moved: every sample and
    ``profiles`` must have the dtype and the device of ``reference``.

    Each block estimate is :func:`~dwave.plugins.torch.kernels.unbiased_mmd` of three mean
    kernel values, each the dot product of a profile row with distance counts. For
    :data:`UNIFORM` the two means that involve the sample are the closed-form
    :func:`~dwave.plugins.torch.kernels.uniform_kernel_mean`. The function checks its
    arguments and then calls :func:`unchecked_blocked_scores`, which does the arithmetic.

    Args:
        reference (torch.Tensor): The fixed side of every comparison, typically held-out data:
            a ``(rows, dim)`` matrix of spins in float32 or float64.
        samples (Mapping[str, torch.Tensor | Uniform]): The samples to score, by name: a matrix
            of spins of exactly the shape, the dtype and the device of ``reference``, or
            :data:`UNIFORM` for the analytic uniform distribution.
        num_blocks (int): ``B``, an integer that divides ``rows`` and leaves at least two rows
            per block.
        profiles (torch.Tensor): A ``(K, dim + 1)`` table in the dtype of ``reference`` on its
            device, one kernel profile per row:
            :func:`~dwave.plugins.torch.kernels.kernel_profiles` of ``dim`` or any custom stack.
        counts (torch.Tensor, optional): ``distance_counts(reference, num_blocks)`` from an
            earlier call, so that the pairs of the reference are not counted again. Defaults to
            ``None``: they are counted here.

    Raises:
        TypeError: If ``reference``, a sample, ``profiles`` or ``counts`` is not a tensor, or
            ``samples`` is not a mapping.
        ValueError: If ``reference`` or a sample is not a non-empty 2-D matrix of entries
            ``-1`` and ``+1`` in float32 or float64, a sample differs from ``reference`` in
            shape, dtype or device, ``samples`` is empty, ``profiles`` is not a non-empty
            ``(K, dim + 1)`` table in the dtype of ``reference`` on its device, ``num_blocks``
            is not an integer of at least 1, does not divide the rows, or leaves fewer than two
            rows per block, the dtype cannot count ``dim`` or ``block_size^2`` exactly
            (``block_size^2`` above ``2^24`` or ``dim + 1`` above ``2^22`` in float32), or
            ``counts`` has another shape, dtype, device or row sum than
            ``distance_counts(reference, num_blocks)``.

    Returns:
        Scores: The record of the estimates. Its samples are in the insertion order of
        ``samples`` and its kernels in the row order of ``profiles``, named ``"kernel 0"``,
        ``"kernel 1"`` and so on.
    """
    _validate_spin_matrix(reference, "reference")
    dim = reference.shape[1]
    if not isinstance(profiles, torch.Tensor):
        raise TypeError(f"profiles must be a torch.Tensor, got {type(profiles).__name__}.")
    if profiles.ndim != 2 or profiles.shape[0] == 0 or profiles.shape[1] != dim + 1:
        raise ValueError(
            f"profiles must be a (K >= 1, dim + 1 = {dim + 1}) table, one kernel per row, got "
            f"shape {tuple(profiles.shape)}"
        )
    _check_matches(profiles, "profiles", reference)
    _validate_samples(samples, reference)
    num_blocks = _validate_count(num_blocks, "num_blocks")
    block_size = _block_size(reference, num_blocks)
    if counts is not None:
        _check_counts(counts, reference, num_blocks, block_size)
    return unchecked_blocked_scores(reference, samples, num_blocks, profiles, counts=counts)


def unchecked_blocked_scores(
    reference: torch.Tensor,
    samples: Mapping[str, torch.Tensor | Uniform],
    num_blocks: int,
    profiles: torch.Tensor,
    *,
    counts: torch.Tensor | None = None,
) -> Scores:
    """:func:`blocked_scores` without its checks: the same arithmetic, for arguments that the
    caller has checked.

    The arguments and the result are those of :func:`blocked_scores`, and for arguments that
    pass its checks the two results are equal bit for bit. This function reads no entry of a
    tensor to check it, so it saves one pass over the reference and one over every sample at
    each call. Use it where spins were checked once already: an
    :class:`~dwave.plugins.torch.evaluation.Evaluator` checks its reference at construction
    and each sample when it casts it, then calls this function. For any other argument the
    result is meaningless and no error says so: entries that are not spins, another dtype or
    device, a block size above the limit of exact counting, a number of blocks that does not
    divide the rows, or ``counts`` of another reference.

    Args:
        reference (torch.Tensor): As for :func:`blocked_scores`, already checked.
        samples (Mapping[str, torch.Tensor | Uniform]): As for :func:`blocked_scores`, already
            checked and in the shape, the dtype and the device of ``reference``.
        num_blocks (int): ``B``, an ``int`` that divides the rows.
        profiles (torch.Tensor): As for :func:`blocked_scores`.
        counts (torch.Tensor, optional): ``distance_counts(reference, num_blocks)``. Defaults
            to ``None``: the pairs of the reference are counted here.

    Returns:
        Scores: The record that :func:`blocked_scores` returns for the same arguments.
    """
    block_size = reference.shape[0] // num_blocks
    if counts is None:
        counts = _within_counts(reference, block_size)

    # Mean kernel values: a profile row times the counts, over the number of pairs counted
    num_within = float(block_size * (block_size - 1))
    num_cross = float(block_size * block_size)
    within_reference = profiles @ counts.T / num_within  # (K, B)
    # Both means that involve the uniform distribution are its closed-form kernel mean, (K, 1)
    uniform_mean = uniform_kernel_mean(profiles)[:, None]
    uniform_blocks = unbiased_mmd(within_reference, uniform_mean, uniform_mean)
    missing = reference.new_tensor(math.nan)  # the uniform distribution has no rows to pair
    blocks, sample_duplicates, cross_duplicates = [], [], []
    for sample in samples.values():
        if isinstance(sample, Uniform):  # the analytic uniform distribution
            blocks.append(uniform_blocks)
            sample_duplicates.append(missing)
            cross_duplicates.append(missing)
            continue
        within = _within_counts(sample, block_size)
        cross = _cross_counts(reference, sample, block_size)
        within_sample = profiles @ within.T / num_within
        across = profiles @ cross.T / num_cross
        blocks.append(unbiased_mmd(within_reference, within_sample, across))
        sample_duplicates.append(within[:, 0].sum() / (num_blocks * num_within))
        cross_duplicates.append(cross[:, 0].sum() / (num_blocks * num_cross))
    per_block = torch.stack(blocks)  # (M, K, B)
    return Scores(
        names=tuple(samples),
        kernel_names=tuple(f"kernel {j}" for j in range(profiles.shape[0])),
        scores=per_block.mean(dim=-1),
        standard_errors=_standard_error(per_block),
        blocks=per_block,
        uniform_blocks=uniform_blocks,
        num_blocks=num_blocks,
        block_size=block_size,
        reference_duplicates=float(counts[:, 0].sum() / (num_blocks * num_within)),
        sample_duplicates=torch.stack(sample_duplicates),
        cross_duplicates=torch.stack(cross_duplicates),
    )


def captured_share(result: Scores) -> tuple[torch.Tensor, torch.Tensor]:
    """The share of the data's own score that each sample captures, with its standard error.

    The data's own score is the reference's score against the uniform distribution,
    ``result.uniform_blocks``: what a sample without any structure would score. With ``s`` a
    sample's score and ``d`` that score of the data, both means over the same blocks, the share
    is ``1 - s / d``: 1 for a sample that matches the data and 0 for one as far from them as
    the uniform distribution. It is negative for a sample that is farther still.

    The standard error of the share is the standard error over blocks of
    ``(s_b - (s / d) * d_b) / d``, where ``s_b`` and ``d_b`` are the two scores on block ``b``.
    This is the usual first-order standard error of a ratio of two means. It is computed block
    by block: both scores are measured on the same blocks of the reference, so the noise that
    they have in common cancels. The standard error of the score alone on that scale,
    ``result.standard_errors / d``, leaves the noise of ``d`` out: it is too large for a sample
    without structure and too small for one with a structure of its own. In the checks of
    ``docs/evaluation.md`` (M5), the spread of the share over repeated draws was 0.31 to 2.9
    times that number. Read a share only where ``d`` stands many standard errors above zero:
    elsewhere it is a ratio of two noises and its standard error means little.

    Args:
        result (Scores): A result of :func:`blocked_scores` or of an
            :class:`~dwave.plugins.torch.evaluation.Evaluator`.

    Raises:
        TypeError: If ``result`` is not a :class:`Scores` record.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(share, standard_error)``, two ``(M, K)`` tensors,
        one row per sample of ``result.names`` and one column per kernel of
        ``result.kernel_names``. The standard errors are NaN when the result holds one block.
    """
    if not isinstance(result, Scores):
        raise TypeError(
            f"result must be a Scores record, got {type(result).__name__}: pass what "
            "blocked_scores or a scoring method of an Evaluator returned."
        )
    data = result.uniform_blocks.mean(dim=-1)  # (K,): d, the data's own score
    ratio = result.scores / data  # (M, K): s / d
    residual = (result.blocks - ratio[..., None] * result.uniform_blocks) / data[:, None]
    return 1 - ratio, _standard_error(residual)
