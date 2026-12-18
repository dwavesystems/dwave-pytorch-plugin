# Copyright 2025 D-Wave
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
"""Functional interface."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from dwave.plugins.torch.kernels import squared_mmd, validate_alpha
from dwave.plugins.torch.spins import validate_soft_spins, validate_spins

if TYPE_CHECKING:
    from dwave.plugins.torch.graph import GraphIndex
    from dwave.plugins.torch.models.boltzmann_machine import GraphRestrictedBoltzmannMachine

__all__ = [
    "expectation",
    "gumbel_spins",
    "leave_one_out",
    "maximum_mean_discrepancy_loss",
    "pseudo_kl_divergence_loss",
    "straight_through_spins",
]

# The blocked loss scores its blocks in batches (see `_batch_sizes`). A batch holds at most this
# many pair distances for each thread, up to four threads, so no tensor of a kernel sweep
# exceeds 1 MB in float32. On four threads, blocks of up to 256 rows are batched and larger
# blocks are scored one at a time, in the time and the memory of a loop over the blocks. With
# twice this budget, batches of blocks of 362 rows took up to twice as long as the loop
_PAIRS_PER_THREAD = 1 << 16
# PyTorch computes an operation on fewer elements than this in one thread (ATen's grain size)
_SERIAL_ELEMENTS = 1 << 15


def _batch_sizes(num_blocks: int, block_size: int, threads: int) -> list[int]:
    """How many blocks the blocked loss scores together, batch by batch.

    The blocks of a batch share every tensor operation, which saves the overhead of one call
    per block: the gain is large for small blocks. Two things bound a batch. Its pair distances
    stay within ``_PAIRS_PER_THREAD`` for each of up to four threads. And on several threads
    PyTorch splits an elementwise operation among the threads by elements, but a sum over the
    last axis by rows, so a thread sums the rows that it has written only in a batch with a
    whole number of blocks per thread that is large enough to occupy every thread. In any
    other batch every sum reads what another core wrote, and a kernel sweep was measured to
    take 2 to 3 times as long. Such batches are never formed: blocks that fill no aligned
    batch are scored in batches small enough for one thread, down to one block at a time,
    which is the loop over the blocks.

    Args:
        num_blocks (int): The number of blocks.
        block_size (int): Rows per block, at least 2.
        threads (int): The number of threads that PyTorch computes with; 1 where the split
            among threads does not matter, as on a GPU.

    Returns:
        list[int]: The number of blocks of every batch, in order; their sum is ``num_blocks``.
    """
    pairs = block_size * block_size  # pair distances of a block across the two arguments
    fit = min(threads, 4) * _PAIRS_PER_THREAD // pairs
    aligned = fit - fit % threads  # the largest batch with a whole number of blocks per thread
    # The least batch that occupies every thread: more than `threads - 1` grains of the
    # distances within an argument, rounded up to a whole number of blocks per thread
    least = (threads - 1) * _SERIAL_ELEMENTS // (pairs - block_size) + 1
    least += -least % threads
    serial = max(1, (_SERIAL_ELEMENTS - 1) // pairs)
    sizes, rest = [], num_blocks
    while aligned >= least and rest >= least:
        sizes.append(min(aligned, rest - rest % threads))
        rest -= sizes[-1]
    while rest:
        sizes.append(min(serial, rest))
        rest -= sizes[-1]
    return sizes


def maximum_mean_discrepancy_loss(
    spins: torch.Tensor,
    reference: torch.Tensor,
    *,
    alpha: torch.Tensor | None = None,
    block_size: int | None = None,
) -> torch.Tensor:
    r"""Unbiased estimates of the squared maximum mean discrepancy (MMD) between spins and a
    reference under every kernel of the battery, differentiable in both.

    The `squared MMD <https://jmlr.org/papers/v13/gretton12a.html>`_ between the distribution
    :math:`p` of the spins and the distribution :math:`q` of the reference under a kernel
    :math:`k` is

    .. math::
        \mathrm{MMD}^2(p, q) = \mathbb E_{s, s' \sim p}[k(s, s')]
            + \mathbb E_{z, z' \sim q}[k(z, z')] - 2\,\mathbb E_{s \sim p, z \sim q}[k(s, z)],

    which is zero if :math:`p = q` and positive otherwise for a characteristic kernel. Its
    unbiased estimate from the :math:`M` rows :math:`s_m` of ``spins`` and the :math:`R` rows
    :math:`z_r` of ``reference`` is the U-statistic

    .. math::
        \frac{1}{M (M - 1)} \sum_{m \ne m'} k(s_m, s_{m'})
        + \frac{1}{R (R - 1)} \sum_{r \ne r'} k(z_r, z_{r'})
        - \frac{2}{M R} \sum_{m, r} k(s_m, z_r).

    The estimate is the same with the two arguments exchanged. By convention ``spins`` are the
    rows under study, such as samples of a model or the output of an encoder, and ``reference``
    the rows they are compared with, such as data.

    The kernels are the Hamming-isotropic battery of :mod:`dwave.plugins.torch.kernels`, and
    the result holds one estimate per profile: entry 0 the headline kernel, the Gaussian kernel
    :math:`e^{-d_H / \sqrt{dim}}` or, when kernel weights ``alpha`` are given, the alpha row
    :math:`\sum_k \alpha_k K_k / \binom{dim}{k}`, and entry :math:`k = 1..dim` the order-:math:`k`
    kernel, whose estimate is the mean squared error per order-:math:`k` parity coefficient (the
    order-:math:`k` Fourier weight of the mismatch). The kernels are evaluated at the real
    distance :math:`d = (dim - \langle s, z \rangle) / 2`: on spins this is the Hamming distance
    and every entry is exact, and on soft spins in ``[-1, 1]`` (a ``tanh`` output) the loss is a
    smooth extension that agrees with the estimate for spins at the corners of the cube.
    Between the corners the headline's Gaussian surrogate
    :math:`e^{-(dim - \langle s, z \rangle) / (2 \sqrt{dim})}` is still a positive-definite
    kernel, and so are the order-1 kernel and, up to a constant that cancels in the estimate,
    the order-2 kernel (for ``dim >= 4``), so these entries are squared MMDs of soft points too.
    From order 3 on the extensions are not positive definite off the corners, so those entries,
    and an alpha row that weighs them, are smooth extensions of the estimates for spins that
    can be negative in the population: round soft spins with :func:`straight_through_spins`
    to train on them. Both arguments receive their gradient through the inner products; the
    order kernels are summed by :class:`~dwave.plugins.torch.kernels.KravchukSums` in memory
    that does not grow with ``dim``.

    With ``block_size`` given, both arguments must hold the same number of rows ``m`` and are
    cut into ``m / block_size`` blocks scored block against block and averaged, the paired
    construction of :meth:`~dwave.plugins.torch.evaluation.Evaluator.score`, with Gram work
    falling from ``O(m^2)`` to ``O(m block_size)``. The blocks are scored a few at a time, so
    the memory of the forward pass does not grow with ``m``.

    The estimate is computed by :func:`~dwave.plugins.torch.kernels.squared_mmd`, which this
    function calls once it has checked its arguments. The loss is the mean over the blocks and
    carries no standard error. For one, score the blocks one by one with this function, so
    that every block is checked::

        per_block = torch.stack([
            maximum_mean_discrepancy_loss(s, r, alpha=alpha)
            for s, r in zip(spins.split(block_size), reference.split(block_size))
        ])

    The mean of ``per_block`` over the blocks is the loss, to rounding. Its standard deviation
    over the blocks, divided by the square root of the number of blocks, is the standard error
    of the loss. ``squared_mmd`` itself returns the same estimates for blocks given as a
    leading dimension, but it checks nothing: bits, for one, pass it unnoticed.

    The computation runs in the wider of the two dtypes, so the ``torch.float32`` samples of a
    sampler meet data in ``torch.float64`` as they are, and the kernel weights are cast to that
    dtype and moved to the device of the spins, so calibrated weights serve any call. The two
    arguments must be on one device.

    Both arguments are checked by :func:`~dwave.plugins.torch.spins.validate_soft_spins`. Bits
    lie in ``[-1, 1]`` like soft spins, so a tensor that holds only 0s and 1s is refused:
    map bits to spins with ``2 * bits - 1`` first.

    Args:
        spins (torch.Tensor): A ``(M, dim)`` tensor of rows from the distribution ``p``: spins,
            or soft spins in ``[-1, 1]``, of a floating dtype, ``M >= 2``.
        reference (torch.Tensor): A ``(R, dim)`` tensor of rows from the distribution ``q``,
            likewise, ``R >= 2``.
        alpha (torch.Tensor, optional): Kernel weights over orders ``1..dim``, a 1-D tensor of
            ``dim`` finite nonnegative entries with at least one positive, for example the
            weights that :func:`~dwave.plugins.torch.evaluation.calibrate` returns. Defaults
            to ``None``, the Gaussian headline.
        block_size (int, optional): Rows per block, ``>= 2`` and a divisor of the common row
            count. Defaults to ``None``, one block of all rows.

    Raises:
        TypeError: If ``spins`` or ``reference`` is not a tensor.
        ValueError: If ``spins`` or ``reference`` is not a 2-D floating tensor of finite values
            in ``[-1, 1]`` with at least two rows, or holds only 0s and 1s (bits); their
            numbers of columns differ; ``alpha`` is invalid; or ``block_size`` is given and is
            below 2, does not divide the rows, or the row counts differ.

    Returns:
        torch.Tensor: A ``(dim + 1,)`` tensor in the wider of the two dtypes: per profile, the
        unbiased estimate of the squared MMD, differentiable in ``spins`` and ``reference``.
    """
    validate_soft_spins(spins, "spins", ndim=2)
    validate_soft_spins(reference, "reference", dim=spins.shape[1], ndim=2)
    if spins.shape[0] < 2 or reference.shape[0] < 2:
        raise ValueError(
            "spins and reference must each hold at least two rows, got shapes "
            f"{tuple(spins.shape)} and {tuple(reference.shape)}."
        )
    if alpha is not None:
        validate_alpha(alpha, spins.shape[1])
    if block_size is None:
        return squared_mmd(spins, reference, alpha)
    if spins.shape[0] != reference.shape[0]:
        raise ValueError(
            "spins and reference must hold the same number of rows to be scored block against "
            f"block, got {spins.shape[0]} and {reference.shape[0]}."
        )
    if block_size < 2 or spins.shape[0] % block_size:
        raise ValueError(
            f"block_size must be >= 2 and divide the {spins.shape[0]} rows, got {block_size!r}."
        )
    # One estimate per block, averaged over the blocks. A block is a batch element of
    # `squared_mmd`, and `_batch_sizes` decides how many blocks go into one call
    blocks = (-1, int(block_size))
    spins, reference = spins.unflatten(0, blocks), reference.unflatten(0, blocks)
    threads = torch.get_num_threads() if spins.device.type == "cpu" else 1
    sizes = _batch_sizes(spins.shape[0], int(block_size), threads)
    estimates = [
        squared_mmd(s, r, alpha) for s, r in zip(spins.split(sizes), reference.split(sizes))
    ]
    return torch.cat(estimates).mean(0)


def _check_logits(logits: torch.Tensor, matrix: bool = False) -> None:
    """Raise unless ``logits`` is a floating tensor of finite values with a batch dimension.

    Args:
        logits (torch.Tensor): The tensor to check, of shape ``(batch_size, ...)``.
        matrix (bool): Whether the shape must be ``(batch_size, n_spins)``. Defaults to
            ``False``, any number of dimensions of at least 1.

    Raises:
        TypeError: If ``logits`` is not a tensor.
        ValueError: If ``logits`` has an integer or boolean dtype or another number of
            dimensions, or holds an entry that is not finite.
    """
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}.")
    shape = "(batch_size, n_spins)" if matrix else "(batch_size, ...)"
    if not logits.is_floating_point() or (logits.ndim != 2 if matrix else logits.ndim < 1):
        raise ValueError(
            f"logits must be a floating tensor of shape {shape}, got dtype {logits.dtype} and "
            f"shape {tuple(logits.shape)}."
        )
    finite = logits.detach().isfinite()
    if not bool(finite.all()):
        raise ValueError(
            f"logits must be finite; {int((~finite).sum())} of {logits.numel()} entries are NaN "
            f"or infinite."
        )


def pseudo_kl_divergence_loss(
    model: GraphRestrictedBoltzmannMachine,
    *,
    spins: torch.Tensor,
    logits: torch.Tensor,
    samples: torch.Tensor,
) -> torch.Tensor:
    """A pseudo Kullback-Leibler divergence loss function for a discrete autoencoder with a
    Boltzmann machine prior.

    This is not the true KL divergence, but the gradient of this function estimates the
    gradient of the KL divergence. See https://arxiv.org/abs/1609.02200 for more details.

    The loss is the average, over the batch, of the energy of the encoder's spins under the
    model (up to a constant that does not depend on the encoder) minus the entropy of the
    encoder's factorized distribution over the spins of each data point.

    The value is therefore no measure of the divergence. In place of the logarithm of the
    partition function of the model it holds minus the average energy of ``samples``, so it
    differs from the KL divergence by a term that does not depend on the encoder: with ``spins``
    drawn from the encoder's distribution and ``samples`` drawn from the model, its expectation
    is the KL divergence, averaged over the batch, minus the entropy of the model. The value is
    negative, on average, whenever the divergence is the smaller of the two. The gradient is an
    estimate of the gradient of the KL divergence. With respect to the parameters of the model
    it is a Monte Carlo estimate from ``spins`` and ``samples``, which is unbiased when
    ``samples`` follow the model. With respect to the encoder it is the exact gradient of the
    entropy term plus the gradient of the energy term through ``spins``, which for
    :func:`gumbel_spins` is the gradient of the relaxation and not of the discrete draw.

    The three tensors are keyword arguments, so that the encoder's spins and the model's
    samples cannot change places unnoticed: exchanged, they would turn the gradient of the
    model around. They are checked against each other before anything is computed, because a
    mismatch would otherwise broadcast or average into a number without meaning. ``spins`` may
    be soft; ``samples`` must be ``-1`` or ``+1``.

    Args:
        model (GraphRestrictedBoltzmannMachine): The prior, a Boltzmann machine. Any object
            with a ``quasi_objective(*, data, samples)`` method is accepted.
        spins (torch.Tensor): The encoder's spins, of shape (batch_size, n_spins) or
            (batch_size, num_samples, n_spins), obtained from a stochastic function that
            maps the output of the encoder (logit representation) to a spin
            representation, e.g. :func:`gumbel_spins`. Soft spins in ``[-1, 1]`` of a floating
            dtype are accepted, for example the expected spins ``tanh(logits / 2)``.
        logits (torch.Tensor): A tensor of finite logits of shape (batch_size, n_spins) and of
            a floating dtype. These logits are the raw output of the encoder.
        samples (torch.Tensor): Samples drawn from the model, of shape (m, n_spins) for any
            number m >= 1 of samples: spins ``-1`` and ``+1`` of a floating dtype. A model with
            hidden units also takes samples with one column per node, or per visible node, when
            ``spins`` hold the other of the two.

    Raises:
        TypeError: If ``model`` has no ``quasi_objective`` method, the three tensors are not
            given by keyword, or ``spins``, ``logits`` or ``samples`` is not a tensor.
        ValueError: If ``logits`` is not a floating tensor of finite values of shape
            (batch_size, n_spins) with at least one row, or has another number of columns than
            the model has nodes or visible nodes; ``spins`` do not have one configuration, or
            one set of configurations, per row of ``logits`` with one column per logit, hold a
            value outside ``[-1, 1]``, or hold only 0s and 1s (bits); or ``samples`` is not a
            matrix of at least one row with the columns of ``spins``, or holds a value other
            than ``-1`` and ``+1``.

    Returns:
        torch.Tensor: The computed pseudo KL divergence loss.
    """
    if not callable(getattr(model, "quasi_objective", None)):
        raise TypeError(
            "model must be the prior, an object with a `quasi_objective(*, data, samples)` "
            f"method such as a GraphRestrictedBoltzmannMachine, got a {type(model).__name__}."
        )
    _check_logits(logits, matrix=True)
    if logits.numel() == 0:
        raise ValueError(
            "logits must hold at least one row and one column, got shape "
            f"{tuple(logits.shape)}."
        )
    batch_size, n_spins = logits.shape
    # The numbers of columns that the model takes: one per node, or one per visible node of a
    # model with hidden units, for the encoder's spins and for its own samples alike (see its
    # `quasi_objective`). A model that states neither takes samples with the columns of `spins`
    widths = {
        getattr(model, name) for name in ("n_nodes", "n_visible") if hasattr(model, name)
    } or {n_spins}
    expected = " or ".join(str(width) for width in sorted(widths))
    if n_spins not in widths:
        raise ValueError(
            f"logits must have {expected} columns, one per node of the model or per visible "
            f"node of a model with hidden units, got shape {tuple(logits.shape)}."
        )
    validate_soft_spins(spins, "spins", dim=n_spins, min_ndim=2)
    if spins.ndim > 3 or spins.shape[0] != batch_size or spins.numel() == 0:
        raise ValueError(
            f"spins must have shape ({batch_size}, {n_spins}) or ({batch_size}, num_samples, "
            f"{n_spins}), one configuration or one set of them per row of logits, got "
            f"{tuple(spins.shape)}."
        )
    validate_spins(samples, "samples", ndim=2)
    if samples.shape[0] == 0:
        raise ValueError(
            "samples must hold at least one configuration drawn from the model, got shape "
            f"{tuple(samples.shape)}."
        )
    if samples.shape[1] not in widths:
        raise ValueError(
            f"samples must have {expected} columns, like spins or with one column per node of "
            f"a model with hidden units, got shape {tuple(samples.shape)}."
        )
    probabilities = torch.sigmoid(logits)
    # Entropy of the factorized encoder distribution of each data point is the *sum* of the
    # per-spin binary entropies; like the energy term below it is then averaged over the batch.
    entropy = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, probabilities, reduction="none"
    ).flatten(1).sum(-1).mean()
    cross_entropy = model.quasi_objective(data=spins, samples=samples)
    return cross_entropy - entropy


def gumbel_spins(logits: torch.Tensor, num_samples: int = 1, tau: float = 1 / 7) -> torch.Tensor:
    r"""Samples spins from the factorized distribution of encoder logits with the straight-through
    Gumbel-softmax estimator.

    Every logit :math:`\ell` defines a spin with :math:`P(s = +1) = \sigma(\ell)`. Spins are drawn
    with a hard two-class Gumbel-softmax over :math:`(\ell, 0)` at temperature ``tau`` (see
    :func:`torch.nn.functional.gumbel_softmax`): the forward pass yields exact spins and the
    backward pass uses the gradient of the softmax relaxation. That function draws its noise
    from PyTorch's global generator, which :func:`torch.manual_seed` seeds, so this one takes
    no generator of its own. This is the discretisation step
    of a discrete variational autoencoder with a Boltzmann machine prior (see
    ``examples/discrete_variational_autoencoder.py``); the default temperature
    is the one used in https://iopscience.iop.org/article/10.1088/2632-2153/aba220.

    Args:
        logits (torch.Tensor): Finite logits of shape (batch_size, l1, l2, ...), of a floating
            dtype.
        num_samples (int): Number of spin configurations drawn per row of logits, at least 1.
            Defaults to 1.
        tau (float): Temperature of the Gumbel-softmax relaxation, finite and positive. A
            negative temperature would draw every spin with the opposite probability.
            Defaults to ``1/7``.

    Raises:
        TypeError: If ``logits`` is not a tensor.
        ValueError: If ``logits`` does not have a floating dtype and at least one dimension or
            holds a value that is not finite, ``num_samples`` is below 1, or ``tau`` is not
            finite and positive.

    Returns:
        torch.Tensor: Spins in ``{-1, +1}`` of shape (batch_size, num_samples, l1, l2, ...),
        differentiable with respect to ``logits``.
    """
    _check_logits(logits)
    if num_samples < 1:
        raise ValueError(f"num_samples must be at least 1, got {num_samples!r}.")
    if not 0 < tau < math.inf:
        raise ValueError(f"tau must be a finite positive temperature, got {tau!r}.")
    expanded = logits.unsqueeze(1).expand(-1, num_samples, *logits.shape[1:])
    two_class = torch.stack((expanded, torch.zeros_like(expanded)), dim=-1)
    one_hot = torch.nn.functional.gumbel_softmax(two_class, tau=tau, hard=True)
    # The first class indicates s = +1. Its indicator is exactly 0 or 1: with two classes the
    # straight-through value (1 - p) + p of the chosen class has a softmax value p >= 1/2, for
    # which 1 - p is exact, and that of the other class is (0 - p) + p
    return 2 * one_hot[..., 0] - 1


def straight_through_spins(spins: torch.Tensor) -> torch.Tensor:
    r"""Rounds soft spins to spins with the straight-through estimator.

    The forward pass yields exact spins, :math:`+1` where an entry is non-negative and
    :math:`-1` elsewhere, and the backward pass treats the rounding as the identity, so the
    gradient with respect to the soft spins is the gradient with respect to the rounded ones.
    This is the deterministic counterpart of :func:`gumbel_spins`: an encoder squashes its
    output into ``[-1, 1]``, for example with ``torch.tanh``, a clamp or
    ``torch.nn.functional.hardtanh``, and rounds it, ``straight_through_spins(torch.tanh(z))``;
    the squashing decides where the gradient vanishes.

    Args:
        spins (torch.Tensor): Soft spins in ``[-1, 1]`` of a floating dtype, of shape
            ``(..., n)``.

    Raises:
        TypeError: If ``spins`` is not a tensor.
        ValueError: If ``spins`` has an integer or boolean dtype or no dimension, holds a value
            that is not finite or lies outside ``[-1, 1]``, or holds only 0s and 1s (bits,
            which would all round to ``+1``).

    Returns:
        torch.Tensor: Spins in ``{-1, +1}`` of the shape and dtype of the argument,
        differentiable with respect to it.
    """
    validate_soft_spins(spins, "spins")
    rounded = torch.where(spins >= 0, 1.0, -1.0).to(spins.dtype)
    # spins - spins.detach() is exactly zero for finite values, so the forward value is exactly
    # the rounded spins
    return rounded + (spins - spins.detach())


def leave_one_out(
    statistic: Callable[..., torch.Tensor], spins: torch.Tensor, *inputs: torch.Tensor
) -> torch.Tensor:
    """The values of a statistic of a set of samples on every set of all samples but one.

    Args:
        statistic (Callable): A statistic of a set of samples, see :func:`expectation`.
        spins (torch.Tensor): Samples of shape ``(..., M, N)`` with ``M >= 2``: spins, or soft
            spins in ``[-1, 1]`` where the statistic takes them, of a floating dtype.
        *inputs (torch.Tensor): Further inputs of the statistic, passed on unchanged.

    Raises:
        TypeError: If ``spins`` is not a tensor.
        ValueError: If ``spins`` does not have a floating dtype and the shape ``(..., M, N)``
            with at least two samples, holds a value that is not finite or lies outside
            ``[-1, 1]``, or holds only 0s and 1s (bits).

    Returns:
        torch.Tensor: A tensor of shape ``(..., M, D)`` whose entry ``m`` is the statistic of all
        samples other than sample ``m``. If ``statistic`` has a ``leave_one_out`` method, its
        result is returned; otherwise ``statistic`` is evaluated once per sample.
    """
    validate_soft_spins(spins, min_ndim=2)
    if spins.shape[-2] < 2:
        raise ValueError(
            f"At least two samples are required to leave one out, got {spins.shape[-2]}."
        )
    return _leave_one_out(statistic, spins, *inputs)


def _leave_one_out(
    statistic: Callable[..., torch.Tensor], spins: torch.Tensor, *inputs: torch.Tensor
) -> torch.Tensor:
    """:func:`leave_one_out` for samples that the caller has checked already."""
    if hasattr(statistic, "leave_one_out"):
        return statistic.leave_one_out(spins, *inputs)
    n_samples = spins.shape[-2]
    keep = ~torch.eye(n_samples, dtype=torch.bool, device=spins.device)
    return torch.stack(
        [statistic(spins[..., keep[m], :], *inputs) for m in range(n_samples)], -2
    )


def expectation(
    graph: GraphIndex,
    spins: torch.Tensor,
    statistic: Callable[..., torch.Tensor],
    *inputs: torch.Tensor,
    linear: torch.Tensor | None = None,
    quadratic: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""A statistic of samples of Ising models, with an unbiased gradient of its expectation with
    respect to the biases.

    Let :math:`s_1, \dots, s_M` be independent samples of the Boltzmann distribution
    :math:`p_\theta(s) \propto \exp\{-E_\theta(s)\}` of an Ising model on ``graph`` with biases
    :math:`\theta = (h, J)`, and let :math:`F` be a statistic of the set of samples that is
    symmetric in them. The value returned is :math:`F(s_1, \dots, s_M)`. Its gradient with respect
    to :math:`\theta` is the score-function estimator with leave-one-out weights,

    .. math::

        -\sum_m \big(d_m - \bar d\big)\, T(s_m),
        \qquad d_m = F(s_1, \dots, s_M) - F(s_1, \dots, s_{m-1}, s_{m+1}, \dots, s_M),

    where :math:`T(s) = \nabla_\theta E_\theta(s)` are the sufficient statistics
    (:meth:`~dwave.plugins.torch.graph.GraphIndex.sufficient_statistics`) and :math:`\bar d` is
    the mean of the :math:`d_m`, so that the weights sum to zero and the intractable
    :math:`\nabla_\theta \log Z` cancels. The estimator is unbiased for
    :math:`\nabla_\theta\,\mathbb E[F(s_1, \dots, s_{M-1})]` for every symmetric :math:`F`; for a
    sample mean or a U-statistic of any degree, such as the squared maximum mean discrepancy, that
    equals :math:`\nabla_\theta\,\mathbb E[F(s_1, \dots, s_M)]`. Behind it is the identity
    :math:`\nabla_\theta\,\mathbb E[F] = -\sum_m \mathrm{Cov}\big(h_m(s_m), T(s_m)\big)` with
    :math:`h_m(s) = \mathbb E[F \mid s_m = s]`: only the first-order influence function of
    :math:`F` enters, whatever the interaction order of :math:`F`, and the leave-one-out
    differences estimate it with the right normalisation. For the mean of a per-sample transform
    :math:`g` the weights are :math:`(g(s_m) - \bar g) / (M - 1)` and the gradient is the unbiased
    sample covariance :math:`-\mathrm{Cov}(g, T)`.

    Two conditions bound this unbiasedness. First, the samples must be independent draws of
    :math:`p_\theta` for the biases given. Markov chains of a few sweeps, such as those of
    ``sample_biases`` with a small ``sweeps``, meet this only approximately, and so do
    persistent chains that are kept between calls while the biases change. Samples drawn at
    another inverse temperature :math:`\beta`, from :math:`\exp\{-\beta E_\theta\}`, give the
    gradient of the expectation under that distribution divided by :math:`\beta`; for a device
    with an inverse temperature of its own, set the ``prefactor`` of its
    :class:`~dwave.plugins.torch.samplers.DimodSampler` to :math:`1 / \beta` first. Second, the
    estimator is unbiased for the statistic and not for a nonlinear function of its value. A
    loss computed from the value, such as the squared error of a
    :class:`~dwave.plugins.torch.nn.Mean` output to a target, is evaluated at the statistic of
    :math:`M` samples and not at its expectation: its gradient aims at the loss of the
    expectation and carries a bias of order :math:`1 / M` (for a squared mean spin it is, on
    average, the gradient of the squared expectation times :math:`1 - 2 / M`). A loss passed as
    the statistic aims at another quantity, the expectation of the loss, and its gradient is
    unbiased in the sense above.

    The gradient with respect to everything else---the parameters of ``statistic`` and the further
    ``inputs``---is the ordinary gradient of the value, i.e. the sample mean of the pathwise
    derivative, which is the gradient of the expectation because the distribution of the samples
    does not depend on them. The samples themselves receive no gradient.

    The energies :math:`E_\theta(s_m)` are those of the graph module's own ``energy`` method.
    A module that overrides it, for example with a further term that has a parameter of its
    own, is therefore differentiated as the model that it is: the gradient reaches every
    parameter of its energy, and it is unbiased when the samples follow that energy. Such a
    method takes the arguments of :meth:`~dwave.plugins.torch.graph.GraphIndex.energy` and
    returns one energy per sample.

    Args:
        graph (GraphIndex): The graph of the Ising models; a model, such as a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, to
            differentiate with respect to its own biases. The function calls its
            ``resolve_biases``, ``validate_spins`` and ``energy``.
        spins (torch.Tensor): Samples of shape ``(*batch, M, n_nodes)`` drawn from the models at
            unit inverse temperature, ``M`` per model: spins ``-1`` and ``+1`` of a floating
            dtype, which need not be that of the biases. The statistic receives them as given,
            and :meth:`~dwave.plugins.torch.graph.GraphIndex.energy` converts them to the dtype
            of the biases.
        statistic (Callable): Maps ``spins`` and ``inputs`` to a tensor of shape ``(*batch, D)``
            and is symmetric in the ``M`` samples; for example
            :class:`~dwave.plugins.torch.nn.Mean` or :class:`~dwave.plugins.torch.nn.SquaredMMD`.
            A ``leave_one_out(spins, *inputs)`` method returning the statistics of all samples but
            one, of shape ``(*batch, M, D)``, is used if present; otherwise the statistic is
            evaluated once per sample (see :func:`leave_one_out`).
        *inputs (torch.Tensor): Further inputs of ``statistic``, such as the reference sample of
            :class:`~dwave.plugins.torch.nn.SquaredMMD`.
        linear (torch.Tensor, optional): Linear biases of shape ``(*batch, n_nodes)``, or
            ``(n_nodes,)`` for a single model. Defaults to ``None``, the graph module's own.
        quadratic (torch.Tensor, optional): Quadratic biases of the edges of shape
            ``(*batch, n_edges)``, or ``(n_edges,)``, in the order of the graph's edges. Defaults
            to ``None``, the graph module's own.

    Raises:
        TypeError: If biases are left out and the graph module holds none of its own,
            ``statistic`` is not callable, or ``spins`` is not a tensor.
        ValueError: If ``spins`` hold a value other than ``-1`` and ``+1`` (bits and scaled
            spins included) or have an integer or boolean dtype, the shapes are inconsistent,
            the biases are not as
            :meth:`~dwave.plugins.torch.graph.GraphIndex.validate_biases` requires, fewer than
            two samples per model are given (three for
            :class:`~dwave.plugins.torch.nn.SquaredMMD`, whose leave-one-out values need two
            remaining samples), the statistic does not return one row per model, or the
            ``energy`` of the graph module does not return one energy per sample.

    Returns:
        torch.Tensor: ``statistic(spins, *inputs)``, of shape ``(*batch, D)``: the same values
        to the last bit, in the wider of the dtypes of the statistic and of the biases.
    """
    if not callable(statistic):
        raise TypeError(
            "`statistic` should be a callable of the samples, got a "
            f"{type(statistic).__name__}: the arguments are (graph, spins, statistic, *inputs), "
            "and the biases are the keyword arguments `linear` and `quadratic`."
        )
    linear, quadratic = graph.resolve_biases(linear=linear, quadratic=quadratic)
    graph.validate_spins(spins, linear.shape[:-1])
    batch_shape, n_samples = spins.shape[:-2], spins.shape[-2]
    if n_samples < 2:
        raise ValueError(f"At least two samples per model are required, got {n_samples}.")
    spins = spins.detach()
    value = statistic(spins, *inputs)
    if value.ndim < 1 or value.shape[:-1] != batch_shape:
        raise ValueError(
            f"The statistic must return one row of values per model, shape {(*batch_shape, 'D')}, "
            f"got {tuple(value.shape)}."
        )
    with torch.no_grad():
        others = _leave_one_out(statistic, spins, *inputs)  # the spins are checked above
        expected = (*batch_shape, n_samples, value.shape[-1])
        if tuple(others.shape) != expected:
            raise ValueError(
                f"The leave-one-out statistics must have shape {expected}, got "
                f"{tuple(others.shape)}."
            )
        weights = value.unsqueeze(-2) - others
        weights = weights - weights.mean(-2, keepdim=True)
    # The energies are the graph module's own, so that a module that overrides `energy`, with
    # further terms or parameters, is differentiated as the model that it is
    energy = graph.energy(spins, linear=linear, quadratic=quadratic)
    if energy.shape != spins.shape[:-1]:
        raise ValueError(
            f"The `energy` of {type(graph).__name__} must return one energy per sample, shape "
            f"{tuple(spins.shape[:-1])}, got {tuple(energy.shape)}."
        )
    surrogate = -(weights * energy.unsqueeze(-1)).sum(-2)
    # surrogate - surrogate.detach() is exactly zero for finite energies, so the forward value
    # is exactly the statistic and the backward pass is that of the surrogate
    return value + (surrogate - surrogate.detach())
