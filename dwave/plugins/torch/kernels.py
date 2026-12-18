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
"""Hamming-isotropic kernels on spins, as profile tables and as differentiable sums.

A Hamming-isotropic kernel :math:`\\kappa(x, y) = f(d_H(x, y))` depends on two spin vectors
only through their Hamming distance :math:`d_H` (the number of coordinates where they differ),
so one *profile* :math:`f`, a value per distance ``0..dim``, describes it completely. This module
builds the profiles of the kernel battery behind the maximum mean discrepancy (MMD) of this
package and evaluates them at real distances for differentiable losses:

- :func:`kernel_profiles` is the ``(dim + 1, dim + 1)`` table of the fixed battery: row 0 the
  Gaussian kernel :math:`e^{-d / \\sqrt{dim}}`, row :math:`k` the order-:math:`k` kernel
  :math:`K_k(d) / \\binom{dim}{k}`, with :math:`K_k` the degree-:math:`k` Kravchuk polynomial,
  i.e. the average parity agreement over the :math:`\\binom{dim}{k}` parities of order :math:`k`.
- :func:`uniform_kernel_mean` is the mean of a kernel against the uniform distribution, its
  order-0 Walsh eigenvalue :math:`\\lambda_0`, in closed form.
- :func:`kernel_spectrum` is every Walsh eigenvalue of a kernel, from its profile: the weight
  that a squared MMD under the kernel puts on a mismatch at each interaction order.
- :class:`KravchukSums` is a :class:`torch.autograd.Function` returning
  :math:`\\sum_e R_k(d_e)` for every order :math:`k` at real distances :math:`d_e`, with a
  hand-written backward pass whose memory does not grow with ``dim``, and
  :func:`kernel_means` the mean kernel value per profile over a set of real distances.
- :func:`unbiased_mmd` is the formula of the unbiased estimate of a squared MMD, on three
  mean kernel values. :func:`squared_mmd` and :func:`squared_mmd_leave_one_out` evaluate it
  between samples at real distances, for
  :func:`~dwave.plugins.torch.nn.functional.maximum_mean_discrepancy_loss` and
  :class:`~dwave.plugins.torch.nn.SquaredMMD`.

Everything is computed in the dtype and on the device the caller asks for: float64 reproduces
each exact profile to about ``2e-14`` per entry at any dimension, float32 to about ``5e-7`` up
to ``dim = 200`` and about ``2e-5`` at ``dim = 4800``. The definitions, derivations and
references are in ``docs/evaluation.md``.
"""

from __future__ import annotations

import math
from typing import Any

import torch

__all__ = [
    "KravchukSums",
    "kernel_means",
    "kernel_profiles",
    "kernel_spectrum",
    "squared_mmd",
    "squared_mmd_leave_one_out",
    "unbiased_mmd",
    "uniform_kernel_mean",
    "validate_alpha",
]

# A torch device specification: a ``torch.device``, its name, or ``None`` for the default device.
Device = torch.device | str | None


def _log_binomials(
    dim: int, dtype: torch.dtype = torch.float64, device: Device = None
) -> torch.Tensor:
    """Natural logarithms of the binomial coefficients ``C(dim, k)`` for ``k = 0..dim``.

    Formed as ``lgamma(dim + 1) - lgamma(k + 1) - lgamma(dim - k + 1)`` in float64 and cast to
    ``dtype`` last: the three terms are of size ``dim log dim`` and cancel to a result of size at
    most ``dim log 2``, so a float32 sweep would lose about ``dim log dim * 2^-24`` absolute
    (``1e-3`` relative in the binomials at ``dim = 4800``), while float64 keeps every value
    within a few ``1e-12`` relative, and finite at any ``dim``, where ``C(dim, k)`` itself
    overflows past ``dim ~ 1030``.
    """
    k = torch.arange(dim + 1, dtype=torch.float64, device=device)
    logs = math.lgamma(dim + 1) - torch.lgamma(k + 1) - torch.lgamma(dim - k + 1)
    return logs.to(dtype)


def _binomial_pmf(
    dim: int, dtype: torch.dtype = torch.float64, device: Device = None
) -> torch.Tensor:
    """Binomial(``dim``, 1/2) probabilities of the distances ``d = 0..dim``, in ``dtype``.

    Exactly ``C(dim, d)`` of the ``2^dim`` spin vectors lie at Hamming distance ``d`` from any
    fixed one, so this is the distance law between a fixed point and a uniform draw, i.e. the
    weights of :func:`uniform_kernel_mean`. Formed in float64 log space as
    ``log C(dim, d) - dim log 2``, the logarithm of a probability and hence ``<= 0``: the
    exponential never overflows at any ``dim``, and tail entries below the float range
    underflow to exactly ``0``, which is what the weighted sum needs. Cast to ``dtype`` last, so
    a float32 table receives the correctly rounded law.
    """
    log_pmf = _log_binomials(dim, torch.float64, device) - dim * math.log(2.0)
    return log_pmf.exp().to(dtype)


def _normalized_kravchuk_matrix(
    dim: int, dtype: torch.dtype = torch.float64, device: Device = None
) -> torch.Tensor:
    """The ``(dim + 1, dim + 1)`` table ``R_k(d) = K_k(d) / C(dim, k)``, indexed ``[k, d]``.

    ``K_k(d) = sum_j (-1)^j C(d, j) C(dim - d, k - j)`` is the degree-``k`` Kravchuk
    polynomial: the sum of the parity agreements ``chi_S(x) chi_S(y)`` over the ``C(dim, k)``
    index sets ``S`` of size ``k`` at Hamming distance ``d``. ``R_k`` is their average, so every
    entry lies in ``[-1, 1]`` and no order overflows (the raw ``K_k`` exceed the float range
    past ``C(dim, k) ~ 1e308``). Rows ``0..dim // 2`` run the normalized three-term recurrence
    ``R_{k+1}(d) = ((dim - 2d) R_k(d) - k R_{k-1}(d)) / (dim - k)`` from ``R_0 = 1`` and
    ``R_1(d) = (dim - 2d) / dim``, which is numerically stable while ``C(dim, k)`` still grows.
    The rows above ``dim // 2`` are the exact reflection ``R_{dim-k}(d) = (-1)^d R_k(d)`` of the
    swept rows (complementing every index set), because the recurrence run past the middle
    divides rounding noise by a vanishing band size and diverges. Float64 entries are within
    about ``2e-14`` of the exact rationals; the sweep runs in ``dtype`` on ``device``.
    """
    distances = torch.arange(dim + 1, dtype=dtype, device=device)
    k1 = dim - 2.0 * distances  # (dim - 2d), the raw K_1
    mtx = torch.empty((dim + 1, dim + 1), dtype=dtype, device=device)
    half = dim // 2  # the sweep's last degree; every row above it is a reflection
    mtx[0] = 1.0  # R_0; replaced by the Gaussian profile in kernel_profiles
    if half >= 1:
        mtx[1] = k1 / dim
    for k in range(1, half):
        mtx[k + 1] = (k1 * mtx[k] - k * mtx[k - 1]) / (dim - k)
    parity_sign = 1.0 - 2.0 * (distances % 2)  # (-1)^d, the reflection twist
    mtx[half + 1 :] = parity_sign * mtx[: dim - half].flip(0)  # R_k = (-1)^d R_{dim-k}
    return mtx


def kernel_profiles(
    dim: int, dtype: torch.dtype = torch.float64, device: Device = None
) -> torch.Tensor:
    r"""The fixed kernel battery at dimension ``dim`` as a ``(dim + 1, dim + 1)`` profile table.

    Row ``j`` is the profile of battery entry ``j`` and column ``d`` its value at Hamming
    distance ``d``:

    - Row 0 is the Gaussian kernel :math:`e^{-d / \sqrt{dim}}`. On spins
      :math:`d_H = \|x - y\|^2 / 4`, so this is the Gaussian radial-basis-function kernel at
      bandwidth :math:`\sigma = \sqrt{dim}`, the scale on which the Hamming distance of
      independent coordinates concentrates (Hoeffding); a bandwidth that tracks it keeps the
      kernel non-degenerate as ``dim`` grows. It is strictly proper: its Walsh eigenvalues are
      positive at every order and decay geometrically with ratio
      :math:`\tanh(1 / (2 \sqrt{dim}))`.
    - Row ``k = 1..dim`` is the order-``k`` kernel :math:`K_k(d) / \binom{dim}{k}`: the average
      parity agreement over the order-``k`` band (unit diagonal, values in ``[-1, 1]``), whose
      squared maximum mean discrepancy (MMD) is the mean squared error per order-``k`` Walsh
      coefficient, the order-``k`` *Fourier weight* of the mismatch. Proper, but blind off its
      band.

    An :class:`~dwave.plugins.torch.evaluation.Evaluator` swaps its alpha row in at row 0 while
    it holds kernel weights; any ``(K, dim + 1)`` stack of rows (these, another bandwidth, a
    synthesized spectrum) can be handed to
    :func:`~dwave.plugins.torch.evaluation.blocked_scores`. :func:`kernel_spectrum` gives the
    Walsh eigenvalues of any such row, which say what the kernel sees at every order.

    Args:
        dim (int): The number of spins, ``>= 1``.
        dtype (torch.dtype): The floating dtype the table is swept and stored in. Defaults to
            ``torch.float64``, which is exact to about ``2e-14`` per entry at any dimension;
            float32 to about ``5e-7`` up to ``dim = 200`` and about ``2e-5`` at ``dim = 4800``.
        device (torch.device | str, optional): The device the table is allocated on. Defaults
            to ``None``, torch's default device.

    Raises:
        ValueError: If ``dim`` is below 1, or ``dtype`` is not a floating dtype: an integer
            table would hold truncated profiles.

    Returns:
        torch.Tensor: The ``(dim + 1, dim + 1)`` profile table in ``dtype`` on ``device``.
    """
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim!r}")
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError(f"dtype must be a floating dtype, got {dtype}.")
    table = _normalized_kravchuk_matrix(dim, dtype, device)  # row k = the order-k profile
    distances = torch.arange(dim + 1, dtype=dtype, device=device)
    table[0] = torch.exp(-distances / math.sqrt(dim))  # the Gaussian replaces the constant R_0
    return table


def uniform_kernel_mean(profiles: torch.Tensor) -> torch.Tensor:
    r"""The kernel's mean against the uniform distribution,
    :math:`\sum_d \binom{dim}{d} 2^{-dim} f(d)`.

    For a Hamming-isotropic kernel with profile :math:`f` the mean
    :math:`\mathbb E\,\kappa(x, Y)` over a uniform :math:`Y` is the same number
    :math:`\lambda_0` for every :math:`x`, the kernel's order-0 Walsh eigenvalue, so it is also
    :math:`\mathbb E\,\kappa(Y, Y')` for two uniform draws, and the whole of the uniform
    distribution's contribution to :math:`\mathrm{MMD}^2(P, U) = \mathbb E_P\,\kappa(X, X') -
    \lambda_0`. The sum weights the profile by the Binomial(``dim``, 1/2) distance law, in the
    profile's dtype on its device. Closed forms it reproduces to float tolerance: ``0`` for every
    order-``k`` row (a band of order ``k >= 1`` has no order-0 component) and
    :math:`((1 + e^{-1 / \sqrt{dim}}) / 2)^{dim}` for the Gaussian row.

    Args:
        profiles (torch.Tensor): One profile (a 1-D tensor of ``dim + 1`` values) or a stack of
            them (a 2-D ``(K, dim + 1)`` table, one profile per row).

    Raises:
        TypeError: If ``profiles`` is not a tensor.
        ValueError: If ``profiles`` is not 1-D or 2-D with at least two columns, or has an
            integer or boolean dtype, which would truncate the distance law to zeros.

    Returns:
        torch.Tensor: A 0-d tensor for one profile, a ``(K,)`` tensor for a stack.
    """
    if not isinstance(profiles, torch.Tensor):
        raise TypeError(f"profiles must be a torch.Tensor, got {type(profiles).__name__}.")
    if profiles.ndim not in (1, 2) or profiles.shape[-1] < 2:
        raise ValueError(
            "profiles must be a 1-D or 2-D table of dim + 1 >= 2 columns, got "
            f"{tuple(profiles.shape)}"
        )
    if not profiles.is_floating_point():
        raise ValueError(f"profiles must have a floating dtype, got {profiles.dtype}.")
    dim = profiles.shape[-1] - 1
    return profiles @ _binomial_pmf(dim, profiles.dtype, profiles.device)


def kernel_spectrum(profiles: torch.Tensor) -> torch.Tensor:
    r"""The Walsh eigenvalues of kernels given by their profiles: one eigenvalue per interaction
    order, which says how much a squared MMD under the kernel counts a mismatch at that order.

    A *parity* is the product of the spins of an index set :math:`S`,
    :math:`\chi_S(x) = \prod_{i \in S} x_i`, and its *order* is the size of :math:`S`. The
    parities are the eigenfunctions of every Hamming-isotropic kernel :math:`\kappa`: for a
    uniformly random :math:`Y`, :math:`\mathbb E\,\kappa(x, Y)\,\chi_S(Y) = \lambda_{|S|}\,
    \chi_S(x)`. The eigenvalue depends on the parity through its order :math:`j` only, and for
    the profile :math:`f` it is

    .. math::
        \lambda_j = \sum_{d = 0}^{dim} \binom{dim}{d} 2^{-dim}\, f(d)\, R_j(d),
        \qquad R_j(d) = K_j(d) \Big/ \binom{dim}{j},

    with :math:`K_j` the Kravchuk polynomial of degree :math:`j`. The kernel is then
    :math:`\kappa(x, y) = \sum_S \lambda_{|S|}\, \chi_S(x)\, \chi_S(y)`, and the squared MMD
    between two distributions is :math:`\sum_j \lambda_j E_j`, where :math:`E_j` sums the
    squared differences of their mean parities of order :math:`j`. So :math:`\lambda_j` is the
    weight of one unit of mismatch at order :math:`j`. Read three things off the result:

    - The squared MMD of two distributions cannot be negative exactly when no eigenvalue of
      the orders ``1..dim`` is negative. A profile with a negative one is not a kernel to
      score with.
    - The kernel tells any two distributions apart exactly when those eigenvalues are all
      positive. An order whose eigenvalue is zero is invisible to it.
    - Entry 0 is :func:`uniform_kernel_mean`. It cancels in every squared MMD.

    The matrix of the kernel over all :math:`2^{dim}` configurations has the eigenvalue
    :math:`2^{dim} \lambda_j` once for each of the :math:`\binom{dim}{j}` parities of order
    :math:`j`. For the rows of :func:`kernel_profiles` the closed forms are
    :math:`\lambda_j = \lambda_0\, \tanh(1 / (2 \sqrt{dim}))^j` for the Gaussian row and
    :math:`1 / \binom{dim}{k}` at order :math:`k` alone for the order-:math:`k` row.

    The sum runs in ``torch.float64`` over a table of :math:`(dim + 1)^2` Kravchuk values, and
    the result is cast to the dtype of the profiles. Rounding sets a floor under the result:
    an eigenvalue far below the largest comes out as noise of either sign, of about ``1e-16``
    times the largest at ``dim = 48`` and ``1e-13`` at ``dim = 4800``. The Gaussian row falls
    below that floor from about order 17 on.

    Args:
        profiles (torch.Tensor): Profiles of shape ``(..., dim + 1)`` in a floating dtype: the
            values of each kernel at the Hamming distances ``0..dim``. One profile, or any
            stack of them, such as the table of :func:`kernel_profiles`.

    Raises:
        TypeError: If ``profiles`` is not a tensor.
        ValueError: If ``profiles`` has an integer or boolean dtype, or fewer than two entries
            on its last axis.

    Returns:
        torch.Tensor: The eigenvalues, of shape ``(..., dim + 1)`` like the profiles: entry
        ``j`` is :math:`\lambda_j`, for the orders ``j = 0..dim``.
    """
    if not isinstance(profiles, torch.Tensor):
        raise TypeError(f"profiles must be a torch.Tensor, got {type(profiles).__name__}.")
    if not profiles.is_floating_point() or profiles.ndim < 1 or profiles.shape[-1] < 2:
        raise ValueError(
            "profiles must be a floating tensor of shape (..., dim + 1) with dim >= 1, got "
            f"dtype {profiles.dtype} and shape {tuple(profiles.shape)}."
        )
    dim = profiles.shape[-1] - 1
    polynomials = _normalized_kravchuk_matrix(dim, torch.float64, profiles.device)  # [j, d]
    weighted = profiles.to(torch.float64) * _binomial_pmf(dim, torch.float64, profiles.device)
    return (weighted @ polynomials.T).to(profiles.dtype)


def validate_alpha(alpha: torch.Tensor, dim: int | None = None) -> None:
    """Raise unless ``alpha`` holds kernel weights: one finite, nonnegative weight per
    interaction order, at least one of them positive.

    Kernel weights make a headline kernel out of the order kernels: weight ``alpha[k - 1]``
    multiplies the order-``k`` kernel of :func:`kernel_profiles`.

    Args:
        alpha (torch.Tensor): The weights to check, a 1-D tensor.
        dim (int, optional): The number of spins, which the number of weights must equal.
            Defaults to ``None``, any number of at least one.

    Raises:
        ValueError: If ``alpha`` is not a 1-D tensor, holds no weight or another number of
            weights than ``dim``, or holds a weight that is not finite or is negative, or no
            positive weight.
    """
    if not isinstance(alpha, torch.Tensor) or alpha.ndim != 1:
        raise ValueError(
            "alpha must be a 1-D tensor of one weight per order, got "
            f"{tuple(alpha.shape) if isinstance(alpha, torch.Tensor) else type(alpha)}"
        )
    if dim is not None and alpha.shape[0] != dim:
        raise ValueError(f"alpha must hold one weight per order 1..{dim}, got {alpha.shape[0]}")
    if alpha.numel() == 0:
        raise ValueError("alpha must hold at least one weight")
    if not bool(torch.isfinite(alpha).all()):
        raise ValueError("alpha must be finite")
    if bool((alpha < 0).any()) or not bool((alpha > 0).any()):
        raise ValueError("alpha must be nonnegative with at least one positive entry")


def unbiased_mmd(
    within_x: torch.Tensor, within_y: torch.Tensor, cross: torch.Tensor
) -> torch.Tensor:
    r"""The unbiased estimate of a squared maximum mean discrepancy (MMD) from three mean kernel
    values: ``within_x + within_y - 2 * cross``.

    For two samples :math:`x_1, \dots, x_n` and :math:`y_1, \dots, y_m` and a kernel :math:`k`,
    the estimate is

    .. math::
        \frac{1}{n (n - 1)} \sum_{i \ne i'} k(x_i, x_{i'})
        + \frac{1}{m (m - 1)} \sum_{j \ne j'} k(y_j, y_{j'})
        - \frac{2}{n m} \sum_{i, j} k(x_i, y_j).

    The first two terms are the mean kernel value *within* each sample, over the ordered pairs
    of distinct rows. Leaving out the pairs of a row with itself is what makes the estimate
    unbiased for independent rows. The third term is twice the mean kernel value *across* the
    samples, over all pairs.

    This function is the one place where the package combines the three means. Its callers
    differ in how they compute them. :func:`squared_mmd` evaluates the kernels at real
    distances, so that it is differentiable.
    :func:`~dwave.plugins.torch.evaluation.blocked_scores` counts exact Hamming distances of
    spins. A distribution whose kernel means are known in closed form needs no sample: for the
    uniform distribution, ``within_y`` and ``cross`` are both :func:`uniform_kernel_mean`.

    Args:
        within_x (torch.Tensor): Mean kernel value over the ordered pairs of distinct rows of
            the first sample. Any shape: for example one entry per kernel and per block.
        within_y (torch.Tensor): The same for the second sample. It broadcasts against
            ``within_x``.
        cross (torch.Tensor): Mean kernel value over all pairs of a row of the first sample
            with a row of the second. It broadcasts likewise.

    Returns:
        torch.Tensor: The estimates, in the broadcast shape of the three arguments. An
        estimate can be negative: it scatters around the squared MMD, which is zero for two
        samples of one distribution.
    """
    return within_x + within_y - 2 * cross


# --------------------------------------------------------------------------------------
# Kernel profiles at real distances: the differentiable path behind the losses
# --------------------------------------------------------------------------------------


def _check_distances(distances: torch.Tensor, name: str) -> None:
    """Raise unless ``distances`` is a floating tensor of shape ``(..., E)``.

    The kernels are evaluated at real distances and their sums are stored in the dtype of the
    distances. An integer dtype would therefore truncate every sum toward zero, so integer
    distances are refused and not cast.

    Raises:
        TypeError: If ``distances`` is not a tensor.
        ValueError: If ``distances`` has an integer or boolean dtype, or no dimension.
    """
    if not isinstance(distances, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(distances).__name__}.")
    if not distances.is_floating_point():
        raise ValueError(
            f"{name} must have a floating dtype, got {distances.dtype}: the kernel sums are "
            f"stored in the dtype of the distances, and an integer dtype would truncate them. "
            f"Cast integer distances with `.float()` first."
        )
    if distances.ndim < 1:
        raise ValueError(
            f"{name} must have shape (..., E), with the distances to sum over on the last axis, "
            f"got a tensor without dimensions."
        )


def _twist(d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``cos(pi d)`` and ``-pi sin(pi d)``, the reflection's twist and its derivative, exact at
    integer distances in every dtype.

    The angle is reduced to the nearest integer first, ``cos(pi d) = (-1)^m cos(pi (d - m))`` and
    ``sin(pi d) = (-1)^m sin(pi (d - m))`` with ``m = round(d)``: ``d - m`` is exact in floating
    point, so at an integer distance the sine is exactly zero and the cosine exactly ``+-1``,
    where ``torch.sin(math.pi * d)`` in float32 would carry an error of about ``3e-7 d`` and
    contaminate the gradient of the reflected rows on spins.
    """
    nearest = d.round()
    sign = 1.0 - 2.0 * (nearest % 2)  # (-1)^m
    angle = math.pi * (d - nearest)
    return sign * torch.cos(angle), -math.pi * sign * torch.sin(angle)


class KravchukSums(torch.autograd.Function):
    r"""Sums of the order kernels over real distances, with a gradient in ``O(E)`` memory.

    ``KravchukSums.apply(d, dim)`` maps a tensor ``d`` of real distances, of shape ``(..., E)``,
    to the ``dim + 1`` sums over its last axis, :math:`S_k = \sum_e F_k(d_e)` for
    :math:`k = 0..dim`, of shape ``(dim + 1, ...)``. Here :math:`F_k` is the function the kernel
    table evaluates in row :math:`k`, extended to real distances: the normalized Kravchuk
    polynomial :math:`R_k` for :math:`k \le \lfloor dim / 2 \rfloor`, run by the same three-term
    recurrence as :func:`kernel_profiles`, and the smooth reflection
    :math:`\cos(\pi d)\, R_{dim-k}(d)` above it, which equals :math:`R_k` at every integer
    distance (:math:`\cos(\pi d)` is :math:`(-1)^d` there). On spins the sums therefore
    reproduce the table exactly; on soft spins, a real distance :math:`d = (dim - \langle x, y
    \rangle) / 2` from a Gram of entries in ``[-1, 1]``, they are a smooth surrogate.
    :math:`S_k / E` is the mean order-:math:`k` kernel value over the pairs, which
    :func:`kernel_means` returns.

    Plain autograd through the recurrence would keep the rows of the ``dim // 2 + 1`` orders
    it sweeps alive between forward and backward, a few tensors of ``E`` entries each, a count
    that grows with ``dim``; this function saves only ``d`` and
    recomputes the rows in the backward sweep, carrying their derivatives alongside, so both
    passes cost ``O(E dim)`` time and a handful of tensors of ``d``'s size. The backward pass is
    the exact vector-Jacobian product of the functions the forward evaluates (``docs/evaluation.md``
    proves it; the tests check it against finite differences and against autograd through the
    unrolled recurrence). ``dim`` receives no gradient.
    """

    @staticmethod
    def forward(ctx: Any, d: torch.Tensor, dim: int) -> torch.Tensor:
        """Sweep the recurrence once, writing each row's sum and its reflection's as produced.

        Args:
            ctx: The autograd context; ``d`` is saved on it for the backward pass, and ``dim``.
            d (torch.Tensor): Real Hamming distances in ``[0, dim]`` of shape ``(..., E)``
                (flattened Gram entries, typically), in a floating dtype on the batch's
                device. The range is not checked.
            dim (int): The number of spins.

        Raises:
            TypeError: If ``d`` is not a tensor.
            ValueError: If ``d`` has an integer or boolean dtype, which would truncate the
                sums, or no dimension.

        Returns:
            torch.Tensor: The sums ``S_0..S_dim`` over the last axis of ``d``, of shape
            ``(dim + 1, ...)`` in ``d``'s dtype on its device.
        """
        _check_distances(d, "d")
        ctx.save_for_backward(d)
        ctx.dim = dim
        half = dim // 2
        n = float(dim)
        sums = d.new_empty((dim + 1, *d.shape[:-1]))
        twist, _ = _twist(d)  # the reflection's (-1)^d, at real d
        k1 = n - 2.0 * d
        prev = torch.ones_like(d)  # R_0
        sums[0] = prev.sum(-1)
        if dim > half:  # row dim is the reflection of row 0
            sums[dim] = (twist * prev).sum(-1)
        if half >= 1:
            cur = k1 / n  # R_1
            sums[1] = cur.sum(-1)
            if dim - 1 > half:  # false at dim = 2 only (not reached at dim = 1)
                sums[dim - 1] = (twist * cur).sum(-1)
            for k in range(1, half):  # R_{k+1} from R_k and R_{k-1}
                nxt = (k1 * cur - k * prev) / (n - k)
                sums[k + 1] = nxt.sum(-1)
                if dim - k - 1 > half:
                    sums[dim - k - 1] = (twist * nxt).sum(-1)
                prev, cur = cur, nxt
        return sums

    @staticmethod
    def backward(ctx: Any, grad_sums: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Accumulate ``sum_k g_k F_k'(d_e)`` by re-sweeping the recurrence with derivatives.

        The derivative recurrence is
        ``R'_{k+1} = ((dim - 2d) R'_k - 2 R_k - k R'_{k-1}) / (dim - k)`` from ``R'_0 = 0`` and
        ``R'_1 = -2 / dim``; a reflected row contributes ``cos(pi d) R'_k - pi sin(pi d) R_k``
        by the product rule.

        Args:
            ctx: The autograd context holding ``d`` and ``dim``.
            grad_sums (torch.Tensor): The upstream gradient ``g`` of shape ``(dim + 1, ...)``,
                one entry per sum.

        Returns:
            tuple[torch.Tensor, None]: The gradient with respect to ``d`` (its shape) and
            ``None`` for ``dim``.
        """
        (d,) = ctx.saved_tensors
        dim = ctx.dim
        half = dim // 2
        n = float(dim)
        twist, twist_d = _twist(d)
        k1 = n - 2.0 * d
        g = grad_sums.unsqueeze(-1)  # (dim + 1, ..., 1): one upstream scalar per sum
        grad_d = torch.zeros_like(d)

        def accumulate(k: int, row: torch.Tensor, row_d: torch.Tensor) -> None:
            """Add row ``k``'s term and, when it exists, its reflection's into the gradient."""
            nonlocal grad_d
            grad_d = grad_d + g[k] * row_d
            if dim - k > half:  # row dim - k is this row's reflection
                grad_d = grad_d + g[dim - k] * (twist * row_d + twist_d * row)

        prev, prev_d = torch.ones_like(d), torch.zeros_like(d)  # R_0, R'_0
        accumulate(0, prev, prev_d)
        if half >= 1:
            cur, cur_d = k1 / n, torch.full_like(d, -2.0 / n)  # R_1, R'_1
            accumulate(1, cur, cur_d)
            for k in range(1, half):
                nxt = (k1 * cur - k * prev) / (n - k)
                nxt_d = (k1 * cur_d - 2.0 * cur - k * prev_d) / (n - k)
                accumulate(k + 1, nxt, nxt_d)
                prev, prev_d, cur, cur_d = cur, cur_d, nxt, nxt_d
        return grad_d, None


def kernel_means(
    distances: torch.Tensor, dim: int, alpha: torch.Tensor | None = None
) -> torch.Tensor:
    r"""Mean kernel value over the last axis of real distances, for every profile of the battery.

    Entry ``k = 1..dim`` of the result is the mean of the order-``k`` kernel over the distances,
    :math:`\frac1E \sum_e F_k(d_e)` (see :class:`KravchukSums`), and entry 0 is the headline
    kernel: the mean of the Gaussian kernel :math:`e^{-d / \sqrt{dim}}`, or, when kernel weights
    ``alpha`` are given, the alpha row :math:`\sum_k \alpha_k \cdot` (order-``k`` mean). At
    integer distances every entry is the mean of the corresponding row of
    :func:`kernel_profiles`; at real distances, the smooth extension. Differentiable in
    ``distances``, in ``O(E)`` memory. The kernel weights are cast to the dtype of the distances
    and moved to their device.

    Args:
        distances (torch.Tensor): Real Hamming distances in ``[0, dim]`` of shape ``(..., E)``
            with ``E >= 1``, in a floating dtype, for example the entries
            ``(dim - <x, y>) / 2`` of a Gram of soft spins. The range is not checked.
        dim (int): The number of spins, ``>= 1``.
        alpha (torch.Tensor, optional): Kernel weights over orders ``1..dim``, a 1-D tensor of
            ``dim`` finite nonnegative entries with at least one positive. Defaults to ``None``,
            the Gaussian headline.

    Raises:
        TypeError: If ``distances`` is not a tensor.
        ValueError: If ``distances`` has an integer or boolean dtype, which would truncate the
            means, or holds no distance on its last axis, ``dim`` is below 1, or ``alpha`` is
            given and invalid.

    Returns:
        torch.Tensor: The ``(dim + 1, ...)`` means, entry 0 the headline and entry ``k`` the
        order-``k`` kernel.
    """
    _check_distances(distances, "distances")
    if distances.shape[-1] == 0:
        raise ValueError(
            "distances must hold at least one distance on its last axis, got shape "
            f"{tuple(distances.shape)}."
        )
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim!r}")
    if alpha is not None:
        validate_alpha(alpha, dim)
    return _kernel_means(distances, dim, alpha)


def _kernel_means(distances: torch.Tensor, dim: int, alpha: torch.Tensor | None) -> torch.Tensor:
    """:func:`kernel_means` without its checks, for arguments that the caller has checked."""
    count = distances.shape[-1]
    means = KravchukSums.apply(distances, dim) / count  # entry k; [0] is R_0 = 1
    if alpha is None:
        head = torch.exp(-distances / math.sqrt(dim)).sum(-1) / count
    else:
        head = torch.einsum("k,k...->...", alpha.to(means), means[1:])
    return torch.cat([head[None], means[1:]])


# --------------------------------------------------------------------------------------
# The unbiased estimate of the squared MMD between samples, at real distances
# --------------------------------------------------------------------------------------


def _off_diagonal_distances(z: torch.Tensor, dim: int) -> torch.Tensor:
    """The real Hamming distances ``(dim - <z_i, z_j>) / 2`` between distinct rows of ``z``.

    Args:
        z (torch.Tensor): Soft spins of shape ``(..., n, dim)``.
        dim (int): The number of spins.

    Returns:
        torch.Tensor: The distances of the ``n (n - 1)`` ordered off-diagonal pairs, of shape
        ``(..., n, n - 1)``, row ``i`` holding the distances of row ``i`` to every other row.
    """
    n = z.shape[-2]
    off_diagonal = ~torch.eye(n, dtype=torch.bool, device=z.device)
    distances = (dim - z @ z.mT) / 2
    return distances[..., off_diagonal].reshape(*z.shape[:-2], n, n - 1)


def _pair_distances(
    spins: torch.Tensor, reference: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The real Hamming distances between the rows that the three terms of the estimate pair.

    Args:
        spins (torch.Tensor): Rows of shape ``(*batch, M, dim)``.
        reference (torch.Tensor): Reference rows of shape ``(*batch, R, dim)`` or ``(R, dim)``.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: The distances of every row of
        ``spins`` to the other rows, shape ``(*batch, M, M - 1)``; of every row of ``spins`` to
        every reference row, shape ``(*batch, M, R)``; and of every reference row to the other
        reference rows, with the leading shape of ``reference`` and the trailing shape
        ``(R, R - 1)``. All are in the wider of the two dtypes.
    """
    dim = spins.shape[-1]
    dtype = torch.promote_types(spins.dtype, reference.dtype)
    spins, reference = spins.to(dtype), reference.to(dtype)
    within = _off_diagonal_distances(spins, dim)
    cross = (dim - spins @ reference.mT) / 2
    return within, cross, _off_diagonal_distances(reference, dim)


def squared_mmd(
    spins: torch.Tensor, reference: torch.Tensor, alpha: torch.Tensor | None = None
) -> torch.Tensor:
    r"""Unbiased estimates of the squared maximum mean discrepancy (MMD) between spins and a
    reference, under every kernel of the battery.

    This is the one implementation of the differentiable estimate. For the rows
    :math:`s_1, \dots, s_M` of ``spins`` and the rows :math:`z_1, \dots, z_R` of ``reference``
    it evaluates :func:`unbiased_mmd` on three mean kernel values: among the rows of the spins,
    among the rows of the reference, and across the two. The kernels are those of
    :func:`kernel_means`, evaluated at the real distance
    :math:`(dim - \langle s, z \rangle) / 2`. On spins that is the Hamming distance, and every
    estimate is exact. On soft spins the estimate is a smooth extension, with a gradient to
    ``spins`` and to ``reference``.

    Leading dimensions are batch dimensions, and every batch element gets its own estimate:
    nothing is averaged over them. A caller that scores blocks of rows makes the blocks a
    batch dimension: ``squared_mmd(spins.unflatten(0, (-1, block_size)), ...)``. It then holds
    one estimate per block. Their standard deviation over the blocks, divided by the square
    root of their number, is the standard error of their mean.

    The function checks nothing. Its callers check their arguments once:
    :func:`~dwave.plugins.torch.nn.functional.maximum_mean_discrepancy_loss` and
    :class:`~dwave.plugins.torch.nn.SquaredMMD`. Called directly, it scores bits and values
    outside ``[-1, 1]`` without an error, so check such rows first with
    :func:`~dwave.plugins.torch.spins.validate_soft_spins`. It also computes all batch elements
    at once: for many large blocks, the loss scores a few blocks per call, which keeps the
    time and the memory of a loop over the blocks. The computation runs in the wider of the two
    dtypes, and ``alpha`` is cast to it.

    Args:
        spins (torch.Tensor): Rows of shape ``(*batch, M, dim)`` with ``M >= 2``: spins, or soft
            spins in ``[-1, 1]``, for example samples of a model.
        reference (torch.Tensor): Reference rows of shape ``(*batch, R, dim)``, or ``(R, dim)``
            for one reference shared by every batch element, with ``R >= 2``, for example data.
        alpha (torch.Tensor, optional): Kernel weights over orders ``1..dim`` (see
            :func:`validate_alpha`), which replace the Gaussian headline by their combination
            of the order kernels. Defaults to ``None``, the Gaussian headline.

    Returns:
        torch.Tensor: Estimates of shape ``(*batch, dim + 1)``: entry 0 under the headline
        kernel, entry ``k`` under the order-``k`` kernel.
    """
    dim = spins.shape[-1]
    within, cross, within_reference = (
        _kernel_means(distances.flatten(-2), dim, alpha).movedim(0, -1)
        for distances in _pair_distances(spins, reference)
    )
    return unbiased_mmd(within, within_reference, cross)


def squared_mmd_leave_one_out(
    spins: torch.Tensor, reference: torch.Tensor, alpha: torch.Tensor | None = None
) -> torch.Tensor:
    r"""The estimates of :func:`squared_mmd` on every set of all rows of ``spins`` but one.

    Entry ``m`` along the row dimension is the estimate from the rows other than :math:`s_m`
    and the whole reference. All ``M`` of them come from one pass over the distances: the mean
    kernel value of every row with the other rows and with the reference. ``M`` separate calls
    of :func:`squared_mmd` would cost ``M`` passes. The gradient estimator of
    :func:`~dwave.plugins.torch.nn.functional.expectation` is built on these values, with the
    samples of a model as the rows.

    The arguments are those of :func:`squared_mmd`, and nothing is checked here either.

    Args:
        spins (torch.Tensor): Rows of shape ``(*batch, M, dim)`` with ``M >= 3``, so that at
            least two rows remain.
        reference (torch.Tensor): Reference rows of shape ``(*batch, R, dim)`` or ``(R, dim)``,
            with ``R >= 2``.
        alpha (torch.Tensor, optional): Kernel weights over orders ``1..dim``. Defaults to
            ``None``, the Gaussian headline.

    Returns:
        torch.Tensor: Estimates of shape ``(*batch, M, dim + 1)``.
    """
    dim, num_rows = spins.shape[-1], spins.shape[-2]
    within, cross, within_reference = _pair_distances(spins, reference)
    # Per row of the spins: its mean kernel value with the other rows, and with the reference
    within = _kernel_means(within, dim, alpha).movedim(0, -1)  # (*batch, M, dim + 1)
    cross = _kernel_means(cross, dim, alpha).movedim(0, -1)  # (*batch, M, dim + 1)
    within_reference = _kernel_means(within_reference.flatten(-2), dim, alpha).movedim(0, -1)
    # Without row m, the mean among the rows runs over the (M - 1)(M - 2) ordered pairs that
    # remain: all M (M - 1) pairs but the 2 (M - 1) pairs that hold row m
    within_others = (within.sum(-2, keepdim=True) - 2 * within) / (num_rows - 2)
    cross_others = (cross.sum(-2, keepdim=True) - cross) / (num_rows - 1)
    return unbiased_mmd(within_others, within_reference.unsqueeze(-2), cross_others)
