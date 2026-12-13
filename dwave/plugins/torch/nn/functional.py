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

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from dwave.plugins.torch.kernels import (
    _check_soft_spins,
    _off_diagonal_distances,
    _validate_alpha,
    kernel_means,
)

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


def maximum_mean_discrepancy_loss(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: torch.Tensor | None = None,
    block_size: int | None = None,
) -> torch.Tensor:
    r"""Unbiased estimates of the squared maximum mean discrepancy (MMD) between two samples of
    spins under every kernel of the battery, differentiable in both samples.

    The `squared MMD <https://jmlr.org/papers/v13/gretton12a.html>`_ between the distributions
    :math:`p` and :math:`q` of the samples under a kernel :math:`k` is

    .. math::
        \mathrm{MMD}^2(p, q) = \mathbb E_{x, x' \sim p}[k(x, x')]
            + \mathbb E_{y, y' \sim q}[k(y, y')] - 2\,\mathbb E_{x \sim p, y \sim q}[k(x, y)],

    which is zero if :math:`p = q` and positive otherwise for a characteristic kernel. Its
    unbiased estimate from :math:`n_x` samples :math:`x_i` and :math:`n_y` samples :math:`y_j`
    is the U-statistic

    .. math::
        \frac{1}{n_x (n_x - 1)} \sum_{i \ne i'} k(x_i, x_{i'})
        + \frac{1}{n_y (n_y - 1)} \sum_{j \ne j'} k(y_j, y_{j'})
        - \frac{2}{n_x n_y} \sum_{i, j} k(x_i, y_j).

    The kernels are the Hamming-isotropic battery of :mod:`dwave.plugins.torch.kernels`, and
    the result holds one estimate per profile: entry 0 the headline kernel, the Gaussian kernel
    :math:`e^{-d_H / \sqrt{dim}}` or, when kernel weights ``alpha`` are given, the alpha row
    :math:`\sum_k \alpha_k K_k / \binom{dim}{k}`, and entry :math:`k = 1..dim` the order-:math:`k`
    kernel, whose estimate is the mean squared error per order-:math:`k` parity coefficient (the
    order-:math:`k` Fourier weight of the mismatch). The kernels are evaluated at the real
    distance :math:`d = (dim - \langle x, y \rangle) / 2`: on hard spins this is the Hamming
    distance and every entry is exact, and on soft spins in ``[-1, 1]`` (a ``tanh`` output) the
    loss is a smooth extension that agrees with the hard-spin estimate at the corners of the
    cube. Between the corners the headline's Gaussian surrogate
    :math:`e^{-(dim - \langle x, y \rangle) / (2 \sqrt{dim})}` is still a positive-definite
    kernel, and so are the order-1 kernel and, up to a constant that cancels in the estimate,
    the order-2 kernel (for ``dim >= 4``), so these entries are squared MMDs of soft points too.
    From order 3 on the extensions are not positive definite off the corners, so those entries,
    and an alpha row that weighs them, are smooth extensions of the hard-spin estimates that
    can be negative in the population: round soft spins with :func:`straight_through_spins`
    to train on them. Both samples receive their gradient
    through the inner products; the order kernels are summed by
    :class:`~dwave.plugins.torch.kernels.KravchukSums` in memory that does not grow with
    ``dim``.

    With ``block_size`` given, both samples must hold the same number of rows ``m`` and are cut
    into ``m / block_size`` blocks scored block against block and averaged, the paired
    construction of :meth:`~dwave.plugins.torch.evaluation.Evaluator.score`, with Gram work and
    memory falling from ``O(m^2)`` to ``O(m block_size)``.

    The computation runs in the wider of the two samples' dtypes, so the ``torch.float32``
    samples of a sampler meet data in ``torch.float64`` as they are, and the kernel weights are
    cast to that dtype and moved to the samples' device, so the weights of an evaluator serve
    any sample. The two samples must be on one device.

    Args:
        x (torch.Tensor): A ``(n_x, dim)`` tensor of samples from distribution ``p``, hard or
            soft spins in ``[-1, 1]`` of a floating dtype, ``n_x >= 2``.
        y (torch.Tensor): A ``(n_y, dim)`` tensor of samples from distribution ``q``, likewise.
        alpha (torch.Tensor, optional): Kernel weights over orders ``1..dim``, a 1-D tensor of
            ``dim`` finite nonnegative entries with at least one positive, for example the
            weights an :class:`~dwave.plugins.torch.evaluation.Evaluator` calibrated. Defaults
            to ``None``, the Gaussian headline.
        block_size (int, optional): Rows per block, ``>= 2`` and a divisor of the common row
            count. Defaults to ``None``, one block of all rows.

    Raises:
        ValueError: If ``x`` or ``y`` is not a 2-D floating tensor of finite values in
            ``[-1, 1]`` with at least two rows, their feature dimensions differ, ``alpha`` is
            invalid, or ``block_size`` is given and is below 2, does not divide the rows, or
            the row counts differ.

    Returns:
        torch.Tensor: A ``(dim + 1,)`` tensor in the wider of the samples' dtypes: per profile,
        the unbiased estimate of the squared MMD, differentiable in ``x`` and ``y``.
    """
    _check_soft_spins(x, "x")
    _check_soft_spins(y, "y")
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError(
            f"x and y must be 2-D (n, dim) samples, got shapes {tuple(x.shape)} and "
            f"{tuple(y.shape)}."
        )
    if x.shape[1] != y.shape[1]:
        raise ValueError(
            f"Feature shapes of x and y must match, got {tuple(x.shape)} and {tuple(y.shape)}."
        )
    if x.shape[0] < 2 or y.shape[0] < 2:
        raise ValueError(
            "x and y must each hold at least two samples, got shapes "
            f"{tuple(x.shape)} and {tuple(y.shape)}."
        )
    dim = x.shape[1]
    if alpha is not None:
        _validate_alpha(alpha, dim)
    dtype = torch.promote_types(x.dtype, y.dtype)
    x, y = x.to(dtype), y.to(dtype)
    if block_size is None:
        blocks = [(x, y)]
    else:
        if x.shape[0] != y.shape[0]:
            raise ValueError(
                "x and y must hold the same number of rows to be scored block against block, "
                f"got {x.shape[0]} and {y.shape[0]}."
            )
        if block_size < 2 or x.shape[0] % block_size:
            raise ValueError(
                f"block_size must be >= 2 and divide the {x.shape[0]} rows, got {block_size!r}."
            )
        blocks = list(zip(x.split(int(block_size)), y.split(int(block_size))))
    per_block = []
    for x_block, y_block in blocks:
        d_xx = _off_diagonal_distances(x_block, dim)
        d_yy = _off_diagonal_distances(y_block, dim)
        d_xy = (dim - x_block @ y_block.mT) / 2
        per_block.append(
            kernel_means(d_xx.reshape(-1), dim, alpha)
            + kernel_means(d_yy.reshape(-1), dim, alpha)
            - 2 * kernel_means(d_xy.reshape(-1), dim, alpha)
        )
    return torch.stack(per_block).mean(0)


def pseudo_kl_divergence_loss(
    boltzmann_machine: GraphRestrictedBoltzmannMachine,
    spins: torch.Tensor,
    logits: torch.Tensor,
    samples: torch.Tensor,
) -> torch.Tensor:
    """A pseudo Kullback-Leibler divergence loss function for a discrete autoencoder with a
    Boltzmann machine prior.

    This is not the true KL divergence, but the gradient of this function is the same as
    the KL divergence gradient. See https://arxiv.org/abs/1609.02200 for more details.

    The loss is the average, over the batch, of the energy of the encoder's spins under the
    Boltzmann machine (up to a constant that does not depend on the encoder) minus the entropy of
    the encoder's factorized distribution over the spins of each data point.

    The value is therefore no measure of the divergence. In place of the logarithm of the
    partition function of the Boltzmann machine it holds minus the average energy of
    ``samples``, so it differs from the KL divergence by a term that does not depend on the
    encoder: with ``spins`` drawn from the encoder's distribution and ``samples`` drawn from the
    Boltzmann machine, its expectation is the KL divergence, averaged over the batch, minus the
    entropy of the Boltzmann machine. The value is negative, on average, whenever the divergence
    is the smaller of the two. The gradient is an estimate of the gradient of the KL divergence.
    With respect to the parameters of the Boltzmann machine it is a Monte Carlo estimate from
    ``spins`` and ``samples``, which is unbiased when ``samples`` follow the Boltzmann machine.
    With respect to the encoder it is the exact gradient of the entropy term plus the gradient of
    the energy term through ``spins``, which for :func:`gumbel_spins` is the gradient of the
    relaxation and not of the discrete draw.

    Args:
        boltzmann_machine (GraphRestrictedBoltzmannMachine): The Boltzmann machine prior. Any
            object with a ``quasi_objective(s_data, s_model)`` method is accepted.
        spins (torch.Tensor): A tensor of spins of shape (batch_size, n_spins) or shape
            (batch_size, num_samples, n_spins) obtained from a stochastic function that
            maps the output of the encoder (logit representation) to a spin
            representation, e.g. :func:`gumbel_spins`.
        logits (torch.Tensor): A tensor of logits of shape (batch_size, n_spins). These
            logits are the raw output of the encoder.
        samples (torch.Tensor): A tensor of samples from the Boltzmann machine, of shape
            (m, n_spins) for any number m of samples.

    Raises:
        TypeError: If ``boltzmann_machine`` is a tensor, as when the prior is passed last.

    Returns:
        torch.Tensor: The computed pseudo KL divergence loss.
    """
    if isinstance(boltzmann_machine, torch.Tensor):
        raise TypeError(
            "The prior comes first: the arguments are (boltzmann_machine, spins, logits, "
            "samples), got a tensor as `boltzmann_machine`."
        )
    probabilities = torch.sigmoid(logits)
    # Entropy of the factorized encoder distribution of each data point is the *sum* of the
    # per-spin binary entropies; like the energy term below it is then averaged over the batch.
    entropy = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, probabilities, reduction="none"
    ).flatten(1).sum(-1).mean()
    cross_entropy = boltzmann_machine.quasi_objective(spins, samples)
    return cross_entropy - entropy


def gumbel_spins(logits: torch.Tensor, num_samples: int = 1, tau: float = 1 / 7) -> torch.Tensor:
    r"""Samples spins from the factorized distribution of encoder logits with the straight-through
    Gumbel-softmax estimator.

    Every logit :math:`\ell` defines a spin with :math:`P(s = +1) = \sigma(\ell)`. Spins are drawn
    with a hard two-class Gumbel-softmax over :math:`(\ell, 0)` at temperature ``tau`` (see
    :func:`torch.nn.functional.gumbel_softmax`): the forward pass yields exact spins and the
    backward pass uses the gradient of the softmax relaxation. This is the discretisation step
    of a discrete variational autoencoder with a Boltzmann machine prior (see
    ``examples/discrete_variational_autoencoder.py``); the default temperature
    is the one used in https://iopscience.iop.org/article/10.1088/2632-2153/aba220.

    Args:
        logits (torch.Tensor): Logits of shape (batch_size, l1, l2, ...).
        num_samples (int): Number of spin configurations drawn per row of logits. Defaults to 1.
        tau (float): Temperature of the Gumbel-softmax relaxation. Defaults to ``1/7``.

    Returns:
        torch.Tensor: Spins in ``{-1, +1}`` of shape (batch_size, num_samples, l1, l2, ...),
        differentiable with respect to ``logits``.
    """
    expanded = logits.unsqueeze(1).expand(-1, num_samples, *logits.shape[1:])
    two_class = torch.stack((expanded, torch.zeros_like(expanded)), dim=-1)
    one_hot = torch.nn.functional.gumbel_softmax(two_class, tau=tau, hard=True)
    # The first class indicates s = +1; the straight-through estimator can leave the indicator a
    # rounding error away from {0, 1}.
    return 2 * one_hot[..., 0] - 1


def straight_through_spins(x: torch.Tensor) -> torch.Tensor:
    r"""Rounds soft spins to spins with the straight-through estimator.

    The forward pass yields exact spins, :math:`+1` where ``x`` is non-negative and :math:`-1`
    elsewhere, and the backward pass treats the rounding as the identity, so the gradient with
    respect to ``x`` is the gradient with respect to the spins. This is the deterministic
    counterpart of :func:`gumbel_spins`: an encoder squashes its output into ``[-1, 1]``, for
    example with ``torch.tanh``, a clamp or ``torch.nn.functional.hardtanh``, and rounds it,
    ``straight_through_spins(torch.tanh(z))``; the squashing decides where the gradient vanishes.

    Args:
        x (torch.Tensor): Finite soft spins of any shape.

    Returns:
        torch.Tensor: Spins in ``{-1, +1}`` of the shape and dtype of ``x``, differentiable with
        respect to ``x``.
    """
    spins = torch.where(x >= 0, 1.0, -1.0).to(x.dtype)
    # x - x.detach() is exactly zero for finite x, so the forward value is exactly the spins
    return spins + (x - x.detach())


def leave_one_out(
    statistic: Callable[..., torch.Tensor], spins: torch.Tensor, *inputs: torch.Tensor
) -> torch.Tensor:
    """The values of a statistic of a set of samples on every set of all samples but one.

    Args:
        statistic (Callable): A statistic of a set of samples, see :func:`expectation`.
        spins (torch.Tensor): Samples of shape ``(..., M, N)``.
        *inputs (torch.Tensor): Further inputs of the statistic, passed on unchanged.

    Returns:
        torch.Tensor: A tensor of shape ``(..., M, D)`` whose entry ``m`` is the statistic of all
        samples other than sample ``m``. If ``statistic`` has a ``leave_one_out`` method, its
        result is returned; otherwise ``statistic`` is evaluated once per sample.
    """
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
    (:meth:`~dwave.plugins.torch.graph.GraphIndex.statistics`) and :math:`\bar d` is the mean of
    the :math:`d_m`, so that the weights sum to zero and the intractable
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
    ``sample_biases`` with a short ``schedule``, meet this only approximately, and so do
    persistent chains that are kept between calls while the biases change. Samples drawn at
    another inverse temperature :math:`\beta`, from :math:`\exp\{-\beta E_\theta\}`, give the
    gradient of the expectation under that distribution divided by :math:`\beta`; for a device
    with a temperature of its own, set the ``prefactor`` of its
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

    Args:
        graph (GraphIndex): The graph of the Ising models; a model, such as a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, to
            differentiate with respect to its own biases.
        spins (torch.Tensor): Samples of shape ``(*batch, M, n_nodes)`` drawn from the models at
            unit inverse temperature, ``M`` per model.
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
        TypeError: If biases are left out and the graph module holds none of its own, or
            ``statistic`` is not callable.
        ValueError: If the shapes are inconsistent, fewer than two samples per model are given
            (three for :class:`~dwave.plugins.torch.nn.SquaredMMD`, whose leave-one-out values
            need two remaining samples), or the statistic does not return one row per model.

    Returns:
        torch.Tensor: ``statistic(spins, *inputs)``, of shape ``(*batch, D)``.
    """
    if not callable(statistic):
        raise TypeError(
            "`statistic` should be a callable of the samples, got a "
            f"{type(statistic).__name__}: the arguments are (graph, spins, statistic, *inputs), "
            "and the biases are the keyword arguments `linear` and `quadratic`."
        )
    if linear is None:
        linear = graph._own("linear")
    if quadratic is None:
        quadratic = graph._own("quadratic")
    graph.validate_spins(spins, graph.validate_biases(linear, quadratic), values=False)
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
        others = leave_one_out(statistic, spins, *inputs)
        expected = (*batch_shape, n_samples, value.shape[-1])
        if tuple(others.shape) != expected:
            raise ValueError(
                f"The leave-one-out statistics must have shape {expected}, got "
                f"{tuple(others.shape)}."
            )
        weights = value.unsqueeze(-2) - others
        weights = weights - weights.mean(-2, keepdim=True)
    energy = graph.energy(spins, linear, quadratic)
    surrogate = -(weights * energy.unsqueeze(-1)).sum(-2)
    return value + surrogate - surrogate.detach()
