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
"""Statistics of a set of samples, for the :class:`~dwave.plugins.torch.nn.Ising` layer.

A statistic is a :class:`torch.nn.Module` that maps a set of samples of shape ``(..., M, N)``, and
any further inputs, to values of shape ``(..., D)``, and is symmetric in the ``M`` samples. It may
provide ``leave_one_out(spins, *inputs)``, the values of the statistic on every set of all samples
but one, of shape ``(..., M, D)``; :func:`~dwave.plugins.torch.nn.functional.expectation` uses it
to attach an unbiased gradient of the statistic's expectation to its value, and evaluates the
statistic once per sample when it is absent.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from dwave.plugins.torch.kernels import squared_mmd, squared_mmd_leave_one_out, validate_alpha
from dwave.plugins.torch.spins import validate_soft_spins, validate_spins

__all__ = ["Mean", "SquaredMMD"]


class Mean(torch.nn.Module):
    r"""The sample mean of a per-sample transform,
    :math:`F(s_1, \dots, s_M) = \frac1M \sum_m g(s_m)`.

    With this statistic the :class:`~dwave.plugins.torch.nn.Ising` layer estimates the expectation
    :math:`\mathbb E[g(S)]` of the transform; with the identity transform, the default, it
    estimates the mean spins, and ``Mean(graph.sufficient_statistics)`` estimates the mean
    sufficient statistics of the Ising model on ``graph``. The leave-one-out values are closed
    form, so the gradient of the layer costs nothing beyond the transform; the resulting weights
    are the centred transforms divided by ``M - 1``, i.e. the gradient is minus the unbiased
    sample covariance of the transform with the sufficient statistics. It is an unbiased
    estimate of the gradient of
    :math:`\mathbb E[g(S)]`. A loss applied to the output is evaluated at the mean of ``M``
    samples and not at that expectation, so its gradient carries a bias of order ``1 / M`` (see
    :func:`~dwave.plugins.torch.nn.functional.expectation`).

    Args:
        transform (Callable, optional): Maps spins of shape ``(..., M, N)``, and any further inputs
            of the statistic, to values of shape ``(..., M, D)`` sample by sample. A
            :class:`torch.nn.Module` is registered as a submodule and its parameters receive
            gradients through the layer. If ``None``, the identity. Defaults to ``None``.

    Attributes:
        transform (Callable | None): The transform.
    """

    def __init__(self, transform: Callable[..., torch.Tensor] | None = None) -> None:
        super().__init__()
        self.transform = transform

    def per_sample(self, spins: torch.Tensor, *inputs: torch.Tensor) -> torch.Tensor:
        """The transform of every sample, shape ``(..., M, D)``.

        Args:
            spins (torch.Tensor): Samples of shape ``(..., M, N)``: a floating tensor of ``-1``
                and ``+1``.
            *inputs (torch.Tensor): Further inputs of the transform.

        Raises:
            TypeError: If ``spins`` is not a tensor.
            ValueError: If ``spins`` does not have a floating dtype and the shape
                ``(..., M, N)``, or holds a value other than ``-1`` and ``+1``.
        """
        validate_spins(spins, min_ndim=2)
        return spins if self.transform is None else self.transform(spins, *inputs)

    def forward(self, spins: torch.Tensor, *inputs: torch.Tensor) -> torch.Tensor:
        """The mean over the samples of the transform, shape ``(..., D)``; the arguments and
        the errors are those of :meth:`per_sample`."""
        return self.per_sample(spins, *inputs).mean(-2)

    def leave_one_out(self, spins: torch.Tensor, *inputs: torch.Tensor) -> torch.Tensor:
        """The mean over all samples but one, for every sample, shape ``(..., M, D)``; requires
        at least two samples per set, and is otherwise as :meth:`per_sample`."""
        values = self.per_sample(spins, *inputs)
        if values.shape[-2] < 2:
            raise ValueError(f"At least 2 samples are required, got {values.shape[-2]}.")
        return (values.sum(-2, keepdim=True) - values) / (values.shape[-2] - 1)


class SquaredMMD(torch.nn.Module):
    r"""The unbiased estimate of the squared maximum mean discrepancy between the samples and a
    reference sample, under every kernel of the battery.

    For samples :math:`s_1, \dots, s_M` and a reference sample :math:`z_1, \dots, z_R`,

    .. math::

        F(s; z) = \frac{1}{M(M-1)} \sum_{m \ne m'} k(s_m, s_{m'})
                - \frac{2}{MR} \sum_{m, r} k(s_m, z_r)
                + \frac{1}{R(R-1)} \sum_{r \ne r'} k(z_r, z_{r'}),

    the estimator of :func:`~dwave.plugins.torch.nn.functional.maximum_mean_discrepancy_loss`,
    which both compute with :func:`~dwave.plugins.torch.kernels.squared_mmd`. Here it serves
    batches of sample sets, for every kernel :math:`k` of the Hamming-isotropic
    battery of :mod:`dwave.plugins.torch.kernels`: the value has ``D = N + 1`` entries, entry 0
    the headline kernel (the Gaussian kernel :math:`e^{-d_H / \sqrt N}`, or the alpha row when
    kernel weights are held) and entry :math:`k = 1..N` the order-:math:`k` kernel. As a function
    of the samples each entry is a U-statistic of degree two with a fixed kernel, so the
    leave-one-out gradient of the :class:`~dwave.plugins.torch.nn.Ising` layer is unbiased for the
    gradient of its expectation, :math:`-2\,\mathrm{Cov}(w(S), T(S))` with the witness
    :math:`w(s) = \mathbb E_{s'}[k(s, s')] - \frac1R \sum_r k(s, z_r)` and the sufficient
    statistics :math:`T`. The reference sample receives its gradient through the kernel, which is
    evaluated at the real distance :math:`(N - \langle s, z \rangle) / 2` and is therefore smooth
    in a soft reference (an encoder's ``tanh`` output, or straight-through spins), so an encoder
    producing the reference and a Boltzmann machine producing the samples are trained by one
    loss, for example
    ``expectation(prior, samples, SquaredMMD(), reference)[..., 0].sum().backward()``.

    The leave-one-out values are closed form in the row means of the kernel matrices, so all
    of them together cost one more evaluation of the row means and not one evaluation of the
    statistic per sample (:func:`~dwave.plugins.torch.kernels.squared_mmd_leave_one_out`); the
    order kernels of all rows are summed in one sweep of
    :class:`~dwave.plugins.torch.kernels.KravchukSums`. The kernel weights are a buffer, so they
    move with :meth:`~torch.nn.Module.to` and are saved in :meth:`~torch.nn.Module.state_dict`.
    The computation runs in the wider of the dtypes of the samples and of the reference, so the
    ``torch.float32`` samples of a sampler meet a reference in ``torch.float64`` as they are, and
    the kernel weights are cast to that dtype and moved to the samples' device. The samples and
    the reference must be on one device.

    Args:
        alpha (torch.Tensor, optional): Kernel weights over orders ``1..N``, a 1-D tensor of
            finite nonnegative entries with at least one positive, for example the weights that
            :func:`~dwave.plugins.torch.evaluation.calibrate` returns. Defaults to ``None``,
            the Gaussian headline.

    Attributes:
        alpha (torch.Tensor | None): The kernel weights, a buffer, or ``None``.

    Raises:
        ValueError: If ``alpha`` is not a 1-D tensor of finite nonnegative entries with at least
            one positive.
    """

    alpha: torch.Tensor | None

    def __init__(self, alpha: torch.Tensor | None = None) -> None:
        super().__init__()
        if alpha is not None:
            validate_alpha(alpha)
            alpha = alpha.clone()
        self.register_buffer("alpha", alpha)

    def extra_repr(self) -> str:
        return "headline=gaussian" if self.alpha is None else f"alpha of {self.alpha.shape[0]} orders"

    def _check(self, spins: torch.Tensor, reference: torch.Tensor, min_samples: int) -> None:
        """Raise unless the samples and the reference sample go together.

        Args:
            spins (torch.Tensor): Samples of shape ``(..., M, N)``.
            reference (torch.Tensor): Reference sample of shape ``(..., R, N)`` or ``(R, N)``.
            min_samples (int): The least number of samples ``M`` that the caller requires.

        Raises:
            TypeError: If ``spins`` or ``reference`` is not a tensor.
            ValueError: If there are fewer than ``min_samples`` samples or fewer than two reference
                rows, the numbers of columns differ, the leading dimensions of the reference
                do not match those of the samples, an input is not finite soft spins of a
                floating dtype or holds only 0s and 1s (bits), or the kernel weights do not
                hold one weight per spin.
        """
        validate_soft_spins(spins, "spins", min_ndim=2)
        n_samples, n_nodes = spins.shape[-2:]
        validate_soft_spins(reference, "reference", dim=n_nodes, min_ndim=2)
        n_reference = reference.shape[-2]
        if n_samples < min_samples:
            raise ValueError(f"At least {min_samples} samples are required, got {n_samples}.")
        if n_reference < 2:
            raise ValueError(f"At least two reference rows are required, got {n_reference}.")
        if self.alpha is not None:
            validate_alpha(self.alpha, n_nodes)
        # One reference sample for every set of samples, or one per set
        batch_shape = spins.shape[:-2]
        try:
            matches = torch.broadcast_shapes(reference.shape[:-2], batch_shape) == batch_shape
        except RuntimeError:
            matches = False
        if not matches:
            batch = "".join(f"{size}, " for size in batch_shape)
            per_set = f" or ({batch}R, {n_nodes})" if batch else ""
            raise ValueError(
                f"reference must have shape (R, {n_nodes}){per_set} to go with spins of shape "
                f"{tuple(spins.shape)}, got {tuple(reference.shape)}."
            )

    def forward(self, spins: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """The squared maximum mean discrepancy estimates, shape ``(..., N + 1)``.

        Args:
            spins (torch.Tensor): Samples of shape ``(..., M, N)``, at least two per set: spins,
                or soft spins in ``[-1, 1]``, of a floating dtype.
            reference (torch.Tensor): Reference sample of shape ``(..., R, N)`` or ``(R, N)``, at
                least two rows: spins, or soft spins in ``[-1, 1]``, of a floating dtype.

        Raises:
            TypeError: If ``spins`` or ``reference`` is not a tensor.
            ValueError: If ``spins`` or ``reference`` is not a floating tensor of finite values
                in ``[-1, 1]`` or holds only 0s and 1s (bits, which map to spins as
                ``2 * bits - 1``); there are too few samples or reference rows; or the
                reference does not have the columns of the samples and leading dimensions
                that match theirs.

        Returns:
            torch.Tensor: The estimates, entry 0 the headline kernel and entry ``k`` the
            order-``k`` kernel.
        """
        self._check(spins, reference, min_samples=2)
        return squared_mmd(spins, reference, self.alpha)

    def leave_one_out(self, spins: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """The estimates on every set of all samples but one, shape ``(..., M, N + 1)``; requires
        at least three samples per set, and is otherwise as :meth:`forward`."""
        self._check(spins, reference, min_samples=3)
        return squared_mmd_leave_one_out(spins, reference, self.alpha)
