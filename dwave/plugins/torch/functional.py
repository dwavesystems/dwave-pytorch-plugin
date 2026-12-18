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
r"""Functions on tensors: the mathematics of Ising models, each formula written once.

Everything here follows the convention of the package: a spin is :math:`\pm 1`, the energy of
spins :math:`s` is :math:`E(s) = \sum_i h_i s_i + \sum_{i<j} J_{ij} s_i s_j`, and a model at
inverse temperature :math:`\beta` gives :math:`s` the probability
:math:`P(s) \propto e^{-\beta E(s)}`.

**These functions trust their inputs.** They check no value, shape or dtype, so that a loop can
call them on tensors it has checked once, as the samplers do on their own chains and the fits on
their data. Everything a user normally calls is one layer up: the models, layers, samplers and
fits check what they are handed (see :mod:`dwave.plugins.torch.spins`) and then call these
functions. Call them directly when you build a sampler or an estimator of your own, on tensors
that you know hold spins.

Couplings come in two forms. A *coupling matrix* is the symmetric matrix of shape
``(..., n, n)`` with zero diagonal that holds the bias of every edge at both of its positions,
as :meth:`GraphIndex.quadratic_matrix <dwave.plugins.torch.graph.GraphIndex.quadratic_matrix>`
builds it. *Edge biases* are the tensor of shape ``(..., n_edges)`` together with the two index
tensors of the edges' endpoints. Biases of a batch of models carry a dimension of size one where
the spins carry their sample dimension, so that they broadcast: ``linear`` of shape
``(*batch, 1, n)`` against spins of shape ``(*batch, M, n)``.
"""
from __future__ import annotations

from collections.abc import Iterable

import torch

__all__ = [
    "block_gibbs_sweep_",
    "column_sums_and_gram",
    "draw_spins",
    "effective_field",
    "energy",
    "excitation_energies",
    "free_energy",
    "log_two_cosh",
    "moments",
    "scattered_effective_field",
    "sufficient_statistics",
]

# The most products of spins along edges that `moments` holds at a time on its sparse route
_MOMENTS_CHUNK = 1 << 20


def log_two_cosh(x: torch.Tensor) -> torch.Tensor:
    r""":math:`\log(2 \cosh x)`, evaluated as :math:`|x| + \log(1 + e^{-2|x|})` so that a large
    :math:`|x|` does not overflow.

    Summing a spin :math:`s = \pm 1` out of :math:`e^{-x s}` gives :math:`2 \cosh x`, so this is
    the logarithm of the partition function of one spin in the field :math:`x`.
    """
    magnitude = x.abs()
    return magnitude + torch.log1p(torch.exp(-2.0 * magnitude))


def energy(
    spins: torch.Tensor,
    linear: torch.Tensor,
    quadratic_matrix: torch.Tensor | None = None,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    r"""Energies :math:`\sum_i h_i s_i + \sum_{i<j} J_{ij} s_i s_j` of spins.

    The energy is computed as :math:`\sum_i s_i \, (h_i + \tfrac{1}{2} \sum_j J_{ij} s_j)`: the
    coupling matrix holds every edge twice, hence the half.

    Args:
        spins (torch.Tensor): Spins of shape ``(..., n)``. Soft spins are evaluated by the
            same formula.
        linear (torch.Tensor): Linear biases, broadcasting against ``spins``.
        quadratic_matrix (torch.Tensor, optional): The coupling matrix, of shape ``(..., n, n)``.
            Defaults to ``None``, no couplings.
        dtype (torch.dtype, optional): The dtype in which the terms are summed over the spins,
            for example ``torch.float64`` where differences of energies must be resolved.
            Defaults to ``None``, the dtype of the terms.

    Returns:
        torch.Tensor: Energies of shape ``(...)``.
    """
    local = linear if quadratic_matrix is None else linear + 0.5 * (spins @ quadratic_matrix)
    terms = spins * local
    if dtype is not None:
        terms = terms.to(dtype)
    return terms.sum(-1)


def effective_field(
    spins: torch.Tensor,
    linear: torch.Tensor,
    quadratic_matrix: torch.Tensor,
    idx: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Effective fields :math:`h_k + \sum_l J_{kl} s_l` by a dense matrix product.

    The effective field of spin :math:`k` is the derivative of the energy with respect to
    :math:`s_k`. Given all other spins, :math:`s_k` is :math:`\pm 1` with probability
    :math:`\sigma(\mp 2 \beta h^{\text{eff}}_k)` at inverse temperature :math:`\beta`
    (see :func:`draw_spins`), and flipping it releases the energy
    :math:`2 s_k h^{\text{eff}}_k`.

    Args:
        spins (torch.Tensor): Spins of shape ``(..., n)``. A zero entry contributes nothing,
            which is how an unknown spin is left out.
        linear (torch.Tensor): Linear biases of the spins whose fields are returned,
            broadcasting against the result.
        quadratic_matrix (torch.Tensor): The coupling matrix, of shape ``(..., n, n)``, or a
            block of it of shape ``(..., n, m)`` with one row per given spin and one column per
            spin whose field is wanted, such as the couplings of the visible to the hidden
            units of a model.
        idx (torch.Tensor, optional): Indices of the spins whose fields are returned, as columns
            of ``quadratic_matrix`` and entries of ``linear``. Defaults to ``None``, all of them.

    Returns:
        torch.Tensor: Fields of shape ``(..., m)`` or ``(..., len(idx))``.
    """
    if idx is None:
        return linear + spins @ quadratic_matrix
    return linear[..., idx] + spins @ quadratic_matrix[..., :, idx]


def scattered_effective_field(
    spins: torch.Tensor,
    linear: torch.Tensor,
    quadratic: torch.Tensor,
    edge_idx_i: torch.Tensor,
    edge_idx_j: torch.Tensor,
    idx: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Effective fields :math:`h_k + \sum_l J_{kl} s_l` by two scatters over the edges.

    Every edge adds its bias times the spin at one endpoint to the field at the other, which
    touches every pair of a configuration and an edge once: the cheaper route on a large sparse
    graph, where :func:`effective_field` would multiply by a matrix that is mostly zero.

    Args:
        spins (torch.Tensor): Spins of shape ``(..., n)``; a zero entry contributes nothing.
        linear (torch.Tensor): Linear biases, broadcasting against ``spins``.
        quadratic (torch.Tensor): Edge biases of shape ``(n_edges,)``, or broadcasting against
            the spins at the edges' endpoints.
        edge_idx_i (torch.Tensor): Index of one endpoint of every edge, shape ``(n_edges,)``.
        edge_idx_j (torch.Tensor): Index of the other endpoint of every edge.
        idx (torch.Tensor, optional): Indices of the spins whose fields are returned; the fields
            of all spins are computed first. Defaults to ``None``, all of them.

    Returns:
        torch.Tensor: Fields of shape ``(..., n)`` or ``(..., len(idx))``.
    """
    fields = torch.zeros_like(spins)
    for one, other in ((edge_idx_i, edge_idx_j), (edge_idx_j, edge_idx_i)):
        fields = fields.index_add(-1, one, quadratic * spins[..., other])
    fields = fields + linear
    return fields if idx is None else fields[..., idx]


def excitation_energies(spins: torch.Tensor, fields: torch.Tensor) -> torch.Tensor:
    r"""Energies released by flipping single spins, :math:`\epsilon_k = 2 s_k h^{\text{eff}}_k`:
    the energy of the configuration minus its energy with spin :math:`k` flipped.

    The value is positive where the flip would lower the energy, that is, where the spin stands
    against its effective field, and negative where the flip would raise it. The conditional
    probability of the observed value of spin :math:`k` given the others is
    :math:`\sigma(-\beta \epsilon_k)`, which is what a pseudolikelihood multiplies.

    Args:
        spins (torch.Tensor): Spins, of the shape of ``fields``.
        fields (torch.Tensor): Their effective fields (see :func:`effective_field`).

    Returns:
        torch.Tensor: Excitation energies of the same shape.
    """
    return 2.0 * spins * fields


def sufficient_statistics(
    spins: torch.Tensor, edge_idx_i: torch.Tensor, edge_idx_j: torch.Tensor
) -> torch.Tensor:
    r"""Sufficient statistics of spins: the spins followed by their products along the edges,
    :math:`T(s) = (s_i)_{i} \,\Vert\, (s_i s_j)_{(i, j)}`.

    The energy is the inner product of :math:`T(s)` with the linear biases followed by the edge
    biases, so :math:`T` is the gradient of the energy with respect to the biases.

    Args:
        spins (torch.Tensor): Spins of shape ``(..., n)``.
        edge_idx_i (torch.Tensor): Index of one endpoint of every edge, shape ``(n_edges,)``.
        edge_idx_j (torch.Tensor): Index of the other endpoint of every edge.

    Returns:
        torch.Tensor: A tensor of shape ``(..., n + n_edges)``.
    """
    return torch.cat([spins, spins[..., edge_idx_i] * spins[..., edge_idx_j]], -1)


def column_sums_and_gram(
    spins: torch.Tensor,
    *,
    chunk: int = 4096,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Column sums :math:`\sum_r s_{ri}` and the Gram matrix :math:`\sum_r s_{ri} s_{rj}` of
    rows of spins, accumulated over chunks of rows.

    The two sums hold the first and second moments of the rows. Divided by the number of rows
    they are the mean spins and the mean products of all pairs of spins, from which come the
    covariances, the correlations and the table of signs of every pair. Sums of :math:`\pm 1`
    are whole numbers, which float64 holds exactly up to :math:`2^{53}`. In float64, the
    default, the result for spins therefore does not depend on the chunks, on the dtype of
    ``spins`` or on the device.

    The rows are converted to ``dtype`` and moved to ``device`` one chunk at a time. The spins
    may thus be many, in another floating dtype or on another device: only ``chunk`` rows of
    them are held in ``dtype`` at a time, beside the ``(n, n)`` result. Gradients reach the
    spins; autograd then keeps every chunk until the backward pass.

    Args:
        spins (torch.Tensor): Spins of shape ``(rows, n)``. Soft spins are summed by the same
            formulas, up to rounding that depends on the chunks.
        chunk (int): The number of rows that are converted and multiplied at a time, at least
            1. Defaults to 4096. That is twice the default chunk of the pseudolikelihood fits,
            whose chunks are backpropagated and hold up to one value per edge, where a chunk
            here holds one value per spin.
        dtype (torch.dtype): The dtype in which the sums are accumulated and returned. Defaults
            to ``torch.float64``.
        device (torch.device, optional): The device on which the sums are accumulated and
            returned. Defaults to ``None``, the device of ``spins``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The column sums, of shape ``(n,)``, and the Gram
        matrix ``spins.T @ spins``, of shape ``(n, n)``.
    """
    if device is None:
        device = spins.device
    num_rows = spins.shape[0]
    # A single chunk is the tensor itself, not a slice of it: nothing is copied, and gradients
    # reach the spins by the shortest path
    rows = spins if chunk >= num_rows else spins[:chunk]
    rows = rows.to(device=device, dtype=dtype, non_blocking=True)
    gram = rows.mT @ rows
    sums = rows.sum(0)
    for start in range(chunk, num_rows, chunk):
        rows = spins[start:start + chunk].to(device=device, dtype=dtype, non_blocking=True)
        sums += rows.sum(0)
        gram.addmm_(rows.mT, rows)
    return sums, gram


def moments(
    spins: torch.Tensor, edge_idx_i: torch.Tensor, edge_idx_j: torch.Tensor
) -> torch.Tensor:
    r"""Moments of spins: the mean of their sufficient statistics over all configurations, that
    is, the mean spins followed by the mean products along the edges.

    The moments are what maximum likelihood matches: the gradient of the negative log likelihood
    of a model is the difference between the moments of the data and those of the model. The
    result is ``sufficient_statistics(spins, edge_idx_i, edge_idx_j).mean(0)`` for spins of
    shape ``(rows, n)``, computed without holding the statistics of every configuration.

    The mean products come by the cheaper of two routes. On a dense graph they are read off the
    Gram matrix ``spins.T @ spins``, one matrix product of ``rows * n ** 2`` multiply-adds
    (:func:`column_sums_and_gram`, with all the rows as one chunk in their own dtype). On a
    sparse graph they are summed edge by edge, ``rows * n_edges`` multiplications in chunks of
    edges. The Gram matrix is taken when ``n <= 256`` or ``n ** 2 <= 100 * n_edges``. On the
    CPU where the two routes were timed, they cost the same at a ratio ``n ** 2 / n_edges`` of
    about 50 to 110 on one to four threads, and of up to several hundred on sixteen threads.

    Args:
        spins (torch.Tensor): Spins of shape ``(..., n)``; all leading dimensions are averaged
            over. Soft spins are averaged by the same formulas.
        edge_idx_i (torch.Tensor): Index of one endpoint of every edge, shape ``(n_edges,)``.
        edge_idx_j (torch.Tensor): Index of the other endpoint of every edge.

    Returns:
        torch.Tensor: A tensor of shape ``(n + n_edges,)``.
    """
    spins = spins.reshape(-1, spins.shape[-1])
    num_rows, n = spins.shape
    if n <= 256 or n * n <= 100 * edge_idx_i.numel():
        # All the rows as one chunk, in their own dtype: a single matrix product
        sums, gram = column_sums_and_gram(spins, chunk=max(num_rows, 1), dtype=spins.dtype)
        products = gram[edge_idx_i, edge_idx_j]
    else:
        # One contiguous row per spin: an edge then multiplies two rows
        by_spin = spins.T.contiguous()
        step = max(1, _MOMENTS_CHUNK // num_rows)
        chunks = zip(edge_idx_i.split(step), edge_idx_j.split(step))
        products = torch.cat([(by_spin[i] * by_spin[j]).sum(1) for i, j in chunks])
        sums = spins.sum(0)
    return torch.cat([sums, products]) / num_rows


def free_energy(
    energy: torch.Tensor, fields: torch.Tensor, beta: float | torch.Tensor = 1.0
) -> torch.Tensor:
    r"""Free energies of spins whose neighbours have been summed out,
    :math:`F_\beta(v) = \beta E(v) - \sum_k \log 2 \cosh(\beta h^{\text{eff}}_k(v))`.

    Split the spins into those that are kept, :math:`v`, and others, :math:`u`, no two of which
    are coupled. With :math:`E(v)` the energy of the kept spins among themselves and
    :math:`h^{\text{eff}}_k(v)` the effective field of :math:`u_k` given :math:`v`, the sum
    over :math:`u` is closed: :math:`\sum_u e^{-\beta E(v, u)} = e^{-F_\beta(v)}`. So the kept spins
    have probability proportional to :math:`e^{-F_\beta(v)}`, and at :math:`\beta = 1` the
    log likelihood of :math:`v` is :math:`-F_1(v)` minus the logarithm of the partition function.

    Args:
        energy (torch.Tensor): Energies of the kept spins among themselves (see :func:`energy`),
            of shape ``(...)``.
        fields (torch.Tensor): Effective fields of the summed-out spins given the kept ones, of
            shape ``(..., H)``; ``H`` may be zero.
        beta (float | torch.Tensor): Inverse temperatures, broadcasting against ``energy``.
            Defaults to 1.

    Returns:
        torch.Tensor: Free energies of shape ``(...)``, dimensionless (:math:`\beta` is included).
    """
    if not isinstance(beta, torch.Tensor):
        beta = torch.as_tensor(beta, dtype=energy.dtype, device=energy.device)
    return beta * energy - log_two_cosh(beta.unsqueeze(-1) * fields).sum(-1)


def draw_spins(
    fields: torch.Tensor,
    beta: float | torch.Tensor = 1.0,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Draw spins from their distribution given their effective fields: every spin is
    :math:`+1` with probability :math:`\sigma(-2 \beta h^{\text{eff}})`, independently.

    This is the Gibbs update of a set of spins no two of which are coupled: given the other
    spins, they are independent with these probabilities (see :func:`effective_field`).

    Args:
        fields (torch.Tensor): Effective fields, of any shape.
        beta (float | torch.Tensor): Inverse temperatures, broadcasting against ``fields``.
            Defaults to 1.
        generator (torch.Generator, optional): Random number generator on the device of
            ``fields``. Defaults to ``None``, the global generator.

    Returns:
        torch.Tensor: Spins of the shape and dtype of ``fields``, with entries ``-1`` and ``+1``.
    """
    probability = torch.sigmoid(-2.0 * beta * fields)
    return 2.0 * torch.bernoulli(probability, generator=generator) - 1.0


@torch.no_grad()
def block_gibbs_sweep_(
    spins: torch.Tensor,
    blocks: Iterable[torch.Tensor],
    linear: torch.Tensor,
    quadratic_matrix: torch.Tensor | None = None,
    beta: float | torch.Tensor = 1.0,
    *,
    tilt: torch.Tensor | None = None,
    fixed: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    r"""One block-Gibbs sweep, in place: every block of spins in turn is drawn anew given all the
    other spins.

    A *block* is a set of spins no two of which are coupled. Given the other spins, the spins of
    a block are independent, so a whole block is drawn at once from its effective fields
    (:func:`effective_field`, :func:`draw_spins`). Such a draw leaves the distribution

    .. math::

        P(s) \propto \exp\{-\beta E(s) - t \cdot s\}

    unchanged, and so does a sweep, which draws the blocks in the order given. The *tilt*
    :math:`t` is a field that the inverse temperature does not multiply: with
    :math:`t = (1 - \beta)\, b`, the distribution lies on the path from independent spins with
    the linear biases :math:`b`, at :math:`\beta = 0`, to the model, at :math:`\beta = 1`,
    which is the path of tempered sampling.

    This is the one sweep of the package. The block sampler calls it on its chains, with
    ``fixed`` for observed spins. Parallel tempering and annealed importance sampling call it on
    the spins that they retain, as the model that these spins are given the hidden units, with
    the tilt of their base model; parallel tempering sweeps all its replicas in one call. As in
    PyTorch, the trailing underscore says that the function writes into its argument. It runs
    without gradients: a draw has none.

    Args:
        spins (torch.Tensor): Spins of shape ``(..., n)``, updated in place. The leading
            dimensions are chains, the models of a batch, or the rungs of a ladder.
        blocks (Iterable[torch.Tensor]): Index tensors, one per block, in the order of the
            updates. No two spins of a block may be coupled. A spin that no block holds keeps
            its value.
        linear (torch.Tensor): Linear biases, broadcasting against ``spins``.
        quadratic_matrix (torch.Tensor, optional): The coupling matrix, of shape
            ``(..., n, n)``. Defaults to ``None``, no couplings: every spin is drawn from its
            linear bias and its tilt alone.
        beta (float | torch.Tensor): Inverse temperatures, broadcasting against ``spins``. For a
            ladder of ``K`` inverse temperatures in the leading dimension of spins of shape
            ``(K, M, n)``, pass them with shape ``(K, 1, 1)``. Defaults to 1.
        tilt (torch.Tensor, optional): A field on every spin that ``beta`` does not multiply,
            broadcasting against ``spins``. Defaults to ``None``, no tilt.
        fixed (torch.Tensor, optional): A boolean tensor, broadcasting against ``spins``, that
            is ``True`` where a spin is held at its value, as the observed spins of conditional
            sampling are. Defaults to ``None``: every spin of a block is drawn.
        generator (torch.Generator, optional): Random number generator on the device of
            ``spins``. Defaults to ``None``, the global generator.

    Returns:
        torch.Tensor: ``spins``, the tensor that was handed in.
    """
    for block in blocks:
        if quadratic_matrix is None:  # every chain draws for itself, hence the full shape
            fields = linear[..., block].expand(*spins.shape[:-1], -1)
        else:
            fields = effective_field(spins, linear, quadratic_matrix, idx=block)
        if tilt is None:
            drawn = draw_spins(fields, beta, generator=generator)
        else:
            drawn = draw_spins(beta * fields + tilt[..., block], generator=generator)
        if fixed is not None:
            drawn = torch.where(fixed[..., block], spins[..., block], drawn)
        spins[..., block] = drawn
    return spins
