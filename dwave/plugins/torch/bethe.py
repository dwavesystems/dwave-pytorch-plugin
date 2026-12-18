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
r"""The Bethe inverse: the biases of an Ising model on a graph read off the means and the
covariances of spins, in closed form.

The *inverse Ising problem* asks for the biases of the Ising model whose distribution has given
means and covariances. Its exact answer, the maximum likelihood estimate, takes iteration with
samples of the model, and maximum pseudolikelihood
(:mod:`dwave.plugins.torch.pseudolikelihood`) takes iteration over the data. The Bethe inverse
(F. Ricci-Tersenghi, *The Bethe approximation for solving the inverse Ising problem: a
comparison with other inference methods*, J. Stat. Mech. P08015, 2012) iterates nothing. It
treats the two spins of every edge as neighbours on a tree, where the relation between moments
and biases is exact, and removes the dependence that reaches them through other spins with the
inverse of the covariance matrix:

1. The means :math:`m` and the covariance matrix :math:`C` of the spins, and the inverse of
   :math:`C`.
2. For every edge :math:`(i, j)`, with :math:`q` its entry of the inverse, the covariance
   :math:`c` the two spins would have as neighbours on a tree: there
   :math:`q = -c / (A - c^2)` with :math:`A = (1 - m_i^2)(1 - m_j^2)`, so
   :math:`c = -2 A q / (1 + \sqrt{1 + 4 A q^2})`.
3. The table of two spins with means :math:`m_i`, :math:`m_j` and covariance :math:`c`,
   :math:`P(s_i, s_j) = (1 + m_i s_i + m_j s_j + (c + m_i m_j) s_i s_j) / 4`, whose logarithm is
   a constant plus :math:`a_{ij} s_i + a_{ji} s_j + k_{ij} s_i s_j`. On a tree the distribution
   is the product of the tables of its edges over the tables of its single spins, so the
   quadratic bias of the edge is :math:`J_{ij} = -k_{ij}` and the linear bias of node :math:`i`
   is :math:`h_i = -\operatorname{atanh}(m_i) - \sum_j (a_{ij} - \operatorname{atanh}(m_i))`,
   the sum running over the neighbours of :math:`i`.

On the moments of a model whose graph is a tree the estimate is the model: its linear biases,
its quadratic biases on the edges of the tree and zero on every other edge of the graph that is
fitted, because the inverse covariance of a tree model vanishes between spins that share no
edge. With loops the estimate is an approximation, good while the dependence that the loops
carry is weak. On strongly dependent data it errs towards biases that are too strong where the
loops reinforce one another, as when every quadratic bias rewards agreement; where they compete,
as with quadratic biases of both signs, single biases come out too strong or too weak. It
serves as an estimate where the fits that iterate are too costly, as the initial biases of a
model that is then trained with a sampler, and, on the complete graph, as a score of which
pairs of spins interact. Maximum pseudolikelihood needs no such start: its objective is convex
and :func:`~dwave.plugins.torch.pseudolikelihood.fit_pseudolikelihood` takes none.

Two things can go wrong, and both are reported. For some edges step 2 gives a covariance that
no table of two spins with these means can have: the Bethe equation has no solution there,
which happens only with non-zero means and strong dependence. Such an edge is given the
strongest table that the smoothing allows and is flagged in :attr:`BetheFit.capped`: its bias is
a bound, not an estimate. And the inverse of a covariance matrix amplifies sampling noise: the
rows of the data must outnumber the nodes, clearly.

*Smoothing* acts on step 3: the table an edge is given is mixed with a share ``smoothing`` of
the table of two independent spins with the same means, which multiplies the covariance
:math:`c` by ``1 - smoothing``. It weakens every quadratic bias and creates none. A larger share
counters the method's habit of reading the biases too strong, and the
:func:`~dwave.plugins.torch.pseudolikelihood.negative_log_pseudolikelihood` of held-out
data under the estimate is a way to choose it.

Two functions share the estimate: :func:`fit_bethe` reads it off data, and
:func:`bethe_inverse` off given means and covariances, such as the exact moments of a model or
the moments of samples collected elsewhere. The setters of a model write the estimate into the
model: ``model.set_linear(fit.linear)`` and ``model.set_quadratic(fit.quadratic)``. Both
functions take one column per node of the graph, so a model with hidden units, whose data hold
its visible columns only, cannot be fitted. The estimate knows the graph only through its edges:
pairs of spins that are not edges are given no bias and do not enter the linear biases, so the
complete graph gives the estimate between all pairs. The model is written as everywhere in the
package,
:math:`E(s) = \sum_i h_i s_i + \sum_{(i, j)} J_{ij} s_i s_j` with
:math:`P(s) \propto \exp\{-E(s)\}`, so a negative quadratic bias rewards agreement; the
paper writes :math:`\exp\{+ \dots\}`, and its fields and couplings are minus these.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from dwave.plugins.torch import functional

if TYPE_CHECKING:
    from dwave.plugins.torch.graph import GraphIndex

__all__ = ["BetheFit", "bethe_inverse", "fit_bethe"]

# The largest disagreement tolerated when given moments are checked against each other, in
# units of the rounding error of the dtype they are given in, and at least this much
_MOMENT_TOLERANCE = 1e-8
# The smallest pivot of the Cholesky factor of a covariance matrix that counts as invertible: a
# spin whose pivot is smaller is, to that precision, a linear function of the spins before it
_PIVOT_FLOOR = 1e-6


@dataclass(frozen=True)
class BetheFit:
    """The estimate of :func:`fit_bethe` and :func:`bethe_inverse`.

    Attributes:
        linear (torch.Tensor): The estimated linear biases, shape ``(n_nodes,)``, in
            ``torch.float64`` on the graph's device.
        quadratic (torch.Tensor): The estimated quadratic biases of the edges, shape
            ``(n_edges,)``, in the order of the graph's edges.
        capped (torch.Tensor): Boolean tensor of shape ``(n_edges,)`` marking the edges for which
            the Bethe equation has no solution. Such an edge was given the strongest table of
            two spins that the smoothing allows: its quadratic bias is a bound, not an estimate.
        smoothing (float): The share of independence that was mixed into the table of every
            edge.
    """

    linear: torch.Tensor
    quadratic: torch.Tensor
    capped: torch.Tensor
    smoothing: float


def _check_smoothing(smoothing: float) -> float:
    smoothing = float(smoothing)
    if not 0.0 <= smoothing < 1.0:
        raise ValueError(f"smoothing must lie in [0, 1), got {smoothing}.")
    return smoothing


def _moments(graph: GraphIndex, spins: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The means and the covariance matrix of rows of spins, in float64 on the graph's device,
    from their column sums and their Gram matrix, which
    :func:`~dwave.plugins.torch.functional.column_sums_and_gram` accumulates 4096 rows at a time;
    the diagonal of the covariance matrix is ``1 - mean ** 2``."""
    total, gram = functional.column_sums_and_gram(spins, device=graph.edge_idx_i.device)
    mean = total / spins.shape[0]
    covariance = gram / spins.shape[0] - torch.outer(mean, mean)
    covariance.diagonal().copy_(1.0 - mean.square())
    return mean, covariance


def bethe_inverse(
    graph: GraphIndex,
    mean: torch.Tensor,
    covariance: torch.Tensor,
    *,
    smoothing: float = 0.0,
) -> BetheFit:
    r"""The Bethe inverse of given means and covariances of spins, on the edges of a graph.

    The estimate of the module docstring from moments rather than data: the exact moments of a
    model, or moments collected elsewhere. Everything is computed in ``torch.float64`` on the
    graph's device; backends without float64, such as Apple's MPS, are not supported.

    Args:
        graph (GraphIndex): The graph of the model, for example a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, whose biases
            are ignored. Its edges are the pairs of spins that are given a quadratic bias.
        mean (torch.Tensor): Means of the spins, of shape ``(n_nodes,)`` in the order of the
            graph's nodes, strictly inside ``(-1, 1)``.
        covariance (torch.Tensor): Their covariance matrix, of shape ``(n_nodes, n_nodes)``,
            symmetric with ``1 - mean ** 2`` on the diagonal, the variance of a spin.
        smoothing (float): Share in ``[0, 1)`` of the table of two independent spins that is
            mixed into the table of every edge. Defaults to 0, the exact inverse of the given
            moments. :func:`fit_bethe` defaults to ``None`` instead: it derives a share from the
            number of rows, which moments do not carry.

    Raises:
        TypeError: If ``mean`` or ``covariance`` is not a tensor.
        ValueError: If the moments do not have the shapes above, are not finite or are not the
            moments of spins, the covariance matrix has no inverse (a spin that is a function of
            the others, or moments of fewer rows than nodes), ``smoothing`` is out of
            range, or ``smoothing`` is 0 and the Bethe equation has no solution for some edge,
            whose quadratic bias would be infinite.

    Returns:
        BetheFit: The linear biases, the quadratic biases of the edges and the edges that were
        capped.
    """
    smoothing = _check_smoothing(smoothing)
    device, n = graph.edge_idx_i.device, graph.n_nodes
    for name, moments in (("mean", mean), ("covariance", covariance)):
        if not isinstance(moments, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(moments).__name__}.")
    if tuple(mean.shape) != (n,) or tuple(covariance.shape) != (n, n):
        raise ValueError(
            f"Expected means of shape ({n},) and covariances of shape ({n}, {n}), got "
            f"{tuple(mean.shape)} and {tuple(covariance.shape)}."
        )
    if not bool(mean.isfinite().all()) or not bool(covariance.isfinite().all()):
        raise ValueError("mean and covariance must be finite; they hold NaN or infinite entries.")
    # Moments given in single precision agree with each other to single precision only
    tolerance = max(
        [_MOMENT_TOLERANCE]
        + [100 * torch.finfo(m.dtype).eps for m in (mean, covariance) if m.is_floating_point()]
    )
    mean = mean.detach().to(device=device, dtype=torch.float64)
    covariance = covariance.detach().to(device=device, dtype=torch.float64)
    if not bool((mean.abs() < 1).all()):
        constant = [graph.nodes[k] for k in (~(mean.abs() < 1)).nonzero().flatten().tolist()]
        raise ValueError(
            f"Every mean must lie strictly inside (-1, 1); the spins of nodes {constant} are "
            "constant. Remove them from the data and the graph."
        )
    if not torch.allclose(covariance, covariance.mT, rtol=0, atol=tolerance):
        raise ValueError("The covariance matrix must be symmetric.")
    if float((covariance.diagonal() - (1 - mean.square())).abs().max()) > tolerance:
        raise ValueError(
            "The variance of a spin with mean m is 1 - m ** 2; the diagonal of the covariance "
            "matrix disagrees with the means."
        )
    if graph.n_edges == 0:
        # Independent spins: nothing reads the inverse of the covariance matrix
        empty = torch.zeros(0, dtype=torch.float64, device=device)
        return BetheFit(-torch.atanh(mean), empty, empty.bool(), smoothing)
    factor, info = torch.linalg.cholesky_ex(covariance)
    if int(info) != 0 or float(factor.diagonal().min()) < _PIVOT_FLOOR:
        raise ValueError(
            "The covariance matrix has no inverse: the Bethe inverse needs more rows than nodes, "
            "and no spin that is a function of the others."
        )
    precision = torch.cholesky_inverse(factor)

    i, j = graph.edge_idx_i, graph.edge_idx_j
    m_i, m_j = mean[i], mean[j]
    scale = (1 - m_i.square()) * (1 - m_j.square())
    entry = precision[i, j]
    # The covariance of two neighbours on a tree, given their entry of the inverse covariance
    direct = -2.0 * scale * entry / (1.0 + torch.sqrt(1.0 + 4.0 * scale * entry.square()))
    # A table of two spins with these means exists only for covariances between these bounds
    low = torch.maximum(-(1 + m_i) * (1 + m_j), -(1 - m_i) * (1 - m_j))
    high = torch.minimum((1 + m_i) * (1 - m_j), (1 - m_i) * (1 + m_j))
    capped = (direct <= low) | (direct >= high)
    # A share below the rounding of 1 smooths nothing
    if 1.0 - smoothing == 1.0 and bool(capped.any()):
        edges = [graph.edges[k] for k in capped.nonzero().flatten().tolist()]
        raise ValueError(
            f"The Bethe equation has no solution for the edges {edges[:5]}"
            f"{' ...' if len(edges) > 5 else ''}, whose quadratic biases would be infinite: set "
            "smoothing > 0 to bound them."
        )
    # Capped, then mixed with the share of two independent spins: no cell of a table stays empty
    direct = (1.0 - smoothing) * torch.minimum(torch.maximum(direct, low), high)

    # The four cells of the table of every edge (times four), and the coefficients of its log
    second = direct + m_i * m_j
    up_up, down_down = (1 + m_i + m_j + second).log(), (1 - m_i - m_j + second).log()
    up_down, down_up = (1 + m_i - m_j - second).log(), (1 - m_i + m_j - second).log()
    together = 0.25 * (up_up + down_down - up_down - down_up)
    own_i = 0.25 * (up_up + up_down - down_up - down_down)
    own_j = 0.25 * (up_up + down_up - up_down - down_down)
    # A tree's distribution is the product of its edge tables over its single-spin tables, each
    # counted once per neighbour but one
    lone = torch.atanh(mean)
    slope = lone.clone()
    slope.index_add_(0, i, own_i - lone[i])
    slope.index_add_(0, j, own_j - lone[j])
    return BetheFit(linear=-slope, quadratic=-together, capped=capped, smoothing=smoothing)


def fit_bethe(
    graph: GraphIndex, spins: torch.Tensor, *, smoothing: float | None = None
) -> BetheFit:
    """Fit the biases of an Ising model on a graph to data by the Bethe inverse.

    The means and the covariance matrix of the data are accumulated in one pass and handed to
    :func:`bethe_inverse` (see the module docstring for the estimate). Nothing is iterated and
    no sampler is involved; the cost is that pass and the inverse of one ``n_nodes`` by
    ``n_nodes`` matrix. Everything is computed in ``torch.float64`` on the graph's device, so
    backends without float64, such as Apple's MPS, are not supported. The fit is deterministic.

    Args:
        graph (GraphIndex): The graph of the model, for example a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine` whose biases
            are ignored; to write the estimate into such a model, call
            ``model.set_linear(fit.linear)`` and ``model.set_quadratic(fit.quadratic)``. Its
            edges are the pairs of spins that are given a quadratic bias; the complete graph
            gives the estimate between all pairs.
        spins (torch.Tensor): The data: ``±1`` configurations of shape
            ``(num_samples, n_nodes)``, one column per node in the order of the graph's nodes,
            more rows than nodes. They may have any floating dtype and live on any device: each
            chunk is converted to float64 on the graph's device, which is exact for ``±1``.
        smoothing (float, optional): Share in ``[0, 1)`` of the table of two independent spins
            that is mixed into the table of every edge. Defaults to ``None``,
            ``1 / (num_samples + 1)``: one further row of independent spins, which bounds every
            bias.

    Raises:
        TypeError: If ``spins`` is not a tensor.
        ValueError: If ``spins`` are not ``±1`` values of a floating dtype and of the shape
            above, the spin of some node is constant across the rows, or as
            :func:`bethe_inverse` raises.

    Returns:
        BetheFit: The linear biases, the quadratic biases of the edges and the edges that were
        capped.
    """
    graph.validate_spins(spins)
    if spins.ndim != 2:
        raise ValueError(
            "fit_bethe fits a single model: spins must have shape "
            f"(num_samples, {graph.n_nodes}), got {tuple(spins.shape)}."
        )
    if smoothing is None:
        smoothing = 1.0 / (spins.shape[0] + 1.0)
    mean, covariance = _moments(graph, spins)
    return bethe_inverse(graph, mean, covariance, smoothing=smoothing)
