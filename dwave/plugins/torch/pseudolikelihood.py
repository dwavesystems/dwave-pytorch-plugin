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
r"""Maximum pseudolikelihood estimation of Ising models on a graph.

The pseudolikelihood of a spin configuration under a model is the product, over the nodes, of
the conditional probability of each spin given all the others (J. Besag, *Statistical Analysis
of Non-Lattice Data*, The Statistician 24(3), 1975). Under the Ising model on a graph with
biases :math:`(h, J)`, :math:`P(s) \propto \exp\{-E(s)\}` with
:math:`E(s) = \sum_i h_i s_i + \sum_{(i, j)} J_{ij} s_i s_j`, the spin of node :math:`i` is
logistic in its effective field :math:`\theta_i(s) = h_i + \sum_j J_{ij} s_j`
(:meth:`~dwave.plugins.torch.graph.GraphIndex.effective_field`),
:math:`P(s_i \mid s_{-i}) = \sigma(-2 s_i \theta_i(s))`, so the negative log-pseudolikelihood
(NLPL) of a configuration is :math:`\sum_i \mathrm{softplus}(2 s_i \theta_i(s))`. Averaged over
the rows of the data, the NLPL is convex in the biases and involves neither the partition
function nor samples of the model, unlike the log likelihood, whose gradient needs equilibrium
samples. Its minimizer is a consistent estimator of the biases of a fully visible model, at some
loss of statistical efficiency relative to maximum likelihood.

Three functions share the objective. Each takes the graph of the models first and the spins
second; the biases are the keyword arguments ``linear`` and ``quadratic`` and default to the
graph module's own, so a :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`
is passed alone, ``negative_log_pseudolikelihood(model, spins)``.

* :func:`negative_log_pseudolikelihood` evaluates it under given biases, for a single model or
  a batch of models and differentiably in the biases, as a training loss or a diagnostic.
* :func:`fit_pseudolikelihood` minimizes it over all the biases of one model with L-BFGS in
  float64 and returns the estimate with diagnostics. The setters of a model write it into the
  model: ``model.set_linear(fit.linear)`` and ``model.set_quadratic(fit.quadratic)``.
* :func:`fit_inverse_temperature` holds the biases fixed and minimizes it over one number, the
  scale :math:`\beta` of the family :math:`P_\beta(s) \propto \exp\{-\beta E^*(s)\}`, where
  :math:`E^*` is the energy under the given biases. That scale is the inverse temperature at
  which the spins were sampled. The function uses Newton's method, fits a batch of models at
  once and returns a standard error.

The two fits compose. On samples drawn at inverse temperature :math:`\beta` under :math:`E^*`,
the joint fit recovers the biases of :math:`\beta E^*`, and the one-parameter fit against
:math:`E^*` recovers :math:`\beta`. Against the joint fit's own estimate it returns exactly 1,
the joint optimum being stationary along its own ray.

The functions take complete spin configurations, one column per node of the graph in the order
of its nodes, like every function of the package. They check them once per call against the
package's convention (:func:`~dwave.plugins.torch.spins.validate_spins`): a floating dtype and
entries of exactly ``-1`` or ``+1``. The pseudolikelihood of partially observed configurations,
which would marginalize the unobserved spins, is not implemented. The data of a
:class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine` with hidden units hold its
visible columns only, so the functions refuse them for their width: such a model cannot be
fitted here.

Two kinds of data leave the joint estimate undetermined. Degenerate data, a node whose spin is
constant across the rows or an edge whose endpoint product is, send it to infinity along that
coordinate, as logistic regression diverges on separable data: the pure fit refuses such data.
Strongly dependent data can do the same without a constant statistic, for example when the
rows are too few for the strength of the biases. The pure fit then returns an estimate that
depends on where the optimizer stopped. It looks for two signs of this, the fields
``predicted`` (a spin that its neighbours predict in every row) and ``max_abs_bias`` of the
result, and warns when it finds one. The signs are hints, not proofs: :func:`fit_pseudolikelihood`
describes a determined estimate that shows one and an undetermined estimate that shows neither.
The penalties ``l1`` and ``l2`` of :func:`fit_pseudolikelihood` bound the estimate for any data.

The effective fields come from :mod:`dwave.plugins.torch.functional`, by the dense product with
the :meth:`~dwave.plugins.torch.graph.GraphIndex.quadratic_matrix` of the biases or by two
scatters over the edges; the ``dense`` argument of every function chooses, by default whichever
is cheaper.
"""
from __future__ import annotations

import math
import numbers
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F

from dwave.plugins.torch import functional

if TYPE_CHECKING:
    from dwave.plugins.torch.graph import GraphIndex

__all__ = [
    "InverseTemperatureFit",
    "PseudolikelihoodFit",
    "fit_inverse_temperature",
    "fit_pseudolikelihood",
    "negative_log_pseudolikelihood",
]


# ---------------------------------------------------------------------- validation ----------------


# Evaluations of the objective that the joint fit allows per L-BFGS iteration, in total. torch's
# L-BFGS stops after ``max_eval`` evaluations, by default 1.25 per iteration, which ends fits
# before ``max_iter``. A line search of this objective takes one to three evaluations, and the
# longest we saw, at a kink of an ``l1`` penalty, took 59: the allowance is out of reach of a
# search that works, and it bounds one that does not
_EVALS_PER_ITERATION = 100


def _is_positive_int(value: object) -> bool:
    return isinstance(value, numbers.Integral) and value >= 1


def _validate_chunk(sample_chunk: int | None) -> None:
    if sample_chunk is not None and not _is_positive_int(sample_chunk):
        raise ValueError(f"sample_chunk must be a positive int or None, got {sample_chunk!r}.")


def _validate_max_iter(max_iter: int) -> None:
    if not _is_positive_int(max_iter):
        raise ValueError(f"max_iter must be a positive int, got {max_iter!r}.")


def _dense_is_cheaper(graph: GraphIndex, dtype: torch.dtype) -> bool:
    """Whether the dense product of the effective fields beats the scatters over the edges.

    The scatters touch every (configuration, edge) pair once and are bound by memory bandwidth,
    while the dense product does ``n_nodes ** 2`` multiply-adds per configuration at the matrix
    throughput of the device, so the product wins while ``n_nodes ** 2`` is within a multiple of
    the number of edges set by the ratio of the two rates. Measured on an NVIDIA RTX PRO 6000
    Blackwell GPU with chunks of 2048 configurations, the two paths take the same time at
    ``n_nodes ** 2 / n_edges`` of about 40 in float64, whose matrix rate is a 64th of the float32
    one on this class of device, and of about 1500 in float32, independently of the size between
    1024 and 8192 nodes and with or without the backward pass; graphs of up to 256 nodes always
    take the dense product, where both paths take well under a millisecond per chunk. A device
    with full-rate float64 arithmetic moves the float64 crossover up towards the float32 one.
    """
    crossover = 40 if dtype == torch.float64 else 1500
    return graph.n_nodes <= 256 or graph.n_nodes ** 2 <= crossover * graph.n_edges


def _couplings(
    graph: GraphIndex, linear: torch.Tensor, quadratic: torch.Tensor, dense: bool | None
) -> dict[str, torch.Tensor]:
    """The keyword argument carrying the couplings to :func:`_excitations`: the
    ``quadratic_matrix`` of the biases for the dense product or the per-edge biases for the
    scatters over the edges, as ``dense`` says or, when it is ``None``, whichever is cheaper."""
    if dense is None:
        dense = _dense_is_cheaper(graph, linear.dtype)
    if dense:
        return {"quadratic_matrix": graph.quadratic_matrix(quadratic)}
    return {"quadratic": quadratic}


def _with_row_dim(biases: torch.Tensor) -> torch.Tensor:
    """Biases of one model as they are; biases of a batch of models with a dimension of size one
    where the spins carry their rows, so that the two broadcast."""
    return biases if biases.ndim == 1 else biases.unsqueeze(-2)


def _excitations(
    graph: GraphIndex,
    spins: torch.Tensor,
    linear: torch.Tensor,
    *,
    quadratic: torch.Tensor | None = None,
    quadratic_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""Excitation energies :math:`\epsilon_i(s) = 2 s_i \theta_i(s)` of spins: the energy that
    flipping spin :math:`i` releases, positive where the spin is held against its effective
    field :math:`\theta_i`.

    Nothing is checked: the callers check the spins and the biases once, at their boundary, and
    evaluate chunks of them here. The fields and the excitation energies come from
    :mod:`dwave.plugins.torch.functional`, the fields by the dense product when
    ``quadratic_matrix`` is given and by the scatters over the edges otherwise.

    Args:
        graph (GraphIndex): The graph, whose edge indices the scatters use.
        spins (torch.Tensor): Spins of shape ``(*batch, M, n_nodes)``, in the dtype and on the
            device of the biases.
        linear (torch.Tensor): Linear biases of shape ``(*batch, n_nodes)``.
        quadratic (torch.Tensor, optional): Quadratic biases of shape ``(*batch, n_edges)``.
        quadratic_matrix (torch.Tensor, optional): Their coupling matrix, given in their place.

    Returns:
        torch.Tensor: The excitation energies, of the shape of ``spins``.
    """
    linear = _with_row_dim(linear)
    if quadratic_matrix is not None:
        fields = functional.effective_field(spins, linear, quadratic_matrix)
    else:
        fields = functional.scattered_effective_field(
            spins, linear, _with_row_dim(quadratic), graph.edge_idx_i, graph.edge_idx_j
        )
    return functional.excitation_energies(spins, fields)


# ---------------------------------------------------------------------- the objective -------------


def negative_log_pseudolikelihood(
    graph: GraphIndex,
    spins: torch.Tensor,
    *,
    linear: torch.Tensor | None = None,
    quadratic: torch.Tensor | None = None,
    reduction: Literal["mean", "sum", "none"] = "mean",
    dense: bool | None = None,
) -> torch.Tensor:
    r"""Negative log-pseudolikelihood of spins under Ising models on a graph.

    The negative log-pseudolikelihood of a configuration is the sum over the nodes of the
    negative log probability of each spin given all the others,
    :math:`\sum_i \mathrm{softplus}(2 s_i \theta_i(s))` with :math:`\theta` the effective
    fields (see the module docstring), in `nats <https://en.wikipedia.org/wiki/Nat_(unit)>`_ per
    configuration. It is differentiable in the biases, so it serves as a training loss, and it
    is a diagnostic of how well a model predicts each spin from the others. It is not a
    likelihood: each term is the log loss of one spin's conditional distribution, a proper score
    of the conditionals but not of the joint distribution, so values are not comparable across
    model classes and do not enter likelihood-based criteria; selecting models by it is a
    heuristic. The biases define one model or a batch of them, as in
    :meth:`~dwave.plugins.torch.graph.GraphIndex.energy`; the intermediates of one pass over
    all the rows are materialized at once, so pass a large number of rows in chunks.

    Args:
        graph (GraphIndex): The graph of the models; a model, such as a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, to score spins
            under its own biases.
        spins (torch.Tensor): ``±1`` configurations of shape ``(*batch, M, n_nodes)``, ``M`` per
            model, with one column per node in the order of the graph's nodes; or of any shape
            ``(..., M, n_nodes)`` for a single model. Spins of another floating dtype or on
            another device than ``linear`` are converted to its dtype and device, which is exact
            for ``±1``.
        linear (torch.Tensor, optional): Linear biases of shape ``(*batch, n_nodes)``, or
            ``(n_nodes,)`` for a single model. Defaults to ``None``, the graph module's own.
        quadratic (torch.Tensor, optional): Quadratic biases of the edges of shape
            ``(*batch, n_edges)``, or ``(n_edges,)``, in the order of the graph's edges and in
            the dtype of ``linear``. Defaults to ``None``, the graph module's own.
        reduction (str): ``"mean"`` (default) or ``"sum"`` over the ``M`` configurations of
            each model, or ``"none"`` for the value of every configuration.
        dense (bool, optional): Whether to evaluate the effective fields by the dense product
            with the :meth:`~dwave.plugins.torch.graph.GraphIndex.quadratic_matrix` of the biases
            (``True``) or by the scatters over the edges (``False``). Defaults to ``None``:
            whichever is cheaper by crossovers measured on a GPU, the dense product for graphs of
            up to 256 nodes and whenever ``n_nodes ** 2`` is at most 40 times the number of edges
            in float64 and 1500 times in other dtypes.

    Raises:
        TypeError: If biases are left out and the graph module holds none of its own, or the
            biases or ``spins`` are not tensors.
        ValueError: If the biases are not as
            :meth:`~dwave.plugins.torch.graph.GraphIndex.validate_biases` requires (one bias per
            node and per edge, batched alike, of one floating dtype, finite), ``spins`` are not
            ``±1`` values of a floating dtype and of the shape above, or ``reduction`` is not
            recognized.

    Returns:
        torch.Tensor: The values, of shape ``spins.shape[:-2]`` or, for ``"none"``,
        ``spins.shape[:-1]``, in the dtype of ``linear``.
    """
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f'reduction must be "mean", "sum" or "none", got {reduction!r}.')
    linear, quadratic = graph.resolve_biases(linear, quadratic)
    graph.validate_spins(spins, linear.shape[:-1])
    spins = spins.to(device=linear.device, dtype=linear.dtype)
    # The conditional probability of a spin is the sigmoid of minus its excitation energy, so
    # its negative log is the softplus of the excitation energy
    couplings = _couplings(graph, linear, quadratic, dense)
    excitations = _excitations(graph, spins, linear, **couplings)
    values = F.softplus(excitations).sum(-1)
    if reduction == "mean":
        return values.mean(-1)
    if reduction == "sum":
        return values.sum(-1)
    return values


# ---------------------------------------------------------------------- the joint fit -------------


@dataclass(frozen=True)
class PseudolikelihoodFit:
    r"""The estimate of :func:`fit_pseudolikelihood` and its diagnostics.

    Attributes:
        linear (torch.Tensor): The fitted linear biases, shape ``(n_nodes,)``, in
            ``torch.float64`` on the graph's device.
        quadratic (torch.Tensor): The fitted quadratic biases of the edges, shape ``(n_edges,)``.
        nlpl (float): The mean negative log-pseudolikelihood per configuration at the estimate,
            in nats, without the penalties.
        grad_inf_norm (float): The first-order optimality measure at the estimate, which is
            zero exactly at a minimizer. Without an ``l1`` penalty it is the infinity norm of
            the gradient of the minimized objective. With ``l1 > 0`` it is the infinity norm of
            the *proximal residual* :math:`b - S(b - \nabla f(b))`: :math:`b` holds the biases,
            :math:`f` is the NLPL plus the ``l2`` term, and the soft threshold :math:`S` moves
            every entry towards zero by ``l1``, stopping at zero. The residual is of the size
            of the error of the biases, and it equals the gradient where ``l1`` is zero.
        n_iterations (int): L-BFGS iterations performed; 0 if the origin already satisfied
            ``tolerance_grad``.
        n_function_evals (int): Evaluations of the objective and its gradient inside the
            optimizer; the line search evaluates more than once per iteration.
        converged (bool): Whether ``grad_inf_norm <= tolerance_grad``. ``False`` means that the
            iteration cap was reached, or that the line search could make no further progress:
            at the precision of the objective, which is where tolerances below about 1e-9 land,
            or at a kink of an ``l1`` penalty (see :func:`fit_pseudolikelihood`).
        max_abs_bias (float): The largest absolute value among the fitted biases. Frequencies
            of ``num_samples`` rows can show a bias of at most ``0.5 * log(num_samples)``: a
            larger one is an extrapolation.
        predicted (torch.Tensor): Boolean tensor of shape ``(n_nodes,)``, on the graph's device,
            marking the spins that their neighbours predict in every row: under the estimate,
            every row holds such a spin on the side that its effective field favours. No row
            then says how unlikely the other side is, so the spin's own rows push its biases to
            grow without bound. Only the rows of its neighbours, which share its quadratic
            biases, can hold them back. Often they do not, and the biases depend on where the
            optimizer stopped: a sign, not a proof, that the data leave them undetermined.
    """

    linear: torch.Tensor
    quadratic: torch.Tensor
    nlpl: float
    grad_inf_norm: float
    n_iterations: int
    n_function_evals: int
    converged: bool
    max_abs_bias: float
    predicted: torch.Tensor


def _raise_if_separable(graph: GraphIndex, spins: torch.Tensor, chunk: int) -> None:
    """Raise when the maximum pseudolikelihood estimate provably diverges along some bias.

    The spin of a node that is constant across the rows, or the product of the endpoint spins
    of an edge that is, sends the corresponding bias to infinity, as logistic regression diverges
    on linearly separable data. The check is exact: ``±1`` values are summed in float64, where
    the sums are integers, so a column is constant iff its sum is ``±num_samples``.
    """
    num_samples = spins.shape[0]
    device = graph.edge_idx_i.device
    node_sums = torch.zeros(graph.n_nodes, dtype=torch.float64, device=device)
    edge_sums = torch.zeros(graph.n_edges, dtype=torch.float64, device=device)
    for start in range(0, num_samples, chunk):
        s = spins[start:start + chunk].to(device=device, dtype=torch.float64)
        node_sums += s.sum(0)
        if graph.n_edges:
            edge_sums += (s[:, graph.edge_idx_i] * s[:, graph.edge_idx_j]).sum(0)
    constant_nodes = node_sums.abs() == num_samples
    constant_edges = edge_sums.abs() == num_samples
    if constant_nodes.any() or constant_edges.any():
        nodes = [graph.nodes[k] for k in constant_nodes.nonzero().flatten().tolist()]
        edges = [graph.edges[k] for k in constant_edges.nonzero().flatten().tolist()]
        raise ValueError(
            f"The data are degenerate: the spins of nodes {nodes} and the products of the "
            f"endpoint spins of edges {edges} are constant across all {num_samples} rows, so "
            "the maximum pseudolikelihood estimate diverges along those biases, as logistic "
            "regression does on separable data. Remove the constant statistics from the data "
            "and the graph (prune constant nodes, merge perfectly correlated pairs), or set l1 "
            "or l2 > 0 to bound the estimate."
        )


def fit_pseudolikelihood(
    graph: GraphIndex,
    spins: torch.Tensor,
    *,
    max_iter: int = 500,
    tolerance_grad: float = 1e-7,
    sample_chunk: int | None = 2048,
    l1: float = 0.0,
    l2: float = 0.0,
    dense: bool | None = None,
) -> PseudolikelihoodFit:
    r"""Fit the biases of an Ising model on a graph to data by maximum pseudolikelihood.

    Minimizes the mean negative log-pseudolikelihood of the data (see the module docstring)
    over the linear and quadratic biases. The objective is convex, so the optimizer starts from
    the origin, where the estimate is independent of any initialization, and runs a full-batch
    L-BFGS with a strong-Wolfe line search on float64 copies of the biases; backends without
    float64, such as Apple's MPS, are not supported. The data are processed in chunks of
    ``sample_chunk`` rows, each chunk backpropagated before the next, so the peak intermediate
    is ``sample_chunk`` times the number of edges (or, on the dense path, the number of nodes,
    plus the coupling matrix) rather than the size of all the data; the chunking is exact.
    The fit is deterministic.

    The fit ends when the gradient meets ``tolerance_grad``, after ``max_iter`` iterations, or
    when a line search can make no step at all, which happens at the precision of the
    objective. It never stops because the biases or the objective changed little, so
    ``converged`` is a first-order statement about the estimate.

    With ``l1`` or ``l2`` positive, the objective is the penalized
    :math:`\mathrm{NLPL} + l_1 (\|h\|_1 + \|J\|_1) + l_2 (\|h\|^2 + \|J\|^2)`, the maximum a
    posteriori estimate under a Laplace and a Gaussian prior, which is bounded for any data
    and, with ``l2 > 0``, strictly convex, so the estimate is unique. The penalties ride on the
    mean per-configuration NLPL, so ``l2 ~ 1 / num_samples`` is a fixed unit prior that washes
    out as rows are added.

    The ``l1`` penalty shrinks the biases and does not select among them: no bias is driven to
    exactly zero. The optimizer treats the penalty by a subgradient, which is not defined where
    a bias is zero, so near such a kink its line search stops making progress. The fit then
    ends at a proximal residual (see :attr:`PseudolikelihoodFit.grad_inf_norm`) that is often
    between 1e-4 and 1e-2 and grows with ``l1``, where the default ``tolerance_grad`` asks for
    1e-7. State the precision you need in ``tolerance_grad`` and read the residual in
    ``grad_inf_norm``: ``converged`` compares the two. A fit whose optimum is the origin never
    leaves it, the one case in which biases are exactly zero.

    Strongly dependent data can leave the estimate undetermined without being degenerate in
    the sense of the module docstring. The result carries two signs of this. ``predicted``
    marks the spins that their neighbours predict in every row. ``max_abs_bias`` is the largest
    absolute bias, to be held against ``0.5 * log(num_samples)``. The estimate of an isolated
    spin is half the log odds of its two sides, so it cannot exceed that bound: one row on the
    rarer side gives ``0.5 * log(num_samples - 1)``. The pure fit (``l1 == l2 == 0``) warns
    when a spin is predicted or the largest bias exceeds the bound. The estimate is the same
    with and without the warning. It then often depends on ``tolerance_grad`` and ``max_iter``
    more than on the data. More rows or an ``l2`` penalty remove the cause.

    The two signs are neither necessary nor sufficient. A spin that always takes the side of
    the majority of its neighbours is predicted, yet their rows can determine its biases, and
    the fit warns all the same. And the signs do not catch every undetermined estimate: a fit
    that does not warn is not thereby shown to be determined. Take three spins on a triangle
    that never all agree in the data. Their three quadratic biases grow together without
    bound, yet no spin is predicted: each one is free wherever its two neighbours disagree. The
    fit stops where its gradient meets ``tolerance_grad``. With the default it stopped at biases
    between 4.3 and 6.3 in our runs, whatever the number of rows, from 300 to 600,000. The bound
    grows with the rows. At 600,000 rows it is 6.65, and every such fit returned
    ``converged=True`` without a warning.
    When in doubt, fit again with a looser ``tolerance_grad``, such as ``1e-5``, and compare.
    An estimate that the data determine moves little, by 1.4e-5 on the data of the guide. An
    undetermined one moved by 1 or more in these runs.

    The fit returns no standard errors. For rows that are independent draws, the bootstrap
    gives them: draw ``num_samples`` rows with replacement, fit again, repeat, and take the
    standard deviation of each bias over the refits. The models guide shows the lines. We
    checked the recipe once, on the teacher of that guide: 16 spins, 40 biases, 20,000 rows.
    With 200 refits, the standard error of each bias was 0.87 to 1.17 times the spread of its
    estimate over 200 independent data sets, and 0.97 times on median. That scatter is what 200
    refits and 200 data sets leave. Groups of 20 refits, the number in the guide, gave 0.52 to
    1.59 times the spread: take more refits for a sharper standard error. The recipe needs an
    estimate that the data determine. On the rows of the guide's copy with quadratic biases
    five times as strong, all 20 refits warned, and the spread of a quadratic bias over them
    ran from 0.03 to 26: it showed where the optimizer stopped. A resample can also make a
    spin, or a product along an edge, constant, which the pure fit refuses. The same lines
    serve :func:`~dwave.plugins.torch.bethe.fit_bethe`: in the same check its standard errors
    were 0.86 to 1.13 times the spread.

    Args:
        graph (GraphIndex): The graph of the model, for example a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine` whose biases
            are ignored. To write the estimate into such a model, call
            ``model.set_linear(fit.linear)`` and ``model.set_quadratic(fit.quadratic)``.
        spins (torch.Tensor): The data: ``±1`` configurations of shape
            ``(num_samples, n_nodes)``, one column per node in the order of the graph's nodes,
            in any floating dtype and on any device. Each chunk is converted to float64 on the
            graph's device, which is exact for ``±1``.
        max_iter (int): Maximum L-BFGS iterations, at least 1. Defaults to 500. An iteration
            evaluates the objective in its line search, mostly one to three times. The fit
            allows 100 evaluations per iteration in total, in place of the 1.25 of torch's
            L-BFGS (its ``max_eval``), which end fits before ``max_iter``. A line search that
            works does not come near this allowance, so it does not end a fit: it only bounds
            a search that fails.
        tolerance_grad (float): Threshold on the first-order optimality measure, finite and
            positive. The optimizer stops when the infinity norm of the gradient, with ``l1`` of
            a subgradient, meets it, and ``converged`` says whether ``grad_inf_norm`` does.
            Defaults to 1e-7.
        sample_chunk (int, optional): Rows per chunk. Defaults to 2048; ``None`` processes
            all the rows at once.
        l1 (float): Strength of the Laplace (lasso) penalty, finite and not negative. Defaults
            to 0.
        l2 (float): Strength of the Gaussian (ridge) penalty, finite and not negative. Defaults
            to 0; the pure maximum pseudolikelihood estimate, which refuses degenerate data.
        dense (bool, optional): Whether to evaluate the effective fields by the dense product
            with the :meth:`~dwave.plugins.torch.graph.GraphIndex.quadratic_matrix` of the biases
            (``True``) or by the scatters over the edges (``False``). Defaults to ``None``:
            whichever is cheaper by crossovers measured on a GPU, the dense product for graphs of
            up to 256 nodes and whenever ``n_nodes ** 2`` is at most 40 times the number of edges
            in float64 and 1500 times in other dtypes.

    Raises:
        TypeError: If ``spins`` is not a tensor.
        ValueError: If ``spins`` are not ``±1`` values of a floating dtype and of the shape
            above, an option is invalid, a penalty is so large that the objective overflows
            float64, or, with ``l1 == l2 == 0`` only, the data are degenerate: the spin of some
            node, or the product of the endpoint spins of some edge, is constant across the
            rows, where the estimate diverges.

    Warns:
        RuntimeWarning: With ``l1 == l2 == 0`` only, if the estimate marks a spin as
            ``predicted`` or its ``max_abs_bias`` exceeds ``0.5 * log(num_samples)``. The
            message gives both numbers.

    Returns:
        PseudolikelihoodFit: The fitted biases, in ``torch.float64`` on the graph's device,
        with the NLPL, the optimality measure, iteration and evaluation counts, a convergence
        flag and the two diagnostics of strongly dependent data.
    """
    graph.validate_spins(spins)
    if spins.ndim != 2:
        raise ValueError(
            "fit_pseudolikelihood fits a single model: spins must have shape "
            f"(num_samples, {graph.n_nodes}), got {tuple(spins.shape)}."
        )
    _validate_chunk(sample_chunk)
    _validate_max_iter(max_iter)
    if not (0.0 < tolerance_grad < math.inf):
        raise ValueError(f"tolerance_grad must be a finite float > 0, got {tolerance_grad}.")
    for name, value in (("l1", l1), ("l2", l2)):
        if not (0.0 <= value < math.inf):
            raise ValueError(f"{name} must be a finite float >= 0, got {value}.")

    device, dtype = graph.edge_idx_i.device, torch.float64
    num_samples, n_edges = spins.shape[0], graph.n_edges
    chunk = num_samples if sample_chunk is None else sample_chunk
    if l1 == 0.0 and l2 == 0.0:
        # Only the pure estimate can diverge; a penalty bounds it for any data
        _raise_if_separable(graph, spins, chunk)

    linear = torch.zeros(graph.n_nodes, dtype=dtype, device=device, requires_grad=True)
    quadratic = torch.zeros(n_edges, dtype=dtype, device=device, requires_grad=n_edges > 0)
    biases = [linear, quadratic] if n_edges else [linear]
    optimizer = torch.optim.LBFGS(
        biases,
        max_iter=max_iter,
        max_eval=_EVALS_PER_ITERATION * max_iter,
        tolerance_grad=tolerance_grad,
        # Zero turns off torch's stops on a small change of the biases or of the objective,
        # which leave the gradient above the tolerance
        tolerance_change=0.0,
        line_search_fn="strong_wolfe",
    )
    last_nlpl = 0.0

    def require_finite(values: torch.Tensor) -> None:
        # torch's line search does not recover from an objective that is not finite: it goes on
        # to try biases that are not numbers, for as long as its allowance of evaluations lasts
        if not bool(values.isfinite().all()):
            raise ValueError(
                "The objective of the fit is not finite at biases that the line search tried. A "
                f"penalty that overflows float64 does this (l1={l1}, l2={l2}): use a smaller one."
            )

    def evaluate(lasso: float, opposed: torch.Tensor | None = None) -> torch.Tensor:
        """The objective at the current biases, with an ``l1`` penalty of strength ``lasso``;
        its gradient (a subgradient where a bias is zero) is left in their ``grad``. ``opposed``,
        if given, collects the spins that some row does not hold on the side its field favours."""
        # The objective is a mean over the rows, so the backward passes of the chunks
        # accumulate its exact gradient while each chunk's intermediates are freed before the next
        nonlocal last_nlpl
        optimizer.zero_grad()
        for bias in biases:
            require_finite(bias.detach())
        nlpl = torch.zeros((), dtype=dtype, device=device)
        for start in range(0, num_samples, chunk):
            s = spins[start:start + chunk].to(device=device, dtype=dtype)
            # Rebuilt per chunk: each chunk's backward pass frees the graph of the couplings
            couplings = _couplings(graph, linear, quadratic, dense)
            # p(s_i | rest) = exp(-s_i theta_i) / (exp(-theta_i) + exp(theta_i))
            #              = 1 / (1 + exp(eps_i)), eps_i = 2 s_i theta_i the excitation energy,
            # so -log p = softplus(eps_i)
            excitations = _excitations(graph, s, linear, **couplings)
            chunk_nlpl = F.softplus(excitations).sum() / num_samples
            chunk_nlpl.backward()
            nlpl += chunk_nlpl.detach()
            if opposed is not None:
                opposed |= (excitations.detach() >= 0).any(0)
        last_nlpl = float(nlpl)
        objective = nlpl
        if lasso or l2:
            penalty = torch.zeros((), dtype=dtype, device=device)
            for bias in biases:
                penalty = penalty + lasso * bias.abs().sum() + l2 * bias.square().sum()
            penalty.backward()
            objective = objective + penalty.detach()
        require_finite(objective)
        return objective

    optimizer.step(lambda: evaluate(l1))
    # Evaluated once more at the estimate, outside the step so that the optimizer's counters are
    # not inflated, and without the l1 penalty: the NLPL, the gradient of the smooth part of the
    # objective, and the spins that some row does not hold on the side their field favours
    opposed = torch.zeros(graph.n_nodes, dtype=torch.bool, device=device)
    evaluate(0.0, opposed)
    # First-order optimality: where l1 is zero the gradient vanishes at a minimizer. With an l1
    # penalty the proximal residual b - soft(b - grad, l1) of the biases b does, soft being the
    # soft threshold
    residuals = [bias.grad for bias in biases]
    if l1:
        steps = [bias.detach() - bias.grad for bias in biases]
        residuals = [
            bias.detach() - step.sign() * (step.abs() - l1).clamp(min=0.0)
            for bias, step in zip(biases, steps)
        ]
    grad_inf_norm = max(float(residual.abs().max()) for residual in residuals)
    max_abs_bias = max(float(bias.detach().abs().max()) for bias in biases)
    predicted = ~opposed
    if l1 == 0.0 and l2 == 0.0:
        resolvable = 0.5 * math.log(num_samples)
        if bool(predicted.any()) or max_abs_bias > resolvable:
            nodes = [graph.nodes[k] for k in predicted.nonzero().flatten().tolist()]
            named = f" (nodes {nodes[:5]}{' ...' if len(nodes) > 5 else ''})" if nodes else ""
            warnings.warn(
                "The data may not determine this estimate. Spins that their neighbours predict "
                f"in every one of the {num_samples} rows: {len(nodes)} of {graph.n_nodes}{named}. "
                f"Largest absolute bias: {max_abs_bias:.3g}, against a bound of "
                f"0.5 * log(num_samples) = {resolvable:.3g} on what the frequencies of the rows "
                "can show. A predicted spin, or a bias beyond the bound, often depends on "
                "tolerance_grad and max_iter more than on the data: fit again with "
                "tolerance_grad=1e-5 and compare. Give more rows, or bound the estimate with a "
                "penalty, for example l2=1/num_samples.",
                RuntimeWarning,
                stacklevel=2,
            )
    state = optimizer.state_dict()["state"].get(0, {})
    return PseudolikelihoodFit(
        linear=linear.detach(),
        quadratic=quadratic.detach(),
        nlpl=last_nlpl,
        grad_inf_norm=grad_inf_norm,
        n_iterations=int(state.get("n_iter", 0)),
        n_function_evals=int(state.get("func_evals", 0)),
        converged=grad_inf_norm <= tolerance_grad,
        max_abs_bias=max_abs_bias,
        predicted=predicted,
    )


# ---------------------------------------------------------------------- the inverse temperature ---


@dataclass(frozen=True)
class InverseTemperatureFit:
    """The estimate of :func:`fit_inverse_temperature`, its standard error and a flag, one entry
    per model.

    Attributes:
        beta (torch.Tensor): The maximum pseudolikelihood estimate of the inverse temperature,
            shape ``(*batch)`` in ``torch.float64``: the scale for which
            :math:`P(s) \\propto \\exp\\{-\\beta E^*(s)\\}` best explains the spins, :math:`E^*`
            being the energy under the given biases. ``inf`` when no spin of any row is excited
            against its effective field (every spin sits on the side that its field favours)
            and ``-inf`` when every spin is.
        standard_error (torch.Tensor): Sandwich (Godambe) standard error of ``beta``, treating
            the rows as independent draws; ``nan`` for an infinite estimate or a single row.
        converged (torch.Tensor): Whether the estimate met ``tolerance`` (an exact infinite
            limit counts as converged), as a boolean tensor. It holds one flag per model of the
            batch, where :attr:`PseudolikelihoodFit.converged` is a ``bool``: that fit takes a
            single model. ``False`` means that ``max_iter`` ran out, or that the curvature of
            the objective was zero or not finite in float64, where Newton's method can take no
            step: biases so small or so large that their squares underflow or overflow. Do not
            use such an estimate.
    """

    beta: torch.Tensor
    standard_error: torch.Tensor
    converged: torch.Tensor


def _excitation_energies(
    graph: GraphIndex,
    linear: torch.Tensor,
    quadratic: torch.Tensor,
    spins: torch.Tensor,
    chunk: int,
    dense: bool | None,
) -> torch.Tensor:
    """The excitation energies (:func:`_excitations`) of spins that the caller has checked,
    evaluated without autograd in float64, in ``chunk``-row chunks; the result has the shape
    of ``spins``, on the device of the biases.
    """
    device, dtype = linear.device, torch.float64
    linear, quadratic = linear.detach().to(dtype), quadratic.detach().to(dtype)
    couplings = _couplings(graph, linear, quadratic, dense)
    energies = torch.empty(spins.shape, dtype=dtype, device=device)
    with torch.no_grad():
        for start in range(0, spins.shape[-2], chunk):
            s = spins[..., start:start + chunk, :].to(device=device, dtype=dtype)
            energies[..., start:start + chunk, :] = _excitations(graph, s, linear, **couplings)
    return energies


def fit_inverse_temperature(
    graph: GraphIndex,
    spins: torch.Tensor,
    *,
    linear: torch.Tensor | None = None,
    quadratic: torch.Tensor | None = None,
    max_iter: int = 100,
    tolerance: float = 1e-10,
    sample_chunk: int | None = 2048,
    dense: bool | None = None,
) -> InverseTemperatureFit:
    r"""Estimate the inverse temperature at which spins were sampled from Ising models on a
    graph, by maximum pseudolikelihood.

    The biases are held fixed: they define the energy :math:`E^*` of each model. The single
    scale :math:`\beta` of the family :math:`P_\beta(s) \propto \exp\{-\beta E^*(s)\}`, the
    inverse temperature, is fitted by maximum pseudolikelihood: the mean negative
    log-pseudolikelihood of the :math:`M` rows of spins, restricted to that family,

    .. math::

        \mathrm{NLPL}(\beta) = \frac{1}{M} \sum_{s} \sum_i
        \mathrm{softplus}(\beta\, \epsilon_i(s)), \qquad
        \epsilon_i(s) = E^*(s) - E^*(s^{(i)}) = 2 s_i \theta_i(s),

    is minimized over :math:`\beta`. The :math:`\epsilon_i(s)` are the single-spin excitation
    energies under :math:`E^*`, positive where flipping spin :math:`i` would lower the energy
    (the spin is excited against its effective field :math:`\theta_i`) and negative where the
    spin is relaxed. The NLPL is a sum of softplus terms of a linear function of :math:`\beta`,
    hence convex, strictly so once any :math:`\epsilon_i(s)` is nonzero, so the estimate is
    unique and needs no initialization. This is the estimator of Raymond, Yarkoni and
    Andriyash, `Global Warming: Temperature Estimation in Annealers
    <https://doi.org/10.3389/fict.2016.00023>`_, a logistic regression of every spin on its own
    effective field with one shared slope. Its reciprocal is the temperature that
    :func:`dwave.system.temperatures.maximum_pseudolikelihood_temperature` returns. Here it is
    computed in PyTorch on the device of the biases, for a batch of models at once and with a
    standard error.

    If the spins are Boltzmann samples of :math:`E^*` at some inverse temperature, the estimate
    is consistent for it. If they are not, such as the reads of a quantum annealer or a Markov
    chain that has not equilibrated, :math:`\beta` measures the rate of single-spin excitations
    relative to :math:`E^*`, an *effective* inverse temperature, which is the quantity that
    decides how a model trained on such samples is to be rescaled before it is programmed: its
    reciprocal is the ``prefactor`` of a :class:`~dwave.plugins.torch.samplers.DimodSampler`. An
    effective inverse temperature, even of 1, does not show that the spins follow the
    distribution of the model. A negative estimate says that the spins are anti-aligned with
    their fields, usually a sign convention error upstream.

    The excitation energies do not depend on :math:`\beta`, so one pass over the rows builds
    them, one float64 tensor of the shape of ``spins`` plus ``sample_chunk``-bounded
    intermediates, and every later step is an elementwise pass over that tensor; backends
    without float64, such as Apple's MPS, are not supported. The derivative
    :math:`\mathrm{NLPL}'(\beta) = \frac{1}{M} \sum \epsilon\, \sigma(\beta \epsilon)` is
    increasing in :math:`\beta`, and Newton's method with the analytic curvature finds its zero
    from :math:`\beta = 0`, where the first step is the moment estimate
    :math:`-2 \sum \epsilon / \sum \epsilon^2`. Each term :math:`\epsilon\, \sigma(\beta
    \epsilon)` has a second derivative in :math:`\beta` of the sign of :math:`-\beta`, so the
    derivative is convex on :math:`\beta < 0` and concave on :math:`\beta > 0`, and Newton
    started at that inflection point approaches the zero monotonically from one side, never
    overshooting, with quadratic convergence near it; no bracket is needed. The iteration of a
    model stops once its Newton step is at most ``tolerance * (1 / rms + |beta|)``, with ``rms``
    the root mean square of the excitation energies of its rows. The term ``1 / rms`` is the
    unit in which :math:`\beta` is measured, so the rule does not depend on the unit of the
    energies: biases multiplied by a factor give the estimate divided by that factor.

    The iteration is written out rather than delegated to SciPy's ``root_scalar``, which solves
    one scalar equation at a time on the CPU: here all the models of a batch are solved at once
    by a few elementwise passes on the device of the biases, the monotone convergence from zero
    needs no bracketing or safeguards, and no SciPy dependency is needed; the agreement with the
    SciPy-based estimator of dwave-system is tested to ten decimal places.

    The derivative crosses zero only if some :math:`\epsilon_i(s)` is positive and some
    negative. Rows without any excitation, every spin relaxed given its neighbours, as a
    repeated configuration of lowest energy, put the minimizer at :math:`\beta = +\infty`, and
    rows without any relaxed spin at :math:`-\infty`. These limits are returned as the exact
    estimate, converged and with a ``nan`` standard error: they are the complete, physically
    meaningful answer, and calibration loops must handle them, because excitations are rare in
    the reads of an annealer at a large inverse temperature. Rows on which :math:`E^*` has no
    effective field anywhere (:math:`\epsilon \equiv 0`, as when every bias is zero) leave
    :math:`\beta` unidentifiable and raise :class:`ValueError`.

    The pseudolikelihood is a composite likelihood, so the sampling variance of the estimate
    takes the sandwich form :math:`\mathrm{Var}(u) / (M\, \mathrm{NLPL}''(\beta)^2)` with
    :math:`u_s = \sum_i \epsilon_i(s)\, \sigma(\beta \epsilon_i(s))` the score of each
    configuration, of mean zero at the estimate, and :math:`\mathrm{NLPL}''` the mean curvature:
    the Godambe information of the estimating equation (V. P. Godambe, *An Optimum Property of
    Regular Maximum Likelihood Estimation*, Ann. Math. Stat. 31, 1960), the standard variance of
    composite likelihood estimates (C. Varin, N. Reid and D. Firth, *An Overview of Composite
    Likelihood Methods*, Statistica Sinica 21, 2011). For a true likelihood under a correct model
    the score variance equals the curvature and the form reduces to the inverse Fisher
    information; the conditional scores of the spins of one configuration break that identity
    by their cross-terms, so the two factors are kept apart. The form treats the rows as
    independent draws; for an autocorrelated Markov chain, thin the chain or scale by its
    effective sample size.

    Args:
        graph (GraphIndex): The graph of the models; a model, such as a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, to estimate
            the inverse temperature of spins sampled from its own biases.
        spins (torch.Tensor): ``±1`` configurations of shape ``(*batch, M, n_nodes)``, ``M`` per
            model, with one column per node in the order of the graph's nodes; or of any shape
            ``(..., M, n_nodes)`` for a single model, one estimate per leading index, such as
            one per submission to a sampler. They may have any floating dtype and live on any
            device: each chunk is converted to float64 on the device of the biases, which is
            exact for ``±1``.
        linear (torch.Tensor, optional): Linear biases of shape ``(*batch, n_nodes)``, or
            ``(n_nodes,)`` for a single model. Defaults to ``None``, the graph module's own.
        quadratic (torch.Tensor, optional): Quadratic biases of the edges of shape
            ``(*batch, n_edges)``, or ``(n_edges,)``, in the order of the graph's edges and in
            the dtype of ``linear``. Defaults to ``None``, the graph module's own.
        max_iter (int): Maximum Newton updates, at least 1. Defaults to 100.
        tolerance (float): Stopping tolerance on the Newton step, relative to
            ``1 / rms + |beta|`` as above, finite and positive. Defaults to 1e-10.
        sample_chunk (int, optional): Rows per chunk while building the excitation energies and
            evaluating the derivatives. Defaults to 2048; ``None`` processes all the rows at
            once.
        dense (bool, optional): Whether to evaluate the effective fields by the dense product
            with the :meth:`~dwave.plugins.torch.graph.GraphIndex.quadratic_matrix` of the biases
            (``True``) or by the scatters over the edges (``False``). Defaults to ``None``:
            whichever is cheaper by crossovers measured on a GPU, the dense product for graphs of
            up to 256 nodes and whenever ``n_nodes ** 2`` is at most 40 times the number of edges
            in float64 and 1500 times in other dtypes.

    Raises:
        TypeError: If biases are left out and the graph module holds none of its own, or the
            biases or ``spins`` are not tensors.
        ValueError: If the biases are not as
            :meth:`~dwave.plugins.torch.graph.GraphIndex.validate_biases` requires (one bias per
            node and per edge, batched alike, of one floating dtype, finite), ``spins`` are not
            ``±1`` values of a floating dtype and of the shape above, an option is invalid, or
            the effective fields of some model vanish on every one of its rows, so that its
            inverse temperature is unidentifiable.

    Returns:
        InverseTemperatureFit: The estimates, their standard errors and convergence flags, of
        shape ``spins.shape[:-2]``, in ``torch.float64`` on the device of the biases.
    """
    linear, quadratic = graph.resolve_biases(linear, quadratic)
    graph.validate_spins(spins, linear.shape[:-1])
    _validate_chunk(sample_chunk)
    _validate_max_iter(max_iter)
    if not (0.0 < tolerance < math.inf):
        raise ValueError(f"tolerance must be a finite float > 0, got {tolerance}.")

    num_samples = spins.shape[-2]
    chunk = num_samples if sample_chunk is None else sample_chunk
    energies = _excitation_energies(graph, linear, quadratic, spins, chunk, dense)
    batch_shape, device = energies.shape[:-2], energies.device

    num_excited = (energies > 0).sum((-2, -1))
    num_relaxed = (energies < 0).sum((-2, -1))
    unidentifiable = (num_excited == 0) & (num_relaxed == 0)
    if unidentifiable.any():
        raise ValueError(
            "The effective fields vanish on every row of the spins of model(s) "
            f"{unidentifiable.nonzero().tolist()} (every single-spin excitation energy is zero, "
            "as when every bias is zero), so the pseudolikelihood does not depend on beta and "
            "the inverse temperature is unidentifiable."
        )
    finite = (num_excited > 0) & (num_relaxed > 0)
    # The unit of beta is one over the unit of the energies: one over their root mean square
    # is the scale against which a Newton step counts as small
    norm = torch.linalg.vector_norm(energies, dim=(-2, -1))
    unit = math.sqrt(num_samples * energies.shape[-1]) / norm

    def derivatives(beta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``NLPL'(beta)`` and ``NLPL''(beta)`` of every model, and the scores of the
        configurations, whose means are the first derivatives."""
        gradient = torch.zeros(batch_shape, dtype=torch.float64, device=device)
        curvature = torch.zeros(batch_shape, dtype=torch.float64, device=device)
        scores = torch.empty((*batch_shape, num_samples), dtype=torch.float64, device=device)
        scale = beta.unsqueeze(-1).unsqueeze(-1)
        for start in range(0, num_samples, chunk):
            eps = energies[..., start:start + chunk, :]
            z = scale * eps
            sigmoid = torch.sigmoid(z)
            chunk_scores = (eps * sigmoid).sum(-1)
            scores[..., start:start + chunk] = chunk_scores
            gradient += chunk_scores.sum(-1)
            # sigmoid(z) * sigmoid(-z) is the logistic variance, accurate where 1 - sigmoid(z)
            # would cancel
            curvature += (eps.square() * sigmoid * torch.sigmoid(-z)).sum((-2, -1))
        return gradient / num_samples, curvature / num_samples, scores

    # Newton's method from zero on the models with a finite estimate; the others are held at zero
    # while the iteration runs and receive their limits afterwards
    beta = torch.zeros(batch_shape, dtype=torch.float64, device=device)
    converged = ~finite
    active = finite.clone()
    for _ in range(max_iter):
        gradient, curvature, _ = derivatives(beta)
        # No Newton step exists without a positive, finite curvature: it vanishes where the
        # sigmoids saturate or the squared energies underflow, and it is infinite or NaN where
        # they overflow. Such a model cannot be advanced and stays unconverged
        stuck = active & ~((curvature > 0) & curvature.isfinite())
        active &= ~stuck
        step = torch.where(active, gradient / curvature.clamp_min(torch.finfo(torch.float64).tiny), 0.0)
        beta = beta - step
        done = active & (step.abs() <= tolerance * (unit + beta.abs()))
        converged |= done
        active &= ~done
        if not active.any():
            break

    _, curvature, scores = derivatives(beta)
    if num_samples < 2:
        standard_error = torch.full(batch_shape, math.nan, dtype=torch.float64, device=device)
    else:
        standard_error = (scores.var(-1, correction=1) / num_samples).sqrt() / curvature
    limits = torch.where(num_excited == 0, math.inf, -math.inf)
    return InverseTemperatureFit(
        beta=torch.where(finite, beta, limits),
        standard_error=torch.where(finite, standard_error, math.nan),
        converged=converged,
    )
