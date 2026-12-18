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
"""Integer indexing of graphs and evaluation of Ising energies given biases: the base of the
models, layers and samplers."""
from __future__ import annotations

from typing import Hashable, Iterable

import torch

from dwave.plugins.torch import functional
from dwave.plugins.torch.spins import validate_soft_spins, validate_spins

__all__ = ["GraphIndex"]


class GraphIndex(torch.nn.Module):
    """Integer indexing of the nodes and edges of a simple graph.

    Nodes are indexed by their position in ``nodes`` and edges by their position in ``edges``.
    Quadratic biases are given *per edge*, as tensors of shape ``(..., n_edges)`` in the order of
    :attr:`edges`. Where a dense matrix product is the efficient computation, as in :meth:`energy`
    and :meth:`effective_field` given a :meth:`quadratic_matrix`, the coupling matrix is built on
    the fly and discarded afterwards, so the per-edge biases are the only representation that is
    stored, optimized and exchanged; given per-edge biases, :meth:`effective_field` scatters over
    the edges instead, which is cheaper on large sparse graphs. The index tensors are
    non-persistent buffers: they move with :meth:`~torch.nn.Module.to` but, being derived from
    ``nodes`` and ``edges``, are not saved in :meth:`~torch.nn.Module.state_dict`. The state of
    a bare graph is therefore empty, and a subclass saves what it adds: the Boltzmann machine
    its biases and the record of its graph. Modules defined on a graph, such as
    :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine` and
    :class:`~dwave.plugins.torch.nn.Ising`, subclass it.

    Args:
        nodes (Iterable[Hashable]): Nodes of the graph.
        edges (Iterable[tuple[Hashable, Hashable]]): Edges of the graph.

    Raises:
        TypeError: If a node or an edge endpoint is not hashable.
        ValueError: If ``nodes`` contains duplicates, an edge references an unknown node, an
            edge is a self-loop, or an edge is duplicated (in either orientation).

    The module also evaluates the Ising :meth:`energy`, :meth:`effective_field` and
    :meth:`excitation_energies` of spins, for a single model or a batch of models on the graph,
    and their :meth:`sufficient_statistics` and :meth:`moments`. It checks biases and spins
    against the graph with :meth:`validate_biases` and :meth:`validate_spins`. Everywhere in the
    package the biases are the arguments ``linear`` and ``quadratic``, which the methods that
    take spins accept by keyword only. Biases that are left out are the module's own (see
    :meth:`resolve_biases`): a module that holds ``linear`` and ``quadratic`` tensors, as the
    Boltzmann machine holds its parameters, is a model, and ``model.energy(spins)`` reads like
    ``graph.energy(spins, linear=linear, quadratic=quadratic)``. A module without biases of its
    own, such as this class or an :class:`~dwave.plugins.torch.nn.Ising` layer, raises
    :class:`TypeError` when they are left out.

    Every method that takes spins checks them before it computes, by the convention of
    :mod:`dwave.plugins.torch.spins`: a floating tensor whose entries are ``-1`` or ``+1``, with
    one column per node. Bits, integers and another number of columns raise
    :class:`ValueError`. The formulas themselves are the functions of
    :mod:`dwave.plugins.torch.functional`, which check nothing: a loop that has checked its
    tensors once calls those.

    Attributes:
        nodes (tuple[Hashable, ...]): The nodes, in index order.
        edges (tuple[tuple[Hashable, Hashable], ...]): The edges, in the orientation given.
        node_to_idx (dict[Hashable, int]): Mapping from node to index. It is derived from
            ``nodes`` and should not be modified.
        edge_to_idx (dict[tuple[Hashable, Hashable], int]): Mapping from an edge, in either
            orientation, to its index in :attr:`edges`. It is derived from ``edges`` and should
            not be modified.
        edge_idx_i (torch.Tensor): Smaller node index of each edge, shape ``(n_edges,)``.
        edge_idx_j (torch.Tensor): Larger node index of each edge, shape ``(n_edges,)``.
    """

    def __init__(
        self, nodes: Iterable[Hashable], edges: Iterable[tuple[Hashable, Hashable]]
    ) -> None:
        super().__init__()
        self.nodes = tuple(nodes)
        self.edges = tuple(tuple(edge) for edge in edges)
        try:
            self.node_to_idx = {node: idx for idx, node in enumerate(self.nodes)}
        except TypeError:
            raise TypeError("Nodes must be hashable.") from None
        if len(self.node_to_idx) != self.n_nodes:
            raise ValueError("`nodes` contains duplicate entries.")
        try:
            # Reshaped to two columns, which the tensor of an edgeless graph would lack
            endpoints = torch.tensor(
                [[self.node_to_idx[u], self.node_to_idx[v]] for u, v in self.edges],
                dtype=torch.long,
            ).reshape(-1, 2)
        except TypeError:
            raise TypeError("Edge endpoints must be hashable.") from None
        except KeyError as err:
            # The lookup is an implementation detail: `from None` keeps the KeyError out of
            # the traceback
            raise ValueError(f"Edge endpoint {err.args[0]!r} is not a node.") from None

        loops = endpoints[:, 0] == endpoints[:, 1]
        if loops.any():
            raise ValueError(
                f"Self-loops are not allowed. Edges with self-loops: "
                f"{[self.edges[k] for k in loops.nonzero().flatten().tolist()]}"
            )
        # Both orientations of every edge are keys
        self.edge_to_idx = {
            edge: k for k, (u, v) in enumerate(self.edges) for edge in ((u, v), (v, u))
        }
        # Twice the number of edges, as both orientations are keys, unless an edge is repeated
        if len(self.edge_to_idx) != 2 * self.n_edges:
            raise ValueError("Duplicate edges are not allowed.")

        self.register_buffer("edge_idx_i", endpoints.min(1).values, persistent=False)
        self.register_buffer("edge_idx_j", endpoints.max(1).values, persistent=False)

    def extra_repr(self) -> str:
        """The numbers of nodes and edges, shown in the representation of the module."""
        return f"n_nodes={self.n_nodes}, n_edges={self.n_edges}"

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return len(self.nodes)

    @property
    def n_edges(self) -> int:
        """Number of edges."""
        return len(self.edges)

    def degrees(self) -> torch.Tensor:
        """Degree of every node, shape ``(n_nodes,)``."""
        return torch.bincount(
            torch.cat([self.edge_idx_i, self.edge_idx_j]), minlength=self.n_nodes
        )

    # ------------------------------------------------------------------ biases -------------------

    def resolve_biases(
        self, linear: torch.Tensor | None = None, quadratic: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The biases of a call: those given, with the module's own in place of each one left
        out.

        Every function of the package that takes ``linear`` and ``quadratic`` resolves them
        here. A module that holds biases, such as a Boltzmann machine, is therefore a model
        wherever a graph with explicit biases is accepted, whatever its class.

        Args:
            linear (torch.Tensor, optional): Linear biases of shape ``(*batch, n_nodes)``.
                Defaults to ``None``, the module's own.
            quadratic (torch.Tensor, optional): Quadratic biases of the edges, of shape
                ``(*batch, n_edges)`` and in the order of :attr:`edges`. Defaults to ``None``,
                the module's own.

        Raises:
            TypeError: If a bias is left out and the module holds none of its own, or a bias is
                not a tensor.
            ValueError: If the two biases are not as :meth:`validate_biases` requires.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The linear and the quadratic biases, checked with
            :meth:`validate_biases`.
        """
        resolved = []
        for name, biases in (("linear", linear), ("quadratic", quadratic)):
            if biases is None:
                biases = getattr(self, name, None)
                if not isinstance(biases, torch.Tensor):
                    raise TypeError(
                        f"{type(self).__name__} holds no {name} biases of its own: pass `{name}`."
                    )
            resolved.append(biases)
        linear, quadratic = resolved
        self.validate_biases(linear, quadratic)
        return linear, quadratic

    # ------------------------------------------------------------------ coupling matrices --------

    def quadratic_matrix(self, quadratic: torch.Tensor | None = None) -> torch.Tensor:
        """The symmetric coupling matrix of per-edge quadratic biases, holding the bias of every
        edge at both of its positions, so that row ``k`` holds the couplings of node ``k`` to
        every other node.

        This is the single place where a dense matrix is made from the per-edge biases; callers
        build it right before a matrix product and let it go afterwards.
        :meth:`quadratic_from_matrix` is its inverse.

        Args:
            quadratic (torch.Tensor, optional): Quadratic biases of the edges, of shape
                ``(..., n_edges)`` and in the order of :attr:`edges`. Defaults to ``None``, the
                module's own, which :meth:`resolve_biases` checks together with its linear
                biases.

        Raises:
            TypeError: If ``quadratic`` is left out and the module holds no biases of its own.
            ValueError: If the trailing dimension of ``quadratic`` is not the number of edges,
                or ``quadratic`` is left out and the module's own biases are not as
                :meth:`validate_biases` requires.

        Returns:
            torch.Tensor: A symmetric tensor of shape ``(..., n_nodes, n_nodes)`` with zero
            diagonal.
        """
        if quadratic is None:
            _, quadratic = self.resolve_biases()
        if quadratic.ndim < 1 or quadratic.shape[-1] != self.n_edges:
            raise ValueError(
                f"Expected {self.n_edges} edge biases, got shape {tuple(quadratic.shape)}."
            )
        matrix = quadratic.new_zeros(*quadratic.shape[:-1], self.n_nodes, self.n_nodes)
        matrix[..., self.edge_idx_i, self.edge_idx_j] = quadratic
        matrix[..., self.edge_idx_j, self.edge_idx_i] = quadratic
        return matrix

    def quadratic_from_matrix(self, matrix: torch.Tensor) -> torch.Tensor:
        """The per-edge quadratic biases held by coupling matrices: the inverse of
        :meth:`quadratic_matrix`.

        The bias of the edge between nodes ``i < j`` (by index) is read at ``matrix[..., i, j]``,
        the upper triangle, so a symmetric matrix that holds every coupling at both of its
        positions and an upper-triangular matrix that holds it once give the same biases. Entries
        of pairs that are not edges of the graph are not read: a matrix of couplings between all
        pairs, such as an estimate that knows no graph, is restricted to the graph.

        Args:
            matrix (torch.Tensor): Couplings of shape ``(..., n_nodes, n_nodes)``, indexed in the
                order of :attr:`nodes`.

        Raises:
            ValueError: If the trailing dimensions of ``matrix`` are not the number of nodes.

        Returns:
            torch.Tensor: Quadratic biases of shape ``(..., n_edges)``, in the order of
            :attr:`edges`.
        """
        if matrix.ndim < 2 or tuple(matrix.shape[-2:]) != (self.n_nodes, self.n_nodes):
            raise ValueError(
                f"Expected couplings of shape (..., {self.n_nodes}, {self.n_nodes}), got "
                f"{tuple(matrix.shape)}."
            )
        return matrix[..., self.edge_idx_i, self.edge_idx_j]

    # ------------------------------------------------------------------ Ising energies -----------

    def sufficient_statistics(self, spins: torch.Tensor) -> torch.Tensor:
        r"""Sufficient statistics of spins: the spins followed by their products along the edges,
        :math:`T(s) = (s_i)_{i \in V} \,\Vert\, (s_i s_j)_{(i, j) \in E}`, for every
        configuration.

        The energy of ``spins`` is ``sufficient_statistics(spins) @ torch.cat([linear,
        quadratic])``, so ``T`` is the gradient of the energy with respect to the concatenated
        biases, and the covariances of ``T`` with a statistic of samples are the gradients of
        its expectation (see :func:`~dwave.plugins.torch.nn.functional.expectation`). The mean
        of ``T`` over the configurations is :meth:`moments`, which never holds the statistics
        of every configuration at once.

        Args:
            spins (torch.Tensor): Spins of shape ``(..., n_nodes)``: a floating tensor of ``-1``
                and ``+1``.

        Raises:
            TypeError: If ``spins`` is not a tensor.
            ValueError: If ``spins`` does not have a floating dtype or one column per node, or
                holds a value other than ``-1`` and ``+1``.

        Returns:
            torch.Tensor: A tensor of shape ``(..., n_nodes + n_edges)``, in the dtype of
            ``spins``.
        """
        validate_spins(spins, dim=self.n_nodes)
        return functional.sufficient_statistics(spins, self.edge_idx_i, self.edge_idx_j)

    def moments(self, spins: torch.Tensor) -> torch.Tensor:
        """Moments of spins: the mean of their :meth:`sufficient_statistics` over all
        configurations, that is, the mean spins followed by the mean products along the edges.

        The moments are what maximum likelihood matches. The mean energy of the configurations
        is ``moments(spins) @ torch.cat([linear, quadratic])``, and the gradient of the negative
        log likelihood of data is the moments of the data minus those of the model. Comparing
        the moments of data with those of samples therefore shows how far training has come;
        the entries from ``n_nodes`` on are those of the edges.

        :func:`dwave.plugins.torch.functional.moments` computes them, from the Gram matrix of
        the spins or over the edges, whichever is cheaper for the graph.

        Args:
            spins (torch.Tensor): Spins of shape ``(..., n_nodes)``: a floating tensor. All
                leading dimensions are averaged over. Entries may be expectations of spins
                rather than spins, so any value from ``-1`` to ``+1`` is accepted, except that a
                tensor of only 0s and 1s is refused as bits.

        Raises:
            TypeError: If ``spins`` is not a tensor.
            ValueError: If ``spins`` does not have a floating dtype or one column per node,
                holds no configuration, holds a value outside ``[-1, 1]`` or one that is not
                finite, or holds only 0s and 1s.

        Returns:
            torch.Tensor: A tensor of shape ``(n_nodes + n_edges,)``, in the dtype of ``spins``:
            the mean spins in the order of :attr:`nodes`, then the mean products in the order of
            :attr:`edges`.
        """
        validate_soft_spins(spins, dim=self.n_nodes)
        if spins.numel() == 0:
            raise ValueError(
                "spins must hold at least one configuration to average over, got shape "
                f"{tuple(spins.shape)}."
            )
        return functional.moments(spins, self.edge_idx_i, self.edge_idx_j)

    def energy(
        self,
        spins: torch.Tensor,
        *,
        linear: torch.Tensor | None = None,
        quadratic: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Energies :math:`\sum_i h_i s_i + \sum_{(i, j)} J_{ij} s_i s_j` of spins.

        The biases define one Ising model or a batch of them. Unbatched biases, of shapes
        ``(n_nodes,)`` and ``(n_edges,)``, apply to spins of any shape ``(..., n_nodes)``. Batched
        biases, of shapes ``(*batch, n_nodes)`` and ``(*batch, n_edges)``, define one model per
        batch element and apply to spins of shape ``(*batch, M, n_nodes)``, i.e. ``M``
        configurations per model, or ``(*batch, n_nodes)``, one configuration per model. The
        coupling matrices are built on the fly with :meth:`quadratic_matrix`.

        Args:
            spins (torch.Tensor): Spins: a floating tensor of ``-1`` and ``+1`` with one column
                per node. Spins of another floating dtype than the biases are converted to the
                dtype of the biases, which is exact for these two values.
            linear (torch.Tensor, optional): Linear biases. Defaults to ``None``, the module's
                own.
            quadratic (torch.Tensor, optional): Quadratic biases of the edges, in the order of
                :attr:`edges`. Defaults to ``None``, the module's own.

        Raises:
            TypeError: If biases are left out and the module holds none of its own, or ``spins``
                or the biases are not tensors.
            ValueError: If the biases are not as :meth:`validate_biases` requires, or ``spins``
                does not have a floating dtype, one column per node and the batch dimensions of
                the biases, or holds a value other than ``-1`` and ``+1``.

        Returns:
            torch.Tensor: Energies of shape ``spins.shape[:-1]``, in the dtype of the biases.
        """
        linear, quadratic = self.resolve_biases(linear, quadratic)
        spins, squeeze = self._check_spins(spins, linear)
        energy = functional.energy(spins, _per_model(linear), self.quadratic_matrix(quadratic))
        return energy.squeeze(-1) if squeeze else energy

    def effective_field(
        self,
        spins: torch.Tensor,
        *,
        linear: torch.Tensor | None = None,
        quadratic: torch.Tensor | None = None,
        idx: torch.Tensor | None = None,
        quadratic_matrix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Effective fields :math:`h_k + \sum_{l} J_{kl} s_l` acting on nodes.

        The effective field of node :math:`k` is the derivative of the energy with respect to
        :math:`s_k`; the conditional distribution of :math:`s_k` given all other spins is
        :math:`P(s_k = \pm 1) = \sigma(\mp 2 h^{\text{eff}}_k)`. Entries of ``spins`` that are
        ``torch.nan`` denote unknown spins and contribute nothing to the fields, which makes the
        method suitable both for block-Gibbs sampling (all spins known) and for conditioning
        hidden units on visible units (hidden entries ``torch.nan``). Biases are batched as in
        :meth:`energy`.

        The method checks its arguments at every call. A loop that evaluates the fields many
        times, such as the block updates of a sampler, checks its spins once and then calls
        :func:`dwave.plugins.torch.functional.effective_field` or
        :func:`~dwave.plugins.torch.functional.scattered_effective_field`, the two functions
        that compute the fields here as well.

        Args:
            spins (torch.Tensor): Spins of shape ``(..., n_nodes)``: a floating tensor of ``-1``
                and ``+1``, in which ``torch.nan`` marks unknown spins. Spins of another
                floating dtype than the biases are converted to the dtype of the biases, which
                is exact for these values.
            linear (torch.Tensor, optional): Linear biases. Defaults to ``None``, the module's
                own.
            quadratic (torch.Tensor, optional): Quadratic biases of the edges, in the order of
                :attr:`edges`, evaluated by two scatters over the edges, which touch every
                (configuration, edge) pair once. Defaults to ``None``: unless
                ``quadratic_matrix`` is given, the module's own, evaluated by the dense product.
            idx (torch.Tensor, optional): Indices of the nodes whose fields are returned. If
                ``None``, the fields of all nodes are returned. Defaults to ``None``.
            quadratic_matrix (torch.Tensor, optional): The :meth:`quadratic_matrix` of the
                biases, given in place of ``quadratic`` and evaluated by the dense product, which
                costs ``n_nodes ** 2`` multiply-adds per configuration and is the cheaper path on
                all but large sparse graphs. Its shape and dtype are checked and its entries are
                not: it is trusted to be symmetric with a zero diagonal, as
                :meth:`quadratic_matrix` builds it. Defaults to ``None``.

        Raises:
            TypeError: If biases are left out and the module holds none of its own, or ``spins``
                or the biases are not tensors.
            ValueError: If both ``quadratic`` and ``quadratic_matrix`` are given; the biases are
                not as :meth:`validate_biases` requires, e.g. a batch of ``linear`` biases with
                the module's single set of quadratic biases; ``quadratic_matrix`` does not have
                shape ``(..., n_nodes, n_nodes)`` in the dtype of ``linear``; or ``spins`` does
                not have a floating dtype, one column per node and the batch dimensions of the
                biases, or holds a value other than ``-1``, ``+1`` and ``torch.nan``, an infinite
                one included.

        Returns:
            torch.Tensor: Effective fields of shape ``(..., n_nodes)`` or ``(..., len(idx))``,
            in the dtype of the biases.
        """
        if quadratic_matrix is not None:
            if quadratic is not None:
                raise ValueError("Give either `quadratic` or `quadratic_matrix`, not both.")
            if linear is None:
                linear, _ = self.resolve_biases()
            self._check_matrix(linear, quadratic_matrix)
        else:
            # The module's own quadratic biases take the dense product, given ones the scatters
            dense = quadratic is None
            linear, quadratic = self.resolve_biases(linear, quadratic)
            if dense:
                quadratic_matrix = self.quadratic_matrix(quadratic)

        spins, squeeze = self._check_spins(spins, linear, unknown=True)
        spins = torch.nan_to_num(spins, nan=0.0)  # unknown spins contribute nothing
        linear = _per_model(linear)
        if quadratic_matrix is not None:
            fields = functional.effective_field(spins, linear, quadratic_matrix, idx)
        else:
            fields = functional.scattered_effective_field(
                spins, linear, _per_model(quadratic), self.edge_idx_i, self.edge_idx_j, idx
            )
        return fields.squeeze(-2) if squeeze else fields

    def excitation_energies(
        self,
        spins: torch.Tensor,
        *,
        linear: torch.Tensor | None = None,
        quadratic: torch.Tensor | None = None,
        idx: torch.Tensor | None = None,
        quadratic_matrix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Energies released by flipping single spins,
        :math:`\epsilon_k(s) = E(s) - E(s^{(k)}) = 2 s_k h^{\text{eff}}_k(s)`, :math:`s^{(k)}`
        being :math:`s` with spin :math:`k` flipped: positive where the flip would lower the
        energy, i.e. the spin is excited against its effective field, and negative where the spin
        is relaxed.

        The arguments are those of :meth:`effective_field`, which checks them, and the energies
        have the shape and the dtype of its result; the energy of an unknown spin
        (``torch.nan``) is ``torch.nan``.
        :func:`dwave.plugins.torch.functional.excitation_energies` computes the energies from
        the fields.
        """
        fields = self.effective_field(
            spins,
            linear=linear,
            quadratic=quadratic,
            idx=idx,
            quadratic_matrix=quadratic_matrix,
        )
        spins = spins if idx is None else spins[..., idx]
        return functional.excitation_energies(spins.to(fields.dtype), fields)

    # ------------------------------------------------------------------ validation ---------------

    def validate_biases(self, linear: torch.Tensor, quadratic: torch.Tensor) -> torch.Size:
        """Check that biases define one model or a batch of models on the graph.

        Args:
            linear (torch.Tensor): Linear biases of shape ``(*batch, n_nodes)``.
            quadratic (torch.Tensor): Quadratic biases of the edges of shape ``(*batch, n_edges)``.

        Raises:
            TypeError: If ``linear`` or ``quadratic`` is not a tensor.
            ValueError: If ``linear`` does not hold one bias per node, ``quadratic`` does not hold
                one bias per edge, the two are not batched alike or do not have the same floating
                dtype, or a bias is not finite.

        Returns:
            torch.Size: The batch shape ``(*batch)``, empty for a single model.
        """
        self._check_dtypes(linear, quadratic, "quadratic")
        if quadratic.ndim < 1 or quadratic.shape[-1] != self.n_edges:
            raise ValueError(
                f"Expected {self.n_edges} quadratic biases (one per edge), got shape "
                f"{tuple(quadratic.shape)}."
            )
        self._check_linear(linear, quadratic.shape[:-1])
        for name, biases in (("linear", linear), ("quadratic", quadratic)):
            finite = biases.detach().isfinite()
            if not bool(finite.all()):
                raise ValueError(
                    f"{name} must hold finite biases; {int((~finite).sum())} of {biases.numel()} "
                    f"are NaN or infinite."
                )
        return linear.shape[:-1]

    def validate_spins(
        self, spins: torch.Tensor, batch_shape: torch.Size | None = None
    ) -> None:
        """Check that spins are a sample of configurations of the graph, batched like given
        biases.

        The values, the dtype and the number of columns are checked by
        :func:`~dwave.plugins.torch.spins.validate_spins`, which states the convention.

        Args:
            spins (torch.Tensor): Spins expected to have shape ``(..., M, n_nodes)``, ``M``
                configurations with one column per node.
            batch_shape (torch.Size, optional): The batch shape of the biases the spins go with,
                as returned by :meth:`validate_biases`; when it is not empty, the spins must have
                shape ``(*batch_shape, M, n_nodes)``. Defaults to ``None``, any leading shape.

        Raises:
            TypeError: If ``spins`` is not a tensor.
            ValueError: If ``spins`` do not have a floating dtype or the expected shape, hold no
                configuration, or hold a value other than ``±1``.
        """
        if not isinstance(spins, torch.Tensor):
            raise TypeError(f"spins must be a torch.Tensor, got {type(spins).__name__}.")
        if spins.ndim < 2 or spins.shape[-1] != self.n_nodes:
            raise ValueError(
                f"spins must have shape (..., M, {self.n_nodes}), got {tuple(spins.shape)}."
            )
        if batch_shape and spins.shape[:-2] != batch_shape:
            raise ValueError(
                f"spins must have shape {(*batch_shape, 'M', self.n_nodes)}, batched like the "
                f"biases, got {tuple(spins.shape)}."
            )
        if spins.shape[-2] == 0:
            raise ValueError("At least one sample per model is required, got none.")
        validate_spins(spins, dim=self.n_nodes, min_ndim=2)

    def _check_linear(self, linear: torch.Tensor, batch_shape: torch.Size) -> None:
        """Raise unless ``linear`` holds one bias per node for every model of a batch.

        Args:
            linear (torch.Tensor): Linear biases, expected to be of shape
                ``(*batch_shape, n_nodes)``.
            batch_shape (torch.Size): Batch shape of the quadratic biases or of the couplings,
                i.e. ``quadratic.shape[:-1]`` or ``quadratic_matrix.shape[:-2]``.

        Raises:
            ValueError: If ``linear`` does not have shape ``(*batch_shape, n_nodes)``, in
                particular when only one of the biases is batched, which would otherwise
                broadcast into results of the wrong shape.
        """
        if linear.ndim < 1 or linear.shape[-1] != self.n_nodes:
            raise ValueError(
                f"Expected {self.n_nodes} linear biases (one per node), got shape "
                f"{tuple(linear.shape)}."
            )
        if linear.shape[:-1] != batch_shape:
            raise ValueError(
                "`linear` and the quadratic biases must define the same batch of models, got "
                f"batch shapes {tuple(linear.shape[:-1])} and {tuple(batch_shape)}."
            )

    @staticmethod
    def _check_dtypes(linear: torch.Tensor, couplings: torch.Tensor, name: str) -> None:
        """Raise unless the linear biases and the couplings are tensors of one floating dtype.

        Args:
            linear (torch.Tensor): Linear biases.
            couplings (torch.Tensor): Quadratic biases of the edges, or their coupling matrix.
            name (str): How the error messages name ``couplings``.

        Raises:
            TypeError: If either is not a tensor.
            ValueError: If either does not have a floating dtype, or the two dtypes differ.
        """
        for label, biases in (("linear", linear), (name, couplings)):
            if not isinstance(biases, torch.Tensor):
                raise TypeError(f"{label} must be a torch.Tensor, got {type(biases).__name__}.")
            if not biases.is_floating_point():
                raise ValueError(f"{label} must have a floating dtype, got {biases.dtype}.")
        if linear.dtype != couplings.dtype:
            raise ValueError(
                f"linear and {name} must have the same dtype, got {linear.dtype} and "
                f"{couplings.dtype}."
            )

    def _check_matrix(self, linear: torch.Tensor, quadratic_matrix: torch.Tensor) -> None:
        """Raise unless a coupling matrix has the shape and the dtype that go with the linear
        biases. Its entries are not read."""
        self._check_dtypes(linear, quadratic_matrix, "quadratic_matrix")
        size = (self.n_nodes, self.n_nodes)
        if quadratic_matrix.ndim < 2 or tuple(quadratic_matrix.shape[-2:]) != size:
            raise ValueError(
                f"quadratic_matrix must have shape (..., {self.n_nodes}, {self.n_nodes}), got "
                f"{tuple(quadratic_matrix.shape)}."
            )
        self._check_linear(linear, quadratic_matrix.shape[:-2])

    def _check_spins(
        self, spins: torch.Tensor, linear: torch.Tensor, *, unknown: bool = False
    ) -> tuple[torch.Tensor, bool]:
        """Check spins against the graph and against biases that were checked, and lay them out
        for the matrix products.

        Args:
            spins (torch.Tensor): Spins, expected to have shape ``(..., n_nodes)`` for unbatched
                biases, and ``(*batch, M, n_nodes)`` or ``(*batch, n_nodes)`` for batched ones.
            linear (torch.Tensor): Linear biases of shape ``(*batch, n_nodes)``.
            unknown (bool): Whether entries may also be ``torch.nan``. Defaults to ``False``.

        Raises:
            TypeError: If ``spins`` is not a tensor.
            ValueError: If ``spins`` does not have a floating dtype, one column per node and the
                batch dimensions of the biases, or holds a value that is not allowed.

        Returns:
            tuple[torch.Tensor, bool]: The spins in the dtype of the biases, with a sample
            dimension inserted when they hold one configuration per batched model, and whether
            one was inserted (and should be squeezed out of the results again).
        """
        validate_spins(spins, dim=self.n_nodes, unknown=unknown)
        batch_shape, squeeze = linear.shape[:-1], False
        if batch_shape:
            if spins.shape[:-1] == batch_shape:
                spins, squeeze = spins.unsqueeze(-2), True
            elif spins.shape[:-2] != batch_shape:
                raise ValueError(
                    f"spins must have shape {(*batch_shape, 'M', self.n_nodes)} or "
                    f"{(*batch_shape, self.n_nodes)}, batched like the biases, got "
                    f"{tuple(spins.shape)}."
                )
        return spins.to(linear.dtype), squeeze


def _per_model(biases: torch.Tensor) -> torch.Tensor:
    """Biases of one model as they are; biases of a batch of models with a sample dimension
    inserted after the batch dimensions, so that they broadcast against spins of shape
    ``(*batch, M, n)``."""
    return biases if biases.ndim == 1 else biases.unsqueeze(-2)
