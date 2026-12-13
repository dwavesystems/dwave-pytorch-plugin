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
#
# The use of the Boltzmann Machine implementations below (including the
# GraphRestrictedBoltzmannMachine) with a quantum computing system is
# protected by the intellectual property rights of D-Wave Quantum Inc.
# and its affiliates.
#
# The use of the Boltzmann Machine implementations below (including the
# GraphRestrictedBoltzmannMachine) with D-Wave's quantum computing
# system will require access to D-Wave’s LeapTM quantum cloud service and
# will be governed by the Leap Cloud Subscription Agreement available at:
# https://cloud.dwavesys.com/leap/legal/cloud_subscription_agreement/
#

from __future__ import annotations

from typing import Hashable, Iterable, Mapping

import torch

from dwave.plugins.torch.bethe import BetheFit, fit_bethe
from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.pseudolikelihood import (
    PseudolikelihoodFit,
    fit_inverse_temperature,
    fit_pseudolikelihood,
)

__all__ = ["GraphRestrictedBoltzmannMachine"]


def _log_two_cosh(x: torch.Tensor) -> torch.Tensor:
    """``log(2 cosh x)`` without overflow, as ``|x| + log(1 + exp(-2 |x|))``."""
    magnitude = x.abs()
    return magnitude + torch.log1p(torch.exp(-2.0 * magnitude))


class GraphRestrictedBoltzmannMachine(GraphIndex):
    r"""Creates a graph-restricted Boltzmann machine.

    A graph-restricted Boltzmann machine (GRBM) is an Ising model on the nodes and edges of a
    graph with energy

    .. math::

        E(s) = \sum_{i} h_i s_i + \sum_{(i, j) \in \mathcal{E}} J_{ij} s_i s_j,
        \qquad s \in \{-1, +1\}^N.

    The model is the distribution :math:`P(s) = \exp\{-E(s)\} / Z`, whose normalizing constant
    :math:`Z` is the partition function, so a low energy is a high probability: a positive
    linear bias makes :math:`-1` the likelier value of its spin, and a negative quadratic bias
    makes the two spins of its edge likelier to agree. These are the signs of ``dimod``, so the
    biases go to a D-Wave sampler with their signs unchanged; texts that write
    :math:`P(s) \propto \exp\{+\dots\}`, or the energy with minus signs, use biases of the
    opposite sign. At an inverse temperature :math:`\beta` the distribution is proportional to
    :math:`\exp\{-\beta E(s)\}`: the model itself is at :math:`\beta = 1`, and at
    :math:`\beta = 0` all configurations are equally likely. Spin configurations, whether data
    or samples, are floating-point tensors whose entries are ``-1`` or ``+1``, in the dtype of
    the parameters (``torch.float32`` unless the model is cast), with one column per node in the
    order of ``nodes``; leading dimensions are batch dimensions.

    The parameters are one linear bias per node, :attr:`linear`, and one quadratic bias per edge,
    :attr:`quadratic`, in the order of :attr:`edges`. Whenever a computation is a matrix
    product---energies, effective fields for sampling and batch statistics for learning---the
    coupling matrix is built on the fly from the per-edge biases (see
    :meth:`~dwave.plugins.torch.graph.GraphIndex.quadratic_matrix`) and discarded
    afterwards. The computations are therefore dense and fast on GPUs, while the parameters,
    their gradients and the state of optimizers have exactly one entry per node and per edge,
    independent of the orientation and order of the edge list.

    The quadratic biases are initialized at random with standard deviations that depend on the
    connectivity of the graph: the bias of edge :math:`(u, v)` is drawn from a Gaussian with mean
    zero and standard deviation

    .. math::

        \sigma_{uv} = \frac{1}{T_0\,(\deg(u)\deg(v))^{1/4}},

    where :math:`T_0` is ``init_temperature``. The effective coupling :math:`\sigma \sqrt{\deg}`
    is then :math:`1 / T_0`, so :math:`T_0` is the initial temperature of the model in units of the
    critical temperature of the `Sherrington-Kirkpatrick model
    <https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.35.1792>`_ (of its bipartite
    analogue for a restricted Boltzmann machine): :math:`T_0 = 1` is critical and :math:`T_0 > 1`
    is paramagnetic. The default :math:`T_0 = 4` reproduces the standard deviation of 0.01 that
    `Hinton's practical guide for RBM training <https://www.cs.toronto.edu/~hinton/absps/guideTR.pdf>`_
    recommends for a restricted Boltzmann machine with 784 visible and 500 hidden units, and it
    keeps the working graphs of D-Wave QPUs far inside the paramagnetic phase (a Bethe stability
    radius of 0.06 on Zephyr and Pegasus graphs, against 1 at the transition). A QPU sampled with a
    ``prefactor`` of about 1/6 then programs initial couplings of about 0.01, at the edge of its
    coupler precision; :math:`T_0 = 2` doubles them and is still well inside the paramagnetic
    phase. The linear biases are initialized to zero to avoid introducing any initial preference
    for spin configurations. An infinite ``init_temperature`` starts every bias at zero, and
    biases passed as ``linear`` and ``quadratic`` replace the initial ones.

    Hidden units are nodes that are not observed in the data. Observed spins of a model with
    hidden units have one column per *visible* node, in the order of :attr:`visible_idx`. When no
    two hidden units are adjacent (see :attr:`connected_hidden`), as in a restricted Boltzmann
    machine, the hidden units are summed out in closed form: :meth:`free_energy` is the energy of
    the visible units alone, and the learning objective :meth:`quasi_objective` takes the
    observations as they are. Otherwise the objective takes complete spin configurations, and the
    hidden units of the data are filled in first with conditional samples drawn by the
    ``complete`` method of a :class:`~dwave.plugins.torch.samplers.TorchSampler`.
    :meth:`pad_visible` embeds observations into the full node order with ``torch.nan`` marking
    the hidden units, and :meth:`conditional_expectation` gives the expectations of unknown
    spins that are not adjacent to each other.

    The graph attributes and buffers---``nodes``, ``edges``, ``node_to_idx``, ``edge_to_idx``,
    ``edge_idx_i`` and ``edge_idx_j``---are those of
    :class:`~dwave.plugins.torch.graph.GraphIndex`. The parameters ``linear`` and ``quadratic``
    are the keys of :meth:`~torch.nn.Module.state_dict`; the index buffers are derived from the
    constructor arguments and are not saved, so a checkpoint is loaded into a model constructed
    with the same nodes, edges and hidden nodes.

    Args:
        nodes (Iterable[Hashable]): List of nodes.
        edges (Iterable[tuple[Hashable, Hashable]]): List of edges. Self-loops and duplicate
            edges (in either orientation) are rejected.
        hidden_nodes (Iterable[Hashable], optional): List of hidden nodes. Each hidden node must
            also be listed in ``nodes``.
        linear (Mapping[Hashable, float] | torch.Tensor, optional): Linear biases, as accepted by
            :meth:`set_linear`: a mapping from nodes to their biases, or a tensor of one bias per
            node in the order of ``nodes``.
        quadratic (Mapping[tuple[Hashable, Hashable], float] | torch.Tensor, optional): Quadratic
            biases, as accepted by :meth:`set_quadratic`: a mapping from edges to their biases,
            or a tensor of one bias per edge in the order of ``edges``.
        init_temperature (float): The initial temperature :math:`T_0` of the model in units of its
            critical temperature, which sets the standard deviations of the random initial
            quadratic biases (see above); ``math.inf`` initializes them to zero. Defaults to 4.

    Raises:
        ValueError: If ``nodes`` contains duplicates, an edge references an unknown node, an edge
            is a self-loop or a duplicate, a hidden node is not a node of the model, or
            ``init_temperature`` is not positive.

    Attributes:
        linear (torch.nn.Parameter): The linear biases, of shape ``(n_nodes,)``.
        quadratic (torch.nn.Parameter): The quadratic biases of the edges, of shape
            ``(n_edges,)`` and in the order of :attr:`edges`.
        visible_idx (torch.Tensor): Indices of the visible units, in the order of the columns
            of observations.
        hidden_idx (torch.Tensor): Indices of the hidden units.
        hidden_nodes (tuple[Hashable, ...]): The hidden nodes.
        connected_hidden (bool): Whether any edge connects two hidden units, in which case
            the hidden units cannot be summed out in closed form: their conditional expectations
            given the visible units are not exact and :meth:`free_energy` is not available.
        connected_visible (bool): Whether any edge connects two visible units.
    """
    def __init__(
        self,
        nodes: Iterable[Hashable],
        edges: Iterable[tuple[Hashable, Hashable]],
        hidden_nodes: Iterable[Hashable] | None = None,
        linear: Mapping[Hashable, float] | torch.Tensor | None = None,
        quadratic: Mapping[tuple[Hashable, Hashable], float] | torch.Tensor | None = None,
        init_temperature: float = 4.0,
    ) -> None:
        super().__init__(nodes, edges)
        if init_temperature <= 0:
            raise ValueError(f"`init_temperature` must be positive, got {init_temperature}.")

        # Standard deviation 1 / (T_0 (deg(u) deg(v))^(1/4)): the model starts at T_0 times its
        # critical temperature (see the class docstring)
        degrees = self.degrees().to(torch.get_default_dtype())
        quadratic_std = 1 / (
            init_temperature * (degrees[self.edge_idx_i] * degrees[self.edge_idx_j]) ** 0.25
        )
        self.linear = torch.nn.Parameter(torch.zeros(self.n_nodes))
        self.quadratic = torch.nn.Parameter(torch.randn(self.n_edges) * quadratic_std)

        self.hidden_nodes = () if hidden_nodes is None else tuple(hidden_nodes)
        hidden_set = set(self.hidden_nodes)
        if len(hidden_set) != len(self.hidden_nodes):
            raise ValueError("`hidden_nodes` contains duplicate entries.")
        unknown = hidden_set.difference(self.nodes)
        if unknown:
            raise ValueError(f"Hidden nodes {list(unknown)!r} are not nodes of the model.")
        is_hidden = torch.tensor([v in hidden_set for v in self.nodes], dtype=torch.bool)
        self.register_buffer("visible_idx", torch.nonzero(~is_hidden).flatten(), persistent=False)
        self.register_buffer("hidden_idx", torch.nonzero(is_hidden).flatten(), persistent=False)
        self.connected_hidden = bool(
            (is_hidden[self.edge_idx_i] & is_hidden[self.edge_idx_j]).any()
        )
        self.connected_visible = bool(
            (~is_hidden[self.edge_idx_i] & ~is_hidden[self.edge_idx_j]).any()
        )

        if linear is not None:
            self.set_linear(linear)
        if quadratic is not None:
            self.set_quadratic(quadratic)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, n_hidden={self.n_hidden}"

    # ------------------------------------------------------------------ parameters --------------

    def set_linear(self, linear: Mapping[Hashable, float] | torch.Tensor) -> None:
        """Set linear biases of the model.

        Args:
            linear (Mapping[Hashable, float] | torch.Tensor): A mapping from nodes of the model
                to their linear biases, in which not all nodes need to appear (nodes without an
                entry keep their current values); or a tensor of shape ``(n_nodes,)`` holding
                the bias of every node in the order of :attr:`nodes`, which is cast to the dtype
                and device of :attr:`linear`.

        Raises:
            ValueError: If a node is not in the model, or a tensor does not hold one bias per
                node.
        """
        if isinstance(linear, torch.Tensor):
            self._copy_biases(self.linear, linear, "linear", "node")
            return
        if not linear:
            return
        try:
            node_idx = [self.node_to_idx[node] for node in linear]
        except KeyError as err:
            raise ValueError(f"Node {err.args[0]!r} is not in the model.") from None
        device = self.linear.device
        values = torch.tensor(list(linear.values()), dtype=self.linear.dtype, device=device)
        with torch.no_grad():
            self.linear[torch.tensor(node_idx, device=device)] = values

    def set_quadratic(
        self, quadratic: Mapping[tuple[Hashable, Hashable], float] | torch.Tensor
    ) -> None:
        """Set quadratic biases of the model.

        Args:
            quadratic (Mapping[tuple[Hashable, Hashable], float] | torch.Tensor): A mapping from
                edges of the model, in either orientation, to their quadratic biases, in which
                not all edges need to appear (edges without an entry keep their current values);
                or a tensor of shape ``(n_edges,)`` holding the bias of every edge in the order
                of :attr:`edges`, which is cast to the dtype and device of :attr:`quadratic`.
                The biases held by a matrix of couplings between the nodes are
                ``model.quadratic_from_matrix(matrix)``.

        Raises:
            ValueError: If a key is not an edge of the model, e.g. it references an unknown
                node, is a self-loop or joins two nodes that are not adjacent, or a tensor does
                not hold one bias per edge.
        """
        if isinstance(quadratic, torch.Tensor):
            self._copy_biases(self.quadratic, quadratic, "quadratic", "edge")
            return
        if not quadratic:
            return
        try:
            edge_idx = [self.edge_to_idx[tuple(edge)] for edge in quadratic]
        except KeyError as err:
            raise ValueError(f"Edge {err.args[0]!r} is not in the model.") from None
        device = self.quadratic.device
        values = torch.tensor(
            list(quadratic.values()), dtype=self.quadratic.dtype, device=device
        )
        with torch.no_grad():
            self.quadratic[torch.tensor(edge_idx, device=device)] = values

    @staticmethod
    def _copy_biases(
        parameter: torch.nn.Parameter, values: torch.Tensor, name: str, unit: str
    ) -> None:
        """Copy a tensor of one bias per node or per edge into a parameter of the model."""
        if values.shape != parameter.shape:
            raise ValueError(
                f"Expected {parameter.numel()} {name} biases (one per {unit}), got shape "
                f"{tuple(values.shape)}."
            )
        with torch.no_grad():
            parameter.copy_(values)

    # ------------------------------------------------------------------ graph --------------------

    @property
    def visible_nodes(self) -> tuple[Hashable, ...]:
        """The visible nodes, in the order of :attr:`visible_idx`."""
        return tuple(self.nodes[idx] for idx in self.visible_idx.tolist())

    @property
    def n_visible(self) -> int:
        """Number of visible units."""
        return self.visible_idx.numel()

    @property
    def n_hidden(self) -> int:
        """Number of hidden units."""
        return self.hidden_idx.numel()

    # ------------------------------------------------------------------ energies -----------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluates the Hamiltonian.

        Args:
            x (torch.Tensor): A tensor of shape (..., N) where N denotes the number of variables in
                the model.

        Returns:
            torch.Tensor: Hamiltonians of shape (...,).
        """
        return self.energy(x)

    def free_energy(self, x: torch.Tensor, beta: float | torch.Tensor = 1.0) -> torch.Tensor:
        r"""Free energies of observations: the energies of the visible units with the hidden
        units summed out.

        For observations :math:`v` of the visible units and hidden units :math:`u`,

        .. math::

            F_\beta(v) = -\log \sum_u \exp\{-\beta E(v, u)\}
            = \beta \Big( \sum_{i} h_i v_i + \sum_{(i, j)} J_{ij} v_i v_j \Big)
            - \sum_a \log 2 \cosh\big(\beta\, \theta_a(v)\big),
            \qquad \theta_a(v) = h_a + \sum_i J_{ia} v_i,

        where :math:`i, j` run over the visible units and their edges, :math:`a` over the hidden
        units, and :math:`\theta_a` is the effective field of hidden unit :math:`a`. The sum over
        the hidden units is exact when no two of them are adjacent, since they are then
        independent of each other given the visible units. The distribution of the visible units
        is :math:`P(v) = \exp\{-F_1(v)\} / Z` with the partition function :math:`Z` of the
        model, so the log likelihood of an observation is ``-model.free_energy(v)`` minus
        :math:`\log Z` (see
        :func:`~dwave.plugins.torch.samplers.annealed_importance_sampling`), and the difference
        of two free energies is a log ratio of probabilities that needs no :math:`\log Z`. The
        free energy of a fully visible model is :math:`\beta` times its energy.

        The free energy is differentiable with respect to the biases and the observations. Its
        gradient with respect to the biases is the expectation, over the hidden units given the
        observation, of the gradient of the energy, which is what :meth:`quasi_objective` uses.

        Args:
            x (torch.Tensor): Observations of shape (..., V) where V is the number of visible
                units, in the order of :attr:`visible_idx`.
            beta (float | torch.Tensor): Inverse temperature; a tensor must broadcast against the
                leading dimensions (...) of ``x``. Defaults to 1.

        Raises:
            ValueError: If two hidden units are adjacent, or the trailing dimension of ``x`` is
                not the number of visible units.

        Returns:
            torch.Tensor: Free energies of shape (...).
        """
        if self.connected_hidden:
            raise ValueError(
                "The hidden units are summed out in closed form only if no two of them are "
                "adjacent; this model has edges between hidden units. Complete observations "
                "with samples of the hidden units instead (the `complete` method of a sampler)."
            )
        if x.shape[-1] != self.n_visible:
            raise ValueError(
                f"Expected observations with trailing dimension {self.n_visible} (number of "
                f"visible units), got {x.shape[-1]}."
            )
        visible, hidden = self.visible_idx, self.hidden_idx
        matrix = self.quadratic_matrix()
        energy = x @ self.linear[visible]
        if self.connected_visible:
            # The symmetric block counts every edge between visible units twice
            lateral = matrix[visible.unsqueeze(-1), visible]
            energy = energy + 0.5 * ((x @ lateral) * x).sum(-1)
        fields = self.linear[hidden] + x @ matrix[visible.unsqueeze(-1), hidden]
        beta = torch.as_tensor(beta, dtype=energy.dtype, device=energy.device)
        return beta * energy - _log_two_cosh(beta.unsqueeze(-1) * fields).sum(-1)

    def sufficient_statistics(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch-averaged sufficient statistics of spins, in the layout of the parameters.

        The sufficient statistics of the model are the spins and the products of spins along the
        edges. Their batch averages are the derivatives of the average energy with respect to
        :attr:`linear` and :attr:`quadratic`: the average energy of the batch is
        ``mean @ linear + second @ quadratic``, and the gradient of the negative log likelihood is
        the difference between the statistics of the model and those of the data.

        Args:
            x (torch.Tensor): Spins of shape (..., N) where N denotes the number of variables in
                the model. All leading dimensions are averaged over. Entries may be expectations of
                spins rather than spins (see :meth:`conditional_expectation`).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Tensors of shape ``(n_nodes,)`` and ``(n_edges,)``
            holding the average spins and the average products of spins along the edges, in the
            order of :attr:`edges`.
        """
        x = self._flatten(x)
        second = (x.mT @ x)[self.edge_idx_i, self.edge_idx_j] / x.shape[0]
        return x.mean(0), second

    def _flatten(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten all leading dimensions of a (..., N) tensor into one batch dimension."""
        if x.shape[-1] != self.n_nodes:
            raise ValueError(
                f"Expected spins with trailing dimension {self.n_nodes} (number of nodes), got "
                f"{x.shape[-1]}."
            )
        return x.reshape(-1, self.n_nodes)

    # ------------------------------------------------------------------ learning -----------------

    def quasi_objective(self, s_data: torch.Tensor, s_model: torch.Tensor) -> torch.Tensor:
        """A quasi-objective function whose gradients are the gradients of the negative log
        likelihood.

        The objective is the difference between the average energy of the data and the average
        energy of spins drawn from the model. Its gradient with respect to the linear and
        quadratic biases is the difference of the :meth:`sufficient_statistics` of data and
        model, i.e. the gradient of the negative log likelihood. The objective is differentiable
        with respect to ``s_data`` as well, which lets gradients flow into an encoder that
        produces the data (see
        :func:`~dwave.plugins.torch.nn.functional.pseudo_kl_divergence_loss`).

        Only the gradient of the objective has a meaning. Its value is not a likelihood, since
        the partition function is missing from it, and it does not measure the progress of
        training: compare the :meth:`sufficient_statistics` of the data with those of fresh
        samples of the model instead. The data term is an average over the batch that is given.
        The model term is a Monte Carlo estimate, whose noise shrinks as the number of samples
        grows, and the gradient is an unbiased estimate of the gradient of the negative log
        likelihood only if ``s_model`` follows the current distribution of the model: Markov
        chains that persist between steps lag behind biases that change at every step, and the
        samples of a quantum annealer follow the model approximately at best.

        Either argument holds complete spin configurations, with one column per node, or, for a
        model with hidden units, observations of the visible units, with one column per visible
        node in the order of :attr:`visible_idx`. Observations enter with their
        :meth:`free_energy`, the energy with the hidden units summed out, whose gradient is the
        expectation of the sufficient statistics over the hidden units given the observation:
        exactly the positive phase of the likelihood gradient for the data, and for spins drawn
        from the model the same negative phase as their complete configurations give, at a lower
        variance. This requires that no two hidden units are adjacent:

        .. code-block:: python

            model.quasi_objective(x, sampler.sample()).backward()  # x: (batch_size, n_visible)

        When hidden units are adjacent, complete the data with samples of the hidden units drawn
        by the ``complete`` method of a :class:`~dwave.plugins.torch.samplers.TorchSampler`:

        .. code-block:: python

            model.quasi_objective(sampler.complete(x), sampler.sample()).backward()

        The data term is then a Monte Carlo estimate as well, and it is only as good as the
        conditional samples. A :class:`~dwave.plugins.torch.samplers.BlockSampler` draws them
        with a short Markov chain: it runs its ``schedule`` from random hidden spins with the
        visible spins held fixed, so give that schedule several sweeps.

        Statistics that were computed otherwise, such as moments of the data that are computed
        once, enter the same objective as ``mean @ model.linear + second @ model.quadratic``,
        the average energy of spins with the :meth:`sufficient_statistics` ``(mean, second)``.

        Args:
            s_data (torch.Tensor): Data spins of shape (..., N) where N denotes the number of
                variables in the model, or observations of shape (..., V) where V is the number
                of visible units. All leading dimensions are averaged over. Entries may be
                expectations of spins.
            s_model (torch.Tensor): Spins drawn from the model, of shape (..., N) or (..., V).
                All leading dimensions are averaged over.

        Raises:
            ValueError: If the trailing dimension of an argument is neither the number of nodes
                nor the number of visible units, or observations of the visible units are given
                and two hidden units are adjacent.

        Returns:
            torch.Tensor: Scalar difference between the average energies of data and model.
        """
        return self._mean_energy(s_data) - self._mean_energy(s_model)

    def _mean_energy(self, x: torch.Tensor) -> torch.Tensor:
        """The average energy of complete configurations, or the average free energy of
        observations of the visible units of a model with hidden units."""
        if self.n_hidden and x.shape[-1] == self.n_visible:
            return self.free_energy(x).mean()
        if self.n_hidden and x.shape[-1] != self.n_nodes:
            raise ValueError(
                f"Expected complete configurations with trailing dimension {self.n_nodes} "
                f"(number of nodes) or observations with trailing dimension {self.n_visible} "
                f"(number of visible units), got {x.shape[-1]}."
            )
        return self(self._flatten(x)).mean()

    # ------------------------------------------------------------------ hidden units -------------

    def pad_visible(self, x: torch.Tensor) -> torch.Tensor:
        """Embeds observed visible spins into the full node order, marking hidden units with
        ``torch.nan``.

        Args:
            x (torch.Tensor): Observed spins of shape (..., V) where V is the number of visible
                units, in the order of :attr:`visible_idx`.

        Raises:
            ValueError: If the trailing dimension of ``x`` is not the number of visible units.

        Returns:
            torch.Tensor: A (..., N) tensor with ``x`` at :attr:`visible_idx` and ``torch.nan`` at
            :attr:`hidden_idx`.
        """
        if x.shape[-1] != self.n_visible:
            raise ValueError(
                f"Expected observations with trailing dimension {self.n_visible} (number of "
                f"visible units), got {x.shape[-1]}."
            )
        dtype = x.dtype if x.is_floating_point() else self.linear.dtype
        padded = torch.full(
            (*x.shape[:-1], self.n_nodes), torch.nan, dtype=dtype, device=x.device
        )
        padded[..., self.visible_idx] = x
        return padded

    def conditional_expectation(self, x: torch.Tensor) -> torch.Tensor:
        r"""Exact conditional expectations of unknown spins given the observed spins.

        Entries of ``x`` equal to ``torch.nan`` are unknown. Provided that no two unknown spins
        are adjacent, an unknown spin :math:`s_k` interacts with observed spins only, so its
        conditional distribution is determined by its effective field :math:`h^{\text{eff}}_k`
        (see :meth:`effective_field`) and its conditional expectation is
        :math:`-\tanh(h^{\text{eff}}_k)`. For a model with hidden units,
        ``model.conditional_expectation(model.pad_visible(observations))`` yields the
        expectations of the hidden units given the data, which is exact when the hidden units are
        disconnected from each other (see :attr:`connected_hidden`).

        The expectations are constants to autograd, i.e. they are not differentiated with respect
        to the parameters. This is what :meth:`quasi_objective` requires: the positive-phase
        statistics are expectations of the sufficient statistics under the conditional
        distribution, and the gradient of the negative log likelihood is obtained by holding these
        expectations fixed. The observed entries of ``x`` are returned as they are and remain
        differentiable.

        Args:
            x (torch.Tensor): Spins of shape (..., N) where N denotes the number of variables in
                the model; ``torch.nan`` marks unknown spins.

        Raises:
            ValueError: If two unknown spins are adjacent in some row of ``x``.

        Returns:
            torch.Tensor: A tensor of shape (..., N) holding the observed spins and the
            conditional expectations of the unknown spins.
        """
        unknown = torch.isnan(x)
        with torch.no_grad():
            if self._unknown_are_adjacent(unknown):
                raise ValueError(
                    "Exact conditional expectations require that no two unknown spins are "
                    "adjacent; with hidden units, the hidden units must be disconnected from "
                    "each other."
                )
            field = self.effective_field(x)
        return torch.where(unknown, -torch.tanh(field), x)

    def _unknown_are_adjacent(self, unknown: torch.Tensor) -> bool:
        """Whether some row of ``unknown`` marks both endpoints of an edge.

        Unknown spins confined to the hidden units, the case of observations padded with
        :meth:`pad_visible`, are adjacent only if hidden units are connected, which is the
        constant :attr:`connected_hidden`; otherwise the edges are checked.

        Args:
            unknown (torch.Tensor): Boolean tensor of shape (..., N) marking the unknown spins.

        Returns:
            bool: Whether two unknown spins of some row are adjacent.
        """
        if not unknown[..., self.visible_idx].any():
            return self.connected_hidden
        return bool((unknown[..., self.edge_idx_i] & unknown[..., self.edge_idx_j]).any())

    # ------------------------------------------------------------------ temperature --------------

    def estimate_beta(self, spins: torch.Tensor) -> float:
        """Estimate the inverse temperature at which spins were sampled from the model, by
        maximum pseudolikelihood.

        The model's biases are the fixed Hamiltonian of
        :func:`~dwave.plugins.torch.pseudolikelihood.fit_inverse_temperature`, which also returns
        the standard error of the estimate. The estimate is relative to the model's own biases:
        samples of a device at inverse temperature ``beta`` that was given the biases scaled by
        a ``prefactor`` have an estimate of about ``beta * prefactor``, and an estimate of 1
        says that the samples are at the temperature of the model. Samples of a quantum annealer
        are rarely Boltzmann at unit inverse temperature, so calibrate the ``prefactor`` of a
        :class:`~dwave.plugins.torch.samplers.DimodSampler` by dividing it by the estimate of
        its samples, ``sampler.prefactor /= model.estimate_beta(sampler.sample())``; from samples
        drawn at a prefactor of 1, this is the reciprocal of the estimate. An estimate that is
        infinite or not positive gives no prefactor.

        Args:
            spins (torch.Tensor): Complete spin configurations of shape (b, N) where b is the
                sample size and N the number of nodes, in the order of :attr:`nodes`.

        Raises:
            ValueError: If ``spins`` are not ``±1`` values of that shape, or the effective fields
                vanish on every configuration, so that the estimate is unidentifiable.

        Returns:
            float: The estimated inverse temperature; ``inf`` when no spin of the sample is
            excited against its effective field and ``-inf`` when every spin is.
        """
        return float(fit_inverse_temperature(self, spins).beta)

    # ------------------------------------------------------------------ pseudolikelihood ---------

    def fit_pseudolikelihood(
        self,
        spins: torch.Tensor,
        *,
        max_iter: int = 500,
        tolerance_grad: float = 1e-7,
        tolerance_change: float = 0.0,
        sample_chunk: int | None = 2048,
        l1: float = 0.0,
        l2: float = 0.0,
    ) -> PseudolikelihoodFit:
        """Fit the biases to spin data by maximum pseudolikelihood, in place.

        The estimate of :func:`~dwave.plugins.torch.pseudolikelihood.fit_pseudolikelihood`,
        which needs no sampler, replaces :attr:`linear` and :attr:`quadratic` (cast to their
        dtype), so the biases the model was constructed with are discarded. Only a fully visible
        model can be fitted: the pseudolikelihood of observations of a model with hidden units
        would marginalize them, which is not implemented.

        Args:
            spins (torch.Tensor): ``±1`` configurations of shape (b, N) where b is the sample
                size and N the number of nodes, in the order of :attr:`nodes`.
            max_iter (int): Maximum L-BFGS iterations. Defaults to 500.
            tolerance_grad (float): Termination threshold on the infinity norm of the gradient.
                Defaults to 1e-7.
            tolerance_change (float): L-BFGS stagnation threshold; 0 (the default) disables
                stagnation stops.
            sample_chunk (int, optional): Rows of ``spins`` processed at once. Defaults to 2048;
                ``None`` processes the whole sample at once.
            l1 (float): Strength of the Laplace (lasso) penalty. Defaults to 0.
            l2 (float): Strength of the Gaussian (ridge) penalty. Defaults to 0, the pure
                estimate, which refuses degenerate data (a node whose spin, or an edge whose
                endpoint product, is constant across the sample).

        Raises:
            ValueError: If the model has hidden units, or as the function raises.

        Returns:
            PseudolikelihoodFit: The fitted biases, in ``torch.float64``, and the diagnostics of
            the fit.
        """
        self._require_fully_visible("Maximum pseudolikelihood")
        fit = fit_pseudolikelihood(
            self,
            spins,
            max_iter=max_iter,
            tolerance_grad=tolerance_grad,
            tolerance_change=tolerance_change,
            sample_chunk=sample_chunk,
            l1=l1,
            l2=l2,
        )
        self.set_linear(fit.linear)
        self.set_quadratic(fit.quadratic)
        return fit

    def _require_fully_visible(self, estimator: str) -> None:
        """Raise unless the model has no hidden units, whose spins the data does not contain."""
        if self.hidden_nodes:
            raise ValueError(
                f"{estimator} fits fully visible models; this model has {self.n_hidden} hidden "
                "units, whose spins the data does not contain."
            )

    # ------------------------------------------------------------------ Bethe inverse ------------

    def fit_bethe(self, spins: torch.Tensor, *, smoothing: float | None = None) -> BetheFit:
        """Fit the biases to spin data by the Bethe inverse, in place.

        The closed-form estimate of :func:`~dwave.plugins.torch.bethe.fit_bethe`, read off the
        means and the covariances of the data without iteration and without a sampler, replaces
        :attr:`linear` and :attr:`quadratic` (cast to their dtype). It is exact on the moments
        of a model whose graph is a tree and an approximation otherwise, which makes it a start
        for the fits that iterate. Only a fully visible model can be fitted.

        Args:
            spins (torch.Tensor): ``±1`` configurations of shape (b, N) where b is the sample
                size and N the number of nodes, in the order of :attr:`nodes`.
            smoothing (float, optional): Share of independence mixed into the table of every
                pair of spins. Defaults to ``None``, one further configuration of independent
                spins.

        Raises:
            ValueError: If the model has hidden units, or as the function raises.

        Returns:
            BetheFit: The fitted biases, in ``torch.float64``, and the edges whose estimate is a
            bound.
        """
        self._require_fully_visible("The Bethe inverse")
        fit = fit_bethe(self, spins, smoothing=smoothing)
        self.set_linear(fit.linear)
        self.set_quadratic(fit.quadratic)
        return fit
