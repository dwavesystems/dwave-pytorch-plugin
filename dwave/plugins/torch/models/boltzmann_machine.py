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

import json
import math
import numbers
import warnings
from typing import Any, Callable, Hashable, Iterable, Mapping

import torch

from dwave.plugins.torch import functional
from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.spins import validate_soft_spins, validate_spins

__all__ = ["GraphRestrictedBoltzmannMachine"]

# The lists of a model that say which bias of a checkpoint belongs to which node or edge
_GRAPH_LISTS = ("nodes", "edges", "hidden_nodes")


def _label_to_json(label: Hashable) -> Any:
    """A label of a node as a value that JSON can hold.

    Strings, booleans, ``None`` and finite numbers stand for themselves and a tuple becomes the
    list of its items. Any other label becomes ``{"repr": repr(label)}``: two such labels are
    the same if their ``repr`` is.
    """
    if label is None or isinstance(label, (str, bool)):
        return label
    if isinstance(label, numbers.Integral):
        return int(label)
    if isinstance(label, numbers.Real) and math.isfinite(label):
        return float(label)
    if isinstance(label, tuple):
        return [_label_to_json(item) for item in label]
    return {"repr": repr(label)}


def _label_from_json(value: Any) -> str:
    """How an error message shows a label that was read back from JSON: a list as the tuple
    that it stood for, and a label that was stored by its ``repr`` as that text."""
    if isinstance(value, dict):
        return str(value.get("repr"))
    if isinstance(value, list):
        items = ", ".join(_label_from_json(item) for item in value)
        return f"({items},)" if len(value) == 1 else f"({items})"
    return repr(value)


def _encode_graph(graph: Mapping[str, list]) -> torch.Tensor:
    """The lists of a graph as JSON text in a ``torch.uint8`` tensor, one byte per entry."""
    text = json.dumps(graph, separators=(",", ":"), allow_nan=False)
    return torch.frombuffer(bytearray(text, "utf-8"), dtype=torch.uint8).clone()


def _decode_graph(encoding: torch.Tensor) -> dict[str, list]:
    """The lists that :func:`_encode_graph` wrote.

    Raises:
        ValueError: If the tensor does not hold such a record.
    """
    try:
        graph = json.loads(bytes(encoding.detach().cpu().to(torch.uint8).tolist()).decode("utf-8"))
        return {name: list(graph[name]) for name in _GRAPH_LISTS}
    except (AttributeError, KeyError, TypeError, ValueError):  # ValueError: not UTF-8, not JSON
        raise ValueError(
            "The checkpoint holds a `graph_json` that does not decode into the nodes, edges and "
            "hidden nodes of a model."
        ) from None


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
    :math:`\beta = 0` all configurations are equally likely. Spins, whether data or samples,
    are floating-point tensors whose entries are ``-1`` or ``+1``, with one column per node in
    the order of ``nodes``; leading dimensions are batch dimensions. Every method checks the
    spins it is given and raises :class:`ValueError` on bits, on integers and on another number
    of columns. A method that combines spins with the parameters converts spins of another
    floating dtype to that of the parameters, ``torch.float32`` unless the model is cast.

    The parameters are one linear bias per node, :attr:`linear`, and one quadratic bias per edge,
    :attr:`quadratic`, in the order of :attr:`edges`. Whenever a computation is a matrix
    product, as the energies are and the effective fields for sampling, the coupling matrix is
    built on the fly from the per-edge biases (see
    :meth:`~dwave.plugins.torch.graph.GraphIndex.quadratic_matrix`) and discarded
    afterwards. The computations are therefore dense and fast on GPUs, while the parameters,
    their gradients and the state of optimizers have exactly one entry per node and per edge,
    independent of the orientation and order of the edge list.
    :meth:`~dwave.plugins.torch.graph.GraphIndex.moments` gives the mean spins and the mean
    products along the edges of data or of samples, in the same layout: the quantities that
    training matches.

    The quadratic biases are initialized at random with standard deviations that depend on the
    connectivity of the graph: the bias of edge :math:`(u, v)` is drawn from a Gaussian with mean
    zero and standard deviation

    .. math::

        \sigma_{uv} = \frac{\beta_0}{(\deg(u)\deg(v))^{1/4}},

    where :math:`\beta_0` is ``init_beta``. The effective coupling :math:`\sigma \sqrt{\deg}`
    is then :math:`\beta_0`, so :math:`\beta_0` is the inverse temperature at which the model
    starts, in units of the critical inverse temperature of the `Sherrington-Kirkpatrick model
    <https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.35.1792>`_ (of its bipartite
    analogue for a restricted Boltzmann machine): :math:`\beta_0 = 1` is critical and
    :math:`\beta_0 < 1` is paramagnetic, the phase in which the spins do not order. The default
    :math:`\beta_0 = 0.25` reproduces the standard deviation of 0.01 that
    `Hinton's practical guide for RBM training <https://www.cs.toronto.edu/~hinton/absps/guideTR.pdf>`_
    recommends for a restricted Boltzmann machine with 784 visible and 500 hidden units, and it
    keeps the working graphs of D-Wave QPUs far inside the paramagnetic phase (a Bethe stability
    radius of 0.06 on Zephyr and Pegasus graphs, against 1 at the transition). A QPU sampled with a
    ``prefactor`` of about 1/6 then programs initial couplings of about 0.01, at the edge of its
    coupler precision; :math:`\beta_0 = 0.5` doubles them and is still well inside the
    paramagnetic phase. The linear biases are initialized to zero to avoid introducing any
    initial preference for spin configurations. ``init_beta=0`` starts every bias at zero, and
    biases passed as ``linear`` and ``quadratic`` replace the initial ones: all of them, so a
    mapping that leaves a node or an edge out is refused.

    The package's own random draws follow one rule. A draw that happens once takes
    ``generator``, a :class:`torch.Generator`, as the ``sample`` of a baseline does; left out,
    the draw uses PyTorch's global generator, which :func:`torch.manual_seed` seeds. What runs
    Markov chains takes ``seed`` instead: a sampler, which keeps a stream of draws across calls
    and devices, and
    :func:`~dwave.plugins.torch.samplers.tempering.annealed_importance_sampling`. The one draw
    of this class is that of the initial quadratic biases: given ``generator``, it leaves the
    global generator untouched.

    Hidden units are nodes that are not observed in the data. Observed spins of a model with
    hidden units have one column per *visible* node, in the order of :attr:`visible_idx`. When no
    two hidden units are adjacent (see :attr:`connected_hidden`), as in a restricted Boltzmann
    machine, the hidden units are summed out in closed form: :meth:`free_energy` is the energy of
    the visible units alone, and the learning objective :meth:`quasi_objective` takes the
    observations as they are. Otherwise the objective takes complete configurations, and the
    hidden units of the data are filled in first with conditional samples drawn by the
    ``complete`` method of a :class:`~dwave.plugins.torch.samplers.TorchSampler`.
    :meth:`pad_visible` embeds observations into the full node order with ``torch.nan`` marking
    the hidden units, and :meth:`conditional_expectation` gives the expectations of unknown
    spins that are not adjacent to each other.

    The graph attributes and buffers (``nodes``, ``edges``, ``node_to_idx``, ``edge_to_idx``,
    ``edge_idx_i`` and ``edge_idx_j``) are those of
    :class:`~dwave.plugins.torch.graph.GraphIndex`; the index buffers are derived from the
    constructor arguments and are not saved.

    A checkpoint carries its graph. :meth:`~torch.nn.Module.state_dict` holds three tensors.
    The parameters ``linear`` and ``quadratic`` are stored by position; :attr:`graph_json`
    records the nodes, the edges and the hidden nodes that the positions belong to.
    :meth:`~torch.nn.Module.load_state_dict` compares this record with the lists of the model
    it loads into, before it copies anything of the model. A difference raises
    :class:`ValueError`, whose message names the list, the first position that differs and the
    two labels there. Without the check, a model with the same nodes in another order would
    take every bias for another node, and no error would say so. An edge may be written in
    either orientation, and the hidden nodes may have been given in any order. The record is
    the larger part of a checkpoint: on the Pegasus graph ``dwave.graphs.pegasus_graph(16)``,
    with 5,640 nodes and 40,484 edges, it takes 498,785 bytes beside 184,496 bytes of biases.

    The check also runs when the model is part of another module, such as a sampler or a
    network. PyTorch loads an enclosing module before the modules inside it, so a sampler's own
    tensors may already be loaded when its model refuses the checkpoint. A checkpoint without
    the record, as one written before the record existed, loads by position with a
    :class:`UserWarning`. To load by position on purpose, remove the key ``graph_json`` from
    the state.

    Args:
        nodes (Iterable[Hashable]): List of nodes.
        edges (Iterable[tuple[Hashable, Hashable]]): List of edges. Self-loops and duplicate
            edges (in either orientation) are rejected.
        hidden_nodes (Iterable[Hashable], optional): List of hidden nodes, in any order. Each
            hidden node must also be listed in ``nodes``.
        linear (Mapping[Hashable, float] | torch.Tensor, optional): Linear biases: a tensor of
            one bias per node in the order of ``nodes``, or a mapping from every node to its
            bias. To set the biases of some nodes only, call :meth:`set_linear` on the model.
        quadratic (Mapping[tuple[Hashable, Hashable], float] | torch.Tensor, optional): Quadratic
            biases: a tensor of one bias per edge in the order of ``edges``, or a mapping from
            every edge, in either orientation, to its bias. An edge that a mapping left out
            would keep its random initial bias, where ``dimod`` reads the same mapping as a
            bias of zero; to set the biases of some edges only, call :meth:`set_quadratic` on
            the model.
        init_beta (float): The inverse temperature :math:`\beta_0` at which the model starts, in
            units of its critical inverse temperature. It sets the standard deviations of the
            random initial quadratic biases (see above); ``0`` initializes them to zero. Finite
            and not negative. Defaults to 0.25.
        generator (torch.Generator, optional): The generator of the random initial quadratic
            biases, on the CPU, where the model is built. One standard normal number per edge is
            drawn from it whatever ``init_beta`` and ``quadratic`` are, so the stream that a
            generator continues afterwards does not depend on them. Defaults to ``None``,
            PyTorch's global generator.

    Raises:
        TypeError: If ``generator`` is given and is not a :class:`torch.Generator`, for example
            a seed.
        ValueError: If ``nodes`` contains duplicates, an edge references an unknown node, an edge
            is a self-loop or a duplicate, a hidden node is not a node of the model, a mapping
            given as ``linear`` or ``quadratic`` does not name every node or every edge, or
            ``init_beta`` is negative or not finite.

    Attributes:
        linear (torch.nn.Parameter): The linear biases, of shape ``(n_nodes,)``.
        quadratic (torch.nn.Parameter): The quadratic biases of the edges, of shape
            ``(n_edges,)`` and in the order of :attr:`edges`.
        visible_idx (torch.Tensor): Indices of the visible units, in the order of the columns
            of observations.
        hidden_idx (torch.Tensor): Indices of the hidden units.
        hidden_nodes (tuple[Hashable, ...]): The hidden nodes, in the order of
            :attr:`hidden_idx`: their order in ``nodes``, whatever order they were given in.
        graph_json (torch.Tensor): The record of the graph that a checkpoint carries: the JSON
            text ``{"nodes": [...], "edges": [[u, v], ...], "hidden_nodes": [...]}``, one byte
            per entry of a ``torch.uint8`` buffer, so that the state holds tensors only. A
            tuple label is written as a list, and a label that JSON cannot hold as
            ``{"repr": repr(label)}``: such labels are compared by their ``repr``, which must
            then be the same in the process that saves and in the one that loads.
            ``json.loads(bytes(model.graph_json.tolist()))`` reads the record.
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
        init_beta: float = 0.25,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__(nodes, edges)
        if not (math.isfinite(init_beta) and init_beta >= 0):
            raise ValueError(
                "`init_beta` must be finite and not negative (0 starts every bias at zero), got "
                f"{init_beta}."
            )
        if generator is not None and not isinstance(generator, torch.Generator):
            raise TypeError(
                "`generator` must be a torch.Generator, for example "
                f"torch.Generator().manual_seed(0), got {type(generator).__name__}."
            )

        # Standard deviation beta_0 / (deg(u) deg(v))^(1/4): the model starts at beta_0 times
        # its critical inverse temperature (see the class docstring)
        degrees = self.degrees().to(torch.get_default_dtype())
        quadratic_std = init_beta / (degrees[self.edge_idx_i] * degrees[self.edge_idx_j]) ** 0.25
        self.linear = torch.nn.Parameter(torch.zeros(self.n_nodes))
        self.quadratic = torch.nn.Parameter(
            torch.randn(self.n_edges, generator=generator) * quadratic_std
        )

        hidden_nodes = () if hidden_nodes is None else tuple(hidden_nodes)
        hidden_set = set(hidden_nodes)
        if len(hidden_set) != len(hidden_nodes):
            raise ValueError("`hidden_nodes` contains duplicate entries.")
        unknown = hidden_set.difference(self.nodes)
        if unknown:
            raise ValueError(f"Hidden nodes {list(unknown)!r} are not nodes of the model.")
        # In the order of the nodes, like hidden_idx: hidden_nodes[k] is the node of the column
        # hidden_idx[k], whatever order the caller listed the hidden nodes in
        self.hidden_nodes = tuple(node for node in self.nodes if node in hidden_set)
        is_hidden = torch.tensor([v in hidden_set for v in self.nodes], dtype=torch.bool)
        self.register_buffer("visible_idx", torch.nonzero(~is_hidden).flatten(), persistent=False)
        self.register_buffer("hidden_idx", torch.nonzero(is_hidden).flatten(), persistent=False)
        self.connected_hidden = bool(
            (is_hidden[self.edge_idx_i] & is_hidden[self.edge_idx_j]).any()
        )
        self.connected_visible = bool(
            (~is_hidden[self.edge_idx_i] & ~is_hidden[self.edge_idx_j]).any()
        )
        # What the positions of the biases mean, saved with them (see the class docstring)
        as_json = {node: _label_to_json(node) for node in self.nodes}
        graph = {
            "nodes": list(as_json.values()),
            "edges": [[as_json[u], as_json[v]] for u, v in self.edges],
            "hidden_nodes": [as_json[node] for node in self.hidden_nodes],
        }
        self.register_buffer("graph_json", _encode_graph(graph))

        # The setters refuse a key that is not a node or an edge; a mapping must also be complete
        if linear is not None:
            self.set_linear(linear)
            self._require_every_entry(linear, "linear")
        if quadratic is not None:
            self.set_quadratic(quadratic)
            self._require_every_entry(quadratic, "quadratic")

    def _require_every_entry(self, biases: Mapping | torch.Tensor, name: str) -> None:
        """Raise if a mapping given to the constructor as ``linear`` or ``quadratic`` leaves a
        node or an edge out.

        The setters update the entries that a mapping names and keep the others. In the
        constructor the others are initial values, random ones for the quadratic biases, where
        ``dimod`` reads the same mapping as zeros: a mapping that is not complete is refused.
        """
        if isinstance(biases, torch.Tensor):
            return
        if name == "linear":
            unit, items = "node", self.nodes
            named = {self.node_to_idx[node] for node in biases}
        else:
            unit, items = "edge", self.edges
            named = {self.edge_to_idx[tuple(edge)] for edge in biases}
        missing = [item for idx, item in enumerate(items) if idx not in named]
        if missing:
            shown = ", ".join(repr(item) for item in missing[:3])
            raise ValueError(
                f"The `{name}` mapping names {len(named)} of the {len(items)} {unit}s; missing: "
                f"{shown}{', ...' if len(missing) > 3 else ''}. A mapping given to the "
                f"constructor must name every {unit}: one left out would keep its initial bias. "
                f"To change some biases only, call `set_{name}` on the constructed model."
            )

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, n_hidden={self.n_hidden}"

    # ------------------------------------------------------------------ checkpoints --------------

    def _load_from_state_dict(self, state_dict: Mapping[str, Any], prefix: str, *args) -> None:
        """Compare the graph that a checkpoint carries with this model's own before any tensor of
        the model is copied. :meth:`~torch.nn.Module.load_state_dict` calls this for every
        module of the tree it loads, so the comparison also runs for a model inside a sampler or
        a network; ``prefix`` is the path of the model in that tree.

        Raises:
            ValueError: If the checkpoint was saved for other nodes, edges or hidden nodes.
        """
        key = prefix + "graph_json"
        if key in state_dict:
            self._check_graph(state_dict[key])
        elif any(prefix + name in state_dict for name in ("linear", "quadratic")):
            warnings.warn(
                "This checkpoint holds no record of its graph (no `graph_json`), as one written "
                "before the record existed: its biases are loaded by position, in the order of "
                "this model's nodes and edges. Make sure that it was saved by a model with the "
                "same nodes, edges and hidden nodes, in the same order.",
                UserWarning,
                stacklevel=4,
            )
        # The record that is copied is this model's own: equal lists may be written in other
        # bytes, and a checkpoint without the record is not an incomplete one
        super()._load_from_state_dict({**state_dict, key: self.graph_json}, prefix, *args)

    def _check_graph(self, encoding: torch.Tensor) -> None:
        """Raise unless a checkpoint's record of its graph lists this model's nodes, edges and
        hidden nodes, in this model's order. The two endpoints of an edge may be swapped."""
        own = self.graph_json
        if (
            isinstance(encoding, torch.Tensor)
            and (encoding.dtype, encoding.shape) == (own.dtype, own.shape)
            and torch.equal(encoding.to(own.device), own)
        ):
            return  # the same text: nothing to decode
        saved, own = _decode_graph(encoding), _decode_graph(own)
        for name in _GRAPH_LISTS:
            theirs, ours = saved[name], own[name]
            position = next(
                (
                    k for k, (a, b) in enumerate(zip(theirs, ours))
                    if a != b and not (name == "edges" and a == b[::-1])
                ),
                None if len(theirs) == len(ours) else min(len(theirs), len(ours)),
            )
            if position is not None:
                labels = [
                    _label_from_json(entries[position]) if position < len(entries) else "nothing"
                    for entries in (theirs, ours)
                ]
                raise ValueError(
                    f"The checkpoint was saved for a model with other {name.replace('_', ' ')}: at "
                    f"position {position} it holds {labels[0]} where this model holds "
                    f"{labels[1]} (the checkpoint lists {len(theirs)}, this model {len(ours)}). "
                    f"Biases are stored by position, so nothing of the model was loaded. Build "
                    f"the model with the nodes, edges and hidden nodes of the checkpoint, in "
                    f"their order."
                )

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

    def forward(self, spins: torch.Tensor) -> torch.Tensor:
        """The energies of spins under the model's own biases: ``model(spins)`` is
        ``model.energy(spins)``.

        Args:
            spins (torch.Tensor): Spins of shape (..., N) where N denotes the number of
                variables in the model: a floating tensor of ``-1`` and ``+1``, converted to the
                dtype of the biases when it has another floating dtype.

        Raises:
            TypeError: If ``spins`` is not a tensor.
            ValueError: If ``spins`` does not have a floating dtype or one column per node, or
                holds a value other than ``-1`` and ``+1``.

        Returns:
            torch.Tensor: Energies of shape (...,).
        """
        return self.energy(spins)

    def free_energy(self, spins: torch.Tensor, beta: float | torch.Tensor = 1.0) -> torch.Tensor:
        r"""Free energies of observations: the energies of the visible units with the hidden
        units summed out.

        For observations :math:`v` of the visible units and hidden units :math:`u`,

        .. math::

            F_\beta(v) = -\log \sum_u \exp\{-\beta E(v, u)\}
            = \beta \Big( \sum_{i} h_i v_i + \sum_{(i, j)} J_{ij} v_i v_j \Big)
            - \sum_a \log 2 \cosh\big(\beta\, h^{\text{eff}}_a(v)\big),
            \qquad h^{\text{eff}}_a(v) = h_a + \sum_i J_{ia} v_i,

        where :math:`i, j` run over the visible units and their edges, :math:`a` over the hidden
        units, and :math:`h^{\text{eff}}_a` is the effective field of hidden unit :math:`a` (see
        :meth:`effective_field`). The sum over the hidden units is exact when no two of them are
        adjacent, since they are then independent of each other given the visible units. The
        distribution of the visible units is :math:`P(v) = \exp\{-F_1(v)\} / Z` with the
        partition function :math:`Z` of the model, so the log likelihood of an observation is
        ``-model.free_energy(v)`` minus :math:`\log Z` (see
        :func:`~dwave.plugins.torch.samplers.annealed_importance_sampling`), and the difference
        of two free energies is a log ratio of probabilities that needs no :math:`\log Z`. The
        free energy of a fully visible model is :math:`\beta` times its energy.

        The free energy is differentiable with respect to the biases and the observations. Its
        gradient with respect to the biases is the expectation, over the hidden units given the
        observation, of the gradient of the energy, which is what :meth:`quasi_objective` uses.

        Args:
            spins (torch.Tensor): Observations of shape (..., V) where V is the number of
                visible units, in the order of :attr:`visible_idx`: a floating tensor of ``-1``
                and ``+1``, converted to the dtype of the biases when it has another floating
                dtype.
            beta (float | torch.Tensor): Inverse temperature, finite and not negative; a tensor
                must broadcast against the leading dimensions (...) of ``spins``. Defaults to 1.

        Raises:
            TypeError: If ``spins`` is not a tensor.
            ValueError: If two hidden units are adjacent; ``spins`` does not have a floating
                dtype or one column per visible unit, or holds a value other than ``-1`` and
                ``+1``; ``beta`` is negative, is not finite or does not broadcast against the
                leading dimensions of ``spins``; or a bias of the model is not finite.

        Returns:
            torch.Tensor: Free energies of shape (...).
        """
        self._require_summable_hidden_units()
        linear, quadratic = self.resolve_biases()
        self._validate_observations(spins, "spins")
        beta = torch.as_tensor(beta, dtype=linear.dtype, device=linear.device)
        invalid = ~(beta.detach().isfinite() & (beta.detach() >= 0))
        if bool(invalid.any()):
            raise ValueError(
                "beta must hold finite inverse temperatures that are not negative; "
                f"{int(invalid.sum())} of {beta.numel()} are negative, NaN or infinite."
            )
        try:
            torch.broadcast_shapes(beta.shape, spins.shape[:-1])
        except RuntimeError:
            raise ValueError(
                f"beta, of shape {tuple(beta.shape)}, must broadcast against the leading "
                f"dimensions {tuple(spins.shape[:-1])} of spins."
            ) from None
        return self._free_energy(spins.to(linear.dtype), beta, self.quadratic_matrix(quadratic))

    def _require_summable_hidden_units(self) -> None:
        """Raise if two hidden units are adjacent, so that no closed form sums them out."""
        if self.connected_hidden:
            raise ValueError(
                "The hidden units are summed out in closed form only if no two of them are "
                "adjacent; this model has edges between hidden units. Complete observations "
                "with samples of the hidden units instead (the `complete` method of a sampler)."
            )

    def _validate_observations(self, spins: torch.Tensor, name: str) -> None:
        """Raise unless ``spins`` holds observations: a floating tensor of ``-1`` and ``+1``
        with one column per visible unit."""
        if isinstance(spins, torch.Tensor) and spins.ndim and spins.shape[-1] != self.n_visible:
            raise ValueError(
                f"{name} must have one column per visible unit: expected trailing dimension "
                f"{self.n_visible} (number of visible units), got shape {tuple(spins.shape)}."
            )
        validate_spins(spins, name, dim=self.n_visible)

    def _free_energy(
        self, spins: torch.Tensor, beta: float | torch.Tensor, matrix: torch.Tensor
    ) -> torch.Tensor:
        """The free energies of observations that the caller has checked, in the dtype of the
        biases: the blocks of the biases and of their coupling matrix that belong to the visible
        and to the hidden units, handed to the functions of
        :mod:`dwave.plugins.torch.functional`."""
        visible, hidden = self.visible_idx, self.hidden_idx
        # The couplings among the visible units, and those from the visible to the hidden units
        lateral = matrix[visible.unsqueeze(-1), visible] if self.connected_visible else None
        energy = functional.energy(spins, self.linear[visible], lateral)
        to_hidden = matrix[visible.unsqueeze(-1), hidden]
        fields = functional.effective_field(spins, self.linear[hidden], to_hidden)
        return functional.free_energy(energy, fields, beta)

    # ------------------------------------------------------------------ learning -----------------

    def quasi_objective(self, *, data: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
        """A quasi-objective function whose gradients are the gradients of the negative log
        likelihood.

        The objective is the difference between the mean energy of the data and the mean energy
        of samples of the model. Its gradient with respect to the linear and quadratic biases
        is the difference of the :meth:`moments` of data and samples, i.e. the gradient of the
        negative log likelihood. The objective is differentiable with respect to ``data`` as
        well, which lets gradients flow into an encoder that produces the data (see
        :func:`~dwave.plugins.torch.nn.functional.pseudo_kl_divergence_loss`). The two
        arguments are given by keyword, so that no call swaps them.

        Only the gradient of the objective has a meaning. Its value is not a likelihood, since
        the partition function is missing from it, and it does not measure the progress of
        training: compare the :meth:`moments` of the data with those of fresh samples of the
        model instead. The data term is a mean over the batch that is given. The model term is
        a Monte Carlo estimate, whose noise shrinks as the number of samples grows, and the
        gradient is an unbiased estimate of the gradient of the negative log likelihood only if
        ``samples`` follow the current distribution of the model: Markov chains that persist
        between steps lag behind biases that change at every step, and the samples of a quantum
        annealer follow the model approximately at best.

        Either argument holds complete configurations, with one column per node, or, for a
        model with hidden units, observations of the visible units, with one column per visible
        node in the order of :attr:`visible_idx`. Observations enter with their
        :meth:`free_energy`, the energy with the hidden units summed out, whose gradient is the
        expectation of the sufficient statistics over the hidden units given the observation:
        exactly the positive phase of the likelihood gradient for the data, and for samples of
        the model the same negative phase as their complete configurations give, at a lower
        variance. This requires that no two hidden units are adjacent:

        .. code-block:: python

            # batch: observations of shape (batch_size, n_visible)
            model.quasi_objective(data=batch, samples=sampler.sample()).backward()

        When hidden units are adjacent, complete the data with samples of the hidden units drawn
        by the ``complete`` method of a :class:`~dwave.plugins.torch.samplers.TorchSampler`:

        .. code-block:: python

            completed = sampler.complete(batch, sweeps=5)
            model.quasi_objective(data=completed, samples=sampler.sample()).backward()

        The data term is then a Monte Carlo estimate as well, and it is only as good as the
        conditional samples. A :class:`~dwave.plugins.torch.samplers.BlockSampler` draws them
        with a short Markov chain: it starts from random hidden spins and makes the ``sweeps``
        sweeps that the call states, with the visible spins held fixed. Hidden units that are
        adjacent need several sweeps.

        The value depends on the form of each argument, although the expected gradient does
        not. Complete configurations contribute their mean energy. Observations contribute
        their mean free energy, which is lower than the energy of any completion of them. On
        average over hidden spins drawn from the model given the observation, it is lower by
        the entropy of those hidden spins. Values computed from different forms are therefore
        not comparable. With complete configurations in both arguments, the value equals
        ``linear @ linear.grad + quadratic @ quadratic.grad`` once ``backward`` has run. It then
        estimates the derivative of the negative log likelihood with respect to a common scale
        of all biases, which is an inverse temperature.

        Moments that were computed once, such as those of data that do not change, enter the
        same objective as ``model.moments(data) @ torch.cat([model.linear, model.quadratic])``,
        the mean energy of the data.

        Args:
            data (torch.Tensor): Data, as a floating tensor: complete configurations of shape
                (..., N) where N denotes the number of variables in the model, or observations
                of shape (..., V) where V is the number of visible units. All leading dimensions
                are averaged over. Entries may be expectations of spins, so any value from
                ``-1`` to ``+1`` is accepted, except that a tensor of only 0s and 1s is refused
                as bits.
            samples (torch.Tensor): Samples of the model, of shape (..., N) or (..., V): a
                floating tensor of ``-1`` and ``+1``. All leading dimensions are averaged over.
                Either argument is converted to the dtype of the biases when it has another
                floating dtype, which is exact for ``-1`` and ``+1``.

        Raises:
            TypeError: If an argument is not a tensor, or is given by position.
            ValueError: If an argument does not have a floating dtype or holds no configuration;
                its trailing dimension is neither the number of nodes nor the number of visible
                units; observations of the visible units are given and two hidden units are
                adjacent; ``samples`` holds a value other than ``-1`` and ``+1``; ``data``
                holds a value outside ``[-1, 1]``, one that is not finite, or only 0s and 1s; or
                a bias of the model is not finite.

        Returns:
            torch.Tensor: Scalar difference between the mean energies of data and samples.
        """
        _, quadratic = self.resolve_biases()
        matrix = self.quadratic_matrix(quadratic)  # built once for the two terms
        data_term = self._mean_energy(data, "data", validate_soft_spins, matrix)
        return data_term - self._mean_energy(samples, "samples", validate_spins, matrix)

    def _mean_energy(
        self, spins: torch.Tensor, name: str, validate: Callable, matrix: torch.Tensor
    ) -> torch.Tensor:
        """The mean energy of complete configurations, or the mean free energy of observations
        of the visible units of a model with hidden units.

        Args:
            spins (torch.Tensor): Complete configurations or observations, told apart by their
                trailing dimension.
            name (str): How the error messages name ``spins``.
            validate (Callable): The check of :mod:`dwave.plugins.torch.spins` that ``spins``
                must pass: that of spins, or that of soft spins.
            matrix (torch.Tensor): The coupling matrix of the model's quadratic biases.
        """
        width = self.n_nodes
        if self.n_hidden and isinstance(spins, torch.Tensor) and spins.ndim:
            if spins.shape[-1] == self.n_visible:
                self._require_summable_hidden_units()
                width = self.n_visible
            elif spins.shape[-1] != self.n_nodes:
                raise ValueError(
                    f"{name} must hold complete configurations, with trailing dimension "
                    f"{self.n_nodes} (number of nodes), or observations, with trailing dimension "
                    f"{self.n_visible} (number of visible units), got shape {tuple(spins.shape)}."
                )
        validate(spins, name, dim=width)
        if spins.numel() == 0:
            raise ValueError(
                f"{name} must hold at least one configuration to average over, got shape "
                f"{tuple(spins.shape)}."
            )
        spins = spins.to(self.linear.dtype)
        if width == self.n_nodes:
            return functional.energy(spins, self.linear, matrix).mean()
        return self._free_energy(spins, 1.0, matrix).mean()

    # ------------------------------------------------------------------ hidden units -------------

    def pad_visible(self, spins: torch.Tensor) -> torch.Tensor:
        """Embeds observations of the visible units into the full node order, marking hidden
        units with ``torch.nan``.

        Args:
            spins (torch.Tensor): Observations of shape (..., V) where V is the number of
                visible units, in the order of :attr:`visible_idx`: a floating tensor of ``-1``
                and ``+1``.

        Raises:
            TypeError: If ``spins`` is not a tensor.
            ValueError: If ``spins`` does not have a floating dtype or one column per visible
                unit, or holds a value other than ``-1`` and ``+1``.

        Returns:
            torch.Tensor: A (..., N) tensor with ``spins`` at :attr:`visible_idx` and
            ``torch.nan`` at :attr:`hidden_idx`, in the dtype of ``spins``.
        """
        self._validate_observations(spins, "spins")
        padded = torch.full(
            (*spins.shape[:-1], self.n_nodes), torch.nan, dtype=spins.dtype, device=spins.device
        )
        padded[..., self.visible_idx] = spins
        return padded

    def conditional_expectation(self, spins: torch.Tensor) -> torch.Tensor:
        r"""Exact conditional expectations of unknown spins given the observed spins.

        Entries of ``spins`` equal to ``torch.nan`` are unknown. Provided that no two unknown
        spins are adjacent, an unknown spin :math:`s_k` interacts with observed spins only, so
        its conditional distribution is determined by its effective field
        :math:`h^{\text{eff}}_k` (see :meth:`effective_field`) and its conditional expectation
        is :math:`-\tanh(h^{\text{eff}}_k)`. For a model with hidden units,
        ``model.conditional_expectation(model.pad_visible(observations))`` yields the
        expectations of the hidden units given the data, provided that the hidden units are
        disconnected from each other (see :attr:`connected_hidden`). The condition is on the
        unknown spins of each row and not on the model: a row may leave one of two adjacent
        hidden units unknown, or nothing at all.

        The expectations are constants to autograd, i.e. they are not differentiated with respect
        to the parameters. This is what :meth:`quasi_objective` requires: the positive-phase
        statistics are expectations of the sufficient statistics under the conditional
        distribution, and the gradient of the negative log likelihood is obtained by holding these
        expectations fixed. The observed entries of ``spins`` are returned as they are and
        remain differentiable.

        Args:
            spins (torch.Tensor): Spins of shape (..., N) where N denotes the number of
                variables in the model: a floating tensor of ``-1`` and ``+1``, in which
                ``torch.nan`` marks unknown spins. It is converted to the dtype of the biases
                when it has another floating dtype.

        Raises:
            TypeError: If ``spins`` is not a tensor.
            ValueError: If two unknown spins are adjacent in some row of ``spins``, or ``spins``
                does not have a floating dtype or one column per node, or holds a value other
                than ``-1``, ``+1`` and ``torch.nan``.

        Returns:
            torch.Tensor: A tensor of shape (..., N) holding the observed spins and the
            conditional expectations of the unknown spins, in the dtype of the biases.
        """
        with torch.no_grad():
            # The call checks the spins: a floating tensor of -1, +1 and nan
            field = self.effective_field(spins)
            unknown = torch.isnan(spins)
            if self._unknown_are_adjacent(unknown):
                raise ValueError(
                    "Exact conditional expectations require that no two unknown spins are "
                    "adjacent; with hidden units, the hidden units must be disconnected from "
                    "each other."
                )
        return torch.where(unknown, -torch.tanh(field), spins.to(field.dtype))

    def _unknown_are_adjacent(self, unknown: torch.Tensor) -> bool:
        """Whether some row of ``unknown`` marks both endpoints of an edge.

        Observations padded with :meth:`pad_visible` leave only hidden units unknown. When no
        edge joins two hidden units, as in a restricted Boltzmann machine, the answer is then
        no, and no edge is read. Otherwise only an edge whose two endpoints are unknown
        somewhere in the batch can join two unknown spins of one row, so the rows are checked on
        those edges alone.

        Args:
            unknown (torch.Tensor): Boolean tensor of shape (..., N) marking the unknown spins.

        Returns:
            bool: Whether two unknown spins of some row are adjacent.
        """
        somewhere = unknown.reshape(-1, self.n_nodes).any(0)
        if not (self.connected_hidden or somewhere[self.visible_idx].any()):
            return False  # every unknown spin is a hidden unit, and no edge joins two of those
        candidates = somewhere[self.edge_idx_i] & somewhere[self.edge_idx_j]
        if not candidates.any():
            return False
        idx_i, idx_j = self.edge_idx_i[candidates], self.edge_idx_j[candidates]
        return bool((unknown[..., idx_i] & unknown[..., idx_j]).any())
