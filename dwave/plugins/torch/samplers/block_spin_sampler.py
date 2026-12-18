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

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Hashable, Iterable
from typing import Literal

import networkx as nx
import torch

from dwave.plugins.torch import functional
from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.samplers.base import TorchSampler
from dwave.plugins.torch.spins import validate_spins

__all__ = ["BlockSampler"]


def _positive_int(value: object, name: str) -> int:
    """The count ``value`` of the argument ``name`` as an ``int``.

    Raises:
        ValueError: If ``value`` is not an integer of at least 1.
    """
    try:
        count = operator.index(value)
    except TypeError:
        count = 0
    if count < 1:
        raise ValueError(f"`{name}` should be a positive integer, got {value!r}.")
    return count


def _inverse_temperature(beta: object) -> float:
    """The inverse temperature ``beta`` of a block sampler as a ``float``.

    Raises:
        TypeError: If ``beta`` is not one real number: a list, a tuple, a tensor or an array
            with a dimension, or anything else that ``float`` does not convert.
        ValueError: If ``beta`` is negative or not finite.
    """
    # A tensor or an array says how many dimensions it has, and one without any is a number.
    # Anything else that can be iterated (a list, a tuple, a range, a string) is not
    dimensions = getattr(beta, "ndim", None)
    several = dimensions > 0 if isinstance(dimensions, int) else isinstance(beta, Iterable)
    try:
        value = None if several else float(beta)
    except (TypeError, ValueError):
        value = None
    if value is None:
        try:
            got = f"a {type(beta).__name__} of {len(beta)} values"
        except TypeError:
            got = f"a {type(beta).__name__}"
        raise TypeError(
            "`beta` should be one real number, the inverse temperature of every sweep, got "
            f"{got}. A BlockSampler samples at one inverse temperature; a ladder of several "
            "belongs to ParallelTemperingSampler, as its `betas`."
        )
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(
            f"`beta` should be a finite inverse temperature that is not negative, got {value!r}."
        )
    return value


class BlockSampler(TorchSampler):
    r"""A block-spin update sampler for Ising models on a graph.

    The nodes of the graph are partitioned into blocks (colour classes) such that no edge
    connects two nodes of the same block. Given all other spins, the spins of a block are
    conditionally independent, so a whole block is updated at once from its effective fields
    :math:`h^{\text{eff}} = h + s J_{\text{sym}}`, a single dense matrix product per block. The
    sweep itself is :func:`~dwave.plugins.torch.functional.block_gibbs_sweep_`, the one sweep of
    the package, which this class runs on chains that it keeps and on inputs that it checks.

    The sampler has one inverse temperature, ``beta``, and makes every sweep of every call at
    it. A sweep at :math:`\beta` leaves the distribution proportional to :math:`e^{-\beta E}`
    unchanged, :math:`E` being the energy under the biases, so the default of 1 samples the
    biases as they are. There are three calls, and they differ in where their chains start.

    * :meth:`sample` without spins advances ``num_chains`` *persistent* Markov chains, held in
      :attr:`state`, by ``sweeps`` sweeps, one when the keyword is left out, and returns them.
      It samples the biases that the bound module holds: the parameters of a
      :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, or the ``linear``
      and ``quadratic`` tensors of any other graph module.
    * :meth:`sample` with partially observed spins draws the unknown spins given the observed
      ones, under the same biases.
    * :meth:`sample_biases` samples a batch of Ising models given by their biases on the same
      graph, with one matrix product per block for the whole batch. It is available whatever
      the sampler is bound to, for example an :class:`~dwave.plugins.torch.nn.Ising` layer.

    ``sweeps`` is the number of sweeps that a call makes, in each of the three and in
    :meth:`ParallelTemperingSampler.sample
    <dwave.plugins.torch.samplers.ParallelTemperingSampler.sample>` alike. The last two calls
    start new chains from random spins at every call and leave the persistent chains
    untouched. A chain from a random start follows the distribution only after enough sweeps,
    so these two require the keyword, which has no default there. They take no start of the
    caller's. Where a distribution has well-separated modes, such chains settle in the modes by
    where they start, not by the probabilities of the modes: a statistic that no longer changes
    with more sweeps can then still be wrong.

    The chains are correct in the limit of many sweeps only. The number of sweeps that chains
    need to forget their initial states depends on the model and is not known in advance, and
    chains rarely cross between well-separated modes of a distribution, for which
    :class:`~dwave.plugins.torch.samplers.ParallelTemperingSampler` exists. Every call reads the
    current biases of the model, so persistent chains follow a model that is being trained,
    which is known as persistent contrastive divergence. They lag behind it, however: after the
    biases have changed, the chains still hold samples of the earlier model, and a gradient
    estimated from them is unbiased only if they follow the model's current distribution.

    Both updates leave the Boltzmann distribution at the sampler's inverse temperature
    unchanged: chains that follow it keep following it. They differ in whether chains reach it.
    The Gibbs update draws every spin of a block from its distribution given the other spins,
    and chains swept at a finite inverse temperature converge to its Boltzmann distribution.
    The Metropolis update proposes to flip every spin of a block; it always accepts a flip that
    does not raise the energy, and one that raises it by :math:`\Delta` with probability
    :math:`e^{-\beta \Delta}`. Where the effective fields are weak it accepts nearly every flip,
    so the spins alternate from sweep to sweep instead of settling. With zero biases, or at
    inverse temperature 0, they alternate forever and the chains never converge. A Metropolis
    update does not draw a spin from its distribution given the others either, so where one
    Gibbs sweep is exact (see :meth:`sample`), a Metropolis sweep is not. Sample with the Gibbs
    update, the default.

    Args:
        model (GraphIndex): The model to sample from, or the graph module (for example an Ising
            layer) on whose graph explicit biases are sampled.
        colouring (Callable[[Hashable], Hashable], optional): A function mapping every node of
            ``model`` to its colour; nodes of one colour form a block and adjacent nodes must
            have different colours. If ``None``, a greedy colouring is computed. Defaults to
            ``None``.
        num_chains (int): Number of persistent Markov chains to run in parallel. Defaults to 1.
        beta (float): The inverse temperature of the sampler: one real number, finite and not
            negative, at which every sweep of every call is made, on the persistent chains, on
            partially observed spins and on explicit biases alike. At 1 the sampler samples
            the biases as they are; at another value it samples them multiplied by ``beta``,
            which is another distribution than the model's. A ladder of several inverse
            temperatures is not this argument: replicas that run side by side and exchange
            their chains are a :class:`~dwave.plugins.torch.samplers.ParallelTemperingSampler`.
            Defaults to 1.
        proposal_acceptance_criteria (Literal["Gibbs", "Metropolis"]): The rule by which a
            block update accepts or rejects the spins it proposes. Defaults to "Gibbs".
        initial_states (torch.Tensor, optional): A floating-point tensor of ``±1`` values of
            shape ``(num_chains, model.n_nodes)`` holding the initial states of the Markov
            chains, which are copied and converted to the dtype of the model's biases. If
            ``None``, initial states are drawn uniformly at random. Defaults to ``None``.
        seed (int, optional): Seed of the sampler's private random number generator, which draws
            the initial states and every later sample (see :meth:`generator`). If ``None``, the
            global PyTorch generator is used. The generator is not part of
            :meth:`~torch.nn.Module.state_dict`: a sampler restored from a checkpoint holds the
            saved chains and starts the stream of its own seed anew, so it does not continue
            the draws of the sampler that was saved. Defaults to ``None``.

    Raises:
        TypeError: If ``beta`` is not one real number (a list, a tuple, a tensor of several
            values and a ladder are refused), or ``initial_states`` is not a tensor.
        ValueError: If ``num_chains`` is not a positive integer, the acceptance criterion is
            unknown, ``beta`` is negative or not finite, ``colouring`` is not a proper
            colouring, ``initial_states`` has an integer or boolean dtype, the wrong shape or
            non-spin values, or a bias that the model holds is not finite.

    Attributes:
        state (torch.Tensor): Buffer holding the current states of the persistent Markov chains,
            of shape ``(num_chains, n_nodes)``.
        beta (float): The inverse temperature of every sweep.
        proposal_acceptance_criteria (str): The proposal acceptance criterion, ``"Gibbs"`` or
            ``"Metropolis"``.
    """

    def __init__(
        self,
        model: GraphIndex,
        colouring: Callable[[Hashable], Hashable] | None = None,
        num_chains: int = 1,
        beta: float = 1.0,
        proposal_acceptance_criteria: Literal["Gibbs", "Metropolis"] = "Gibbs",
        initial_states: torch.Tensor | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(model)

        num_chains = _positive_int(num_chains, "num_chains")
        criterion = str(proposal_acceptance_criteria).title()
        if criterion not in ("Gibbs", "Metropolis"):
            raise ValueError(
                'Proposal acceptance criterion should be one of "Gibbs" or "Metropolis".'
            )
        self.proposal_acceptance_criteria = criterion
        self.beta = _inverse_temperature(beta)
        self._seed = None if seed is None else int(seed)
        # One CPU generator draws the initial states and seeds every other draw (see generator)
        self._generator = None if seed is None else torch.Generator().manual_seed(self._seed)
        self._device_generator: torch.Generator | None = None

        # The blocks are consecutive slices of the node indices sorted by colour. The indices
        # are a (non-persistent) buffer so that the blocks live on the device of the model.
        block_idx, self._block_ptr = self._partition_nodes(colouring)
        self.register_buffer("_block_idx", block_idx, persistent=False)

        initial_states = self._prepare_initial_states(num_chains, initial_states)
        try:  # the chains take the dtype and the device of the biases that the module holds
            linear, _ = model.resolve_biases()
        except TypeError:  # a graph module without biases of its own, for `sample_biases`
            initial_states = initial_states.to(model.edge_idx_i.device)
        else:
            initial_states = initial_states.to(linear)
        self.register_buffer("state", initial_states)

    # ------------------------------------------------------------------ setup --------------------

    @staticmethod
    def _monochromatic_edges(
        model: GraphIndex, colour_idx: torch.Tensor
    ) -> list[tuple[Hashable, Hashable]]:
        """The edges of ``model`` whose endpoints have the same colour.

        Args:
            model (GraphIndex): The graph module.
            colour_idx (torch.Tensor): The colour of every node, shape ``(n_nodes,)``, on the CPU.

        Returns:
            list[tuple[Hashable, Hashable]]: The offending edges, in the order of ``model.edges``.
        """
        same = colour_idx[model.edge_idx_i.cpu()] == colour_idx[model.edge_idx_j.cpu()]
        return [model.edges[k] for k in same.nonzero().flatten().tolist()]

    def _partition_nodes(
        self, colouring: Callable[[Hashable], Hashable] | None
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Partition the node indices into blocks of equal colour, ordered by colour.

        Args:
            colouring (Callable[[Hashable], Hashable], optional): See the class docstring.

        Raises:
            ValueError: If two adjacent nodes have the same colour.

        Returns:
            tuple[torch.Tensor, tuple[int, ...]]: The node indices sorted by colour, and the
            offsets at which the blocks start and end (one more than the number of blocks).
        """
        model = self.model
        if colouring is None:
            graph = nx.Graph()
            graph.add_nodes_from(model.nodes)
            graph.add_edges_from(model.edges)
            colour_of = nx.greedy_color(graph, strategy="largest_first")
            colours = [colour_of[node] for node in model.nodes]
        else:
            colours = [colouring(node) for node in model.nodes]

        keys = list(dict.fromkeys(colours))
        try:
            keys = sorted(keys)
        except TypeError:
            keys = sorted(keys, key=repr)
        colour_index = {colour: k for k, colour in enumerate(keys)}
        colour_idx = torch.tensor([colour_index[c] for c in colours], dtype=torch.long)

        offending = self._monochromatic_edges(model, colour_idx)
        if offending:
            raise ValueError(
                "`colouring` is not a valid colouring of the model: the endpoints of the edges "
                f"{offending[:5]}{' ...' if len(offending) > 5 else ''} have the same colour."
            )
        block_idx = torch.argsort(colour_idx, stable=True)
        counts = torch.bincount(colour_idx, minlength=len(keys))
        block_ptr = (0, *torch.cumsum(counts, 0).tolist())
        return block_idx, block_ptr

    def _prepare_initial_states(
        self, num_chains: int, initial_states: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Validate the initial states or draw them uniformly at random.

        Args:
            num_chains (int): Number of chains.
            initial_states (torch.Tensor, optional): A floating-point tensor of ``±1`` values of
                shape ``(num_chains, model.n_nodes)``. If ``None``, random spins are drawn.

        Raises:
            TypeError: If ``initial_states`` is not a tensor.
            ValueError: If ``initial_states`` has an integer or boolean dtype, the wrong shape
                or non-spin values.

        Returns:
            torch.Tensor: The initial states as a floating-point tensor.
        """
        n_nodes = self.model.n_nodes
        if initial_states is None:
            return self._random_spins(num_chains, n_nodes, device="cpu")

        validate_spins(initial_states, "initial_states", dim=n_nodes, ndim=2)
        if initial_states.shape[0] != num_chains:
            raise ValueError(
                "initial_states must hold one row per chain, (num_chains, n_nodes) = "
                f"{(num_chains, n_nodes)}, got shape {tuple(initial_states.shape)}."
            )
        # A copy: the chains are updated in place and must not be the caller's tensor
        return initial_states.detach().to(torch.float32, copy=True)

    # ------------------------------------------------------------------ properties ---------------

    @property
    def partition(self) -> list[torch.Tensor]:
        """The blocks of node indices, one tensor per colour (in sorted colour order)."""
        ptr = self._block_ptr
        return [self._block_idx[start:stop] for start, stop in zip(ptr[:-1], ptr[1:])]

    @property
    def num_chains(self) -> int:
        """Number of persistent Markov chains."""
        return self.state.shape[-2]

    @property
    def seed(self) -> int | None:
        """Seed of the sampler's random number generator, or ``None``."""
        return self._seed

    def generator(self, device: torch.device | str | None = None) -> torch.Generator | None:
        """The sampler's random number generator for draws on ``device``.

        Every draw of a seeded sampler descends from one CPU generator, seeded at construction,
        which also drew the initial states. Draws on the CPU continue its stream. A generator
        for another device is seeded from that stream when the device is first used, so equal
        seeds give equal samples on any one device, and moving the sampler starts a new stream
        derived from the seed instead of replaying it. A sampler that owns this one, such as a
        :class:`~dwave.plugins.torch.samplers.ParallelTemperingSampler`, draws from the same
        generator, so that one seed fixes every draw.

        Args:
            device (torch.device | str, optional): The device of the draws. Defaults to
                ``None``, the device of :attr:`state`.

        Returns:
            torch.Generator | None: The generator to pass as ``generator=`` to a PyTorch draw,
            or ``None`` for a sampler without a seed, which draws from the global generator.
        """
        if self._generator is None:
            return None
        device = self.state.device if device is None else torch.device(device)
        if device.type == "cpu":
            return self._generator
        if self._device_generator is None or self._device_generator.device != device:
            seed = int(torch.randint(2**63 - 1, (), generator=self._generator))
            self._device_generator = torch.Generator(device=device).manual_seed(seed)
        return self._device_generator

    def _random_spins(
        self,
        *shape: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Uniformly random ``±1`` spins of the given shape on ``device``, drawn with the
        sampler's generator for that device (see :meth:`generator`), in ``dtype``.
        """
        spins = torch.randint(0, 2, shape, generator=self.generator(device), device=device)
        return (2 * spins - 1).to(dtype)

    # ------------------------------------------------------------------ updates ------------------

    @torch.no_grad()
    def _metropolis_update(
        self,
        beta: float | torch.Tensor,
        block: torch.Tensor,
        effective_field: torch.Tensor,
        spins: torch.Tensor,
        fixed: torch.Tensor | None = None,
    ) -> None:
        """Performs a Metropolis update of ``block`` in-place.

        Every spin of the block is proposed to flip; a flip that lowers the energy is always
        accepted, otherwise it is accepted with probability ``exp(-beta * delta_energy)``.

        Args:
            beta (float | torch.Tensor): The (scalar) inverse temperature to sample at.
            block (torch.Tensor): Indices of the nodes of one block.
            effective_field (torch.Tensor): Effective fields of the block, shape
                ``(..., len(block))``.
            spins (torch.Tensor): Spins to update, shape ``(..., n_nodes)``.
            fixed (torch.Tensor, optional): Boolean tensor of the shape of ``spins`` that is
                ``True`` where a spin is held at its value. Defaults to ``None``, no spin is
                held.
        """
        current = spins[..., block]
        # A flip changes the energy by minus the energy that it releases
        released = functional.excitation_energies(current, effective_field)
        prob = torch.exp(beta * released).clamp_(max=1.0)
        flip = torch.bernoulli(prob, generator=self.generator(spins.device))
        if fixed is not None:  # a spin that is held does not flip
            flip = flip.masked_fill(fixed[..., block], 0.0)
        spins[..., block] = current * (1.0 - 2.0 * flip)

    @torch.no_grad()
    def _step(
        self,
        beta: float | torch.Tensor,
        spins: torch.Tensor,
        linear: torch.Tensor,
        quadratic_matrix: torch.Tensor,
        clamp_mask: torch.Tensor | None = None,
    ) -> None:
        """Performs one sweep, i.e. a block-spin update of every block, in-place.

        The spins and the biases are those that the calling method has checked: the sweep
        computes on them with :mod:`dwave.plugins.torch.functional`, which checks nothing. A
        Gibbs sweep is :func:`~dwave.plugins.torch.functional.block_gibbs_sweep_`; the
        Metropolis rule is this class's own.

        Args:
            beta (float | torch.Tensor): Inverse temperature to sample at.
            spins (torch.Tensor): Spins to update, shape ``(..., n_nodes)``; for batched biases,
                ``(*batch, M, n_nodes)``. Every entry is ``-1`` or ``+1``, in the dtype of the
                biases.
            linear (torch.Tensor): Linear biases, shape ``(n_nodes,)`` or ``(*batch, n_nodes)``.
            quadratic_matrix (torch.Tensor): The symmetric coupling matrix of the quadratic biases,
                shape ``(n_nodes, n_nodes)`` or ``(*batch, n_nodes, n_nodes)``.
            clamp_mask (torch.Tensor, optional): Boolean tensor of the shape of ``spins`` that is
                ``True`` where spins are held at the values that ``spins`` has there.
        """
        # The biases of a batch of models get a sample dimension, to broadcast against the spins
        linear = linear if linear.ndim == 1 else linear.unsqueeze(-2)
        if self.proposal_acceptance_criteria == "Gibbs":
            functional.block_gibbs_sweep_(
                spins,
                self.partition,
                linear,
                quadratic_matrix,
                beta,
                fixed=clamp_mask,
                generator=self.generator(spins.device),
            )
            return
        for block in self.partition:
            effective_field = functional.effective_field(
                spins, linear, quadratic_matrix, idx=block
            )
            self._metropolis_update(beta, block, effective_field, spins, clamp_mask)

    @torch.no_grad()
    def sample(
        self,
        spins: torch.Tensor | None = None,
        *,
        num_samples: int | None = None,
        sweeps: int | None = None,
    ) -> torch.Tensor:
        """Performs block updates under the biases that the bound module holds, every sweep at
        the inverse temperature :attr:`beta`.

        Without ``spins``, every persistent chain is advanced by ``sweeps`` sweeps, one when
        ``sweeps`` is left out, and the chains are returned. Successive calls continue the same
        chains: ``sample(sweeps=n)`` draws what ``n`` calls of ``sample()`` draw.

        With ``spins``, the ``torch.nan`` entries of ``spins`` are sampled conditioned on its
        ``±1`` entries: ``num_samples`` copies of every row of ``spins`` are initialized with
        random spins at the unobserved entries, swept ``sweeps`` times with the observed spins
        held fixed, and returned. The persistent chains are not modified. If the unobserved
        spins of a row all belong to a single block, one Gibbs sweep yields an exact conditional
        sample, and so it does whenever no two unobserved spins of the row are adjacent.
        Unobserved spins that are adjacent are the state of a Markov chain of ``sweeps`` sweeps
        from a random start, which follows the conditional distribution only approximately:
        give it several sweeps. Under the Metropolis update this holds for all unobserved
        spins, adjacent or not: one Metropolis sweep is not an exact draw.

        Args:
            spins (torch.Tensor, optional): Partially observed spins of shape ``(..., n_nodes)``
                with ``torch.nan`` marking the spins to sample, in a floating dtype; another
                floating dtype than that of the model's biases is converted to it. Defaults to
                ``None``.
            num_samples (int, optional): Number of conditional samples per row of ``spins``.
                Defaults to ``None``, one sample per row. It belongs to conditional sampling:
                without ``spins`` the number of samples is the number of chains.
            sweeps (int, optional): Number of sweeps that the call makes. Without ``spins`` it
                defaults to ``None``, one sweep of the persistent chains. With ``spins`` it is
                required: chains that start from random spins have no sensible default.

        Raises:
            TypeError: If the bound module holds no biases of its own, ``spins`` is not a
                tensor, or ``spins`` is given without ``sweeps``.
            ValueError: If ``num_samples`` is given without ``spins``, ``num_samples`` or
                ``sweeps`` is not a positive integer, ``spins`` has an integer or boolean
                dtype, does not have one column per node or holds an entry other than ``-1``,
                ``+1`` and ``torch.nan``, or a bias of the model is not finite.
            RuntimeError: If the chains and the biases of the model differ in dtype or device,
                because the model was cast or moved after the sampler was built. Cast or move
                the sampler instead, which converts both.

        Returns:
            torch.Tensor: Spins of shape ``(num_chains, n_nodes)`` if ``spins`` is ``None``,
            otherwise of shape ``(..., num_samples, n_nodes)``.
        """
        if spins is not None:
            if sweeps is None:
                raise TypeError(
                    "`sample(spins)` starts the unknown spins of every row from random spins, "
                    "so it needs the number of sweeps they take: pass `sweeps=`. One Gibbs "
                    "sweep is exact when no two unknown spins of a row are adjacent; adjacent "
                    "ones need several."
                )
            num_samples = 1 if num_samples is None else num_samples
            return self._sample_conditional(spins, num_samples, sweeps)
        if num_samples is not None:
            raise ValueError(
                "`num_samples` is the number of conditional samples per row of `spins`. Without "
                "`spins`, the sampler returns its persistent chains, one sample per chain "
                f"({self.num_chains} here): set `num_chains` when constructing the sampler."
            )
        sweeps = 1 if sweeps is None else _positive_int(sweeps, "sweeps")
        linear, quadratic = self.model_biases()
        self.validate_chains(self.state, linear)
        quadratic_matrix = self.model.quadratic_matrix(quadratic)
        for _ in range(sweeps):
            self._step(self.beta, self.state, linear, quadratic_matrix)
        return self.state.clone()

    @torch.no_grad()
    def _sample_conditional(
        self, spins: torch.Tensor, num_samples: int, sweeps: int
    ) -> torch.Tensor:
        """Sample the ``torch.nan`` entries of ``spins`` conditioned on its ``±1`` entries, with
        ``sweeps`` sweeps at :attr:`beta` from random spins at the unobserved entries; see
        :meth:`sample`."""
        num_samples = _positive_int(num_samples, "num_samples")
        sweeps = _positive_int(sweeps, "sweeps")
        linear, quadratic = self.model_biases()
        spins, clamp_mask, batch_shape = self.validate_partial_spins(spins, linear)
        quadratic_matrix = self.model.quadratic_matrix(quadratic)
        spins = spins.repeat_interleave(num_samples, 0)
        clamp_mask = clamp_mask.repeat_interleave(num_samples, 0)

        random_spins = self._random_spins(*spins.shape, device=spins.device, dtype=spins.dtype)
        state = torch.where(clamp_mask, spins, random_spins)
        for _ in range(sweeps):
            self._step(self.beta, state, linear, quadratic_matrix, clamp_mask)
        return state.reshape(*batch_shape, num_samples, self.model.n_nodes)

    @torch.no_grad()
    def sample_biases(
        self, linear: torch.Tensor, quadratic: torch.Tensor, *, sweeps: int, num_samples: int = 1
    ) -> torch.Tensor:
        """Performs block updates on a batch of Ising models given by their biases.

        For every model, ``num_samples`` chains are initialized with random spins and swept
        ``sweeps`` times at the inverse temperature :attr:`beta`; every block is updated for all
        models and chains with a single batched matrix product. The persistent chains are not
        modified.
        Chains from random spins follow the models only after enough sweeps, which is why their
        number has no default: one sweep is exact for a model without couplings alone.

        Args:
            linear (torch.Tensor): Linear biases of shape ``(*batch, n_nodes)``, one model per
                batch element; ``(n_nodes,)`` for a single model.
            quadratic (torch.Tensor): Quadratic biases of the edges of shape
                ``(*batch, n_edges)``, in the order of the graph's edges and in the dtype of
                ``linear``.
            sweeps (int): Number of sweeps of every chain.
            num_samples (int): Number of chains, i.e. samples, per model. Defaults to 1.

        Raises:
            TypeError: If ``linear`` or ``quadratic`` is not a tensor.
            ValueError: If the biases are not finite floating-point tensors of one dtype, have
                inconsistent shapes, or ``num_samples`` or ``sweeps`` is not a positive integer.

        Returns:
            torch.Tensor: Spins of shape ``(*batch, num_samples, n_nodes)``, in the dtype of the
            biases.
        """
        num_samples = _positive_int(num_samples, "num_samples")
        sweeps = _positive_int(sweeps, "sweeps")
        linear, quadratic = self.model.resolve_biases(linear, quadratic)
        linear = linear.detach()
        quadratic_matrix = self.model.quadratic_matrix(quadratic.detach())
        state = self._random_spins(
            *linear.shape[:-1],
            num_samples,
            self.model.n_nodes,
            device=linear.device,
            dtype=linear.dtype,
        )
        for _ in range(sweeps):
            self._step(self.beta, state, linear, quadratic_matrix)
        return state
