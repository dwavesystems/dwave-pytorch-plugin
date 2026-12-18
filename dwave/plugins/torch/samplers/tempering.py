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
r"""Tempered sampling of Boltzmann machines: parallel tempering for samples of the model's own
distribution, and annealed importance sampling for its partition function.

Block-Gibbs chains at unit inverse temperature stay in the mode of the distribution they fell
into, so on a model with well-separated modes the weights of the modes come out wrong, and no
chain of any length gives the partition function. Both problems are solved along a *path* of
distributions between one that is easy to sample and the model. At inverse temperature
:math:`\beta` the spins :math:`s = (v, u)`, visible and hidden, have the distribution

.. math::

    P_\beta(s) \propto \exp\{-(1 - \beta)\, b \cdot v - \beta E(s)\},

where :math:`E` is the energy of the model and :math:`b` holds the linear biases of an
independent *base model* of the visible units: at :math:`\beta = 0` the visible spins are
independent with :math:`P(v_i = +1) = \sigma(-2 b_i)` and the hidden spins are uniform, at
:math:`\beta = 1` the spins are distributed as the model. Without a base model, :math:`b = 0`,
the path is the family of the model at inverse temperatures :math:`\beta`, which starts at the
uniform distribution.

* :class:`ParallelTemperingSampler` runs one replica of its chains at every inverse temperature
  of a ladder and lets neighbouring replicas exchange states. The replica at
  :math:`\beta = 0` draws independent states at every sweep and hands them up the ladder, so the
  replica at :math:`\beta = 1` visits every mode at its weight.
* :func:`annealed_importance_sampling` walks chains along the path once, from the base model to
  the model, and weighs each of them by the ratios of the distributions it passed through, which
  estimates the ratio of the partition function of the model to the known one of the base model.

When no two hidden units are adjacent, the hidden units are summed out along the whole path:
the chains are compared, exchanged and weighed by the free energies of their visible spins,

.. math::

    F_\beta(v) = (1 - \beta)\, b \cdot v - \log \sum_u \exp\{-\beta E(v, u)\},

the second term being the
:meth:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine.free_energy` of the model.
Exchanges of visible spins alone are accepted at least as often as exchanges of all spins would
be, and the weights have a lower variance. When hidden units are adjacent, every spin is
retained and :math:`F_\beta` is the exponent of :math:`P_\beta` itself. :func:`tempering_ladder`
gives a ladder of inverse temperatures.

Both follow the biases that the model holds itself, its ``linear`` and ``quadratic`` tensors.
A :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine` holds them as its
parameters, and any other graph module that holds the two tensors is tempered alike, as a model
without hidden units: hidden units exist in the model class alone.
"""
from __future__ import annotations

import math
import operator
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass

import torch

from dwave.plugins.torch import functional
from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.models.boltzmann_machine import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.samplers.base import TorchSampler
from dwave.plugins.torch.samplers.block_spin_sampler import BlockSampler

__all__ = [
    "ParallelTemperingSampler",
    "PartitionEstimate",
    "annealed_importance_sampling",
    "tempering_ladder",
]


def tempering_ladder(uniform: int = 32, hot: int = 4) -> torch.Tensor:
    r"""Inverse temperatures from the base model (0) to the model (1).

    ``uniform`` inverse temperatures evenly spaced from 0 to 1, and ``hot`` further ones between
    0 and the lowest non-zero one, each at half the inverse temperature of the one above it.

    Two neighbouring replicas at :math:`\beta < \beta'` exchange states readily only if
    :math:`F_{\beta'}(v) - F_\beta(v)` varies by about one or less over the states they hold.
    Next to the base model, the hidden units contribute about
    :math:`-(\beta'^2 / 2) \sum_a \theta_a(v)^2` to that difference while
    :math:`\beta' |\theta_a| < 1`, :math:`\theta_a` being the effective field of hidden unit
    :math:`a`: a spread that grows with the square of :math:`\beta'`, with the size of the fields
    and with the number of hidden units. Once the biases of a model are large, the first of the
    evenly spaced inverse temperatures is too far from the base model for that pair to exchange,
    and the halved ones put replicas in between.

    Args:
        uniform (int): Number of evenly spaced inverse temperatures, both ends included; at
            least 2. Defaults to 32.
        hot (int): Number of inverse temperatures added between 0 and the lowest non-zero evenly
            spaced one. Defaults to 4; 0 gives the evenly spaced ladder alone.

    Raises:
        ValueError: If ``uniform`` is below 2, ``hot`` is negative, or ``hot`` is so large that
            the halved inverse temperatures underflow to zero.

    Returns:
        torch.Tensor: ``uniform + hot`` increasing inverse temperatures in ``torch.float64``,
        the first 0 and the last 1.
    """
    if int(uniform) != uniform or int(hot) != hot or uniform < 2 or hot < 0:
        raise ValueError(
            f"A ladder needs whole numbers uniform >= 2 and hot >= 0, got {uniform} and {hot}."
        )
    spaced = torch.linspace(0.0, 1.0, int(uniform), dtype=torch.float64)
    if hot == 0:
        return spaced
    halved = spaced[1] * 0.5 ** torch.arange(int(hot), 0, -1, dtype=torch.float64)
    ladder = torch.cat([spaced[:1], halved, spaced[1:]])
    if bool((ladder[1:] <= ladder[:-1]).any()):
        raise ValueError(f"hot={hot} halvings underflow to zero: the ladder is not increasing.")
    return ladder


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


def _validate_betas(
    betas: Iterable[float], first: float | None, last: float | None
) -> torch.Tensor:
    """Inverse temperatures as a float64 tensor of their own (a copy), checked to be finite,
    non-negative and increasing, and to start at ``first`` and end at ``last`` where these are
    given."""
    betas = torch.as_tensor(betas, dtype=torch.float64).detach().clone()
    if betas.ndim != 1 or betas.numel() < 2 or not bool(betas.isfinite().all()):
        raise ValueError(
            "`betas` should hold at least two finite inverse temperatures in one dimension."
        )
    if bool((betas[1:] <= betas[:-1]).any()) or float(betas[0]) < 0.0:
        raise ValueError("`betas` should be non-negative and increasing.")
    if first is not None and float(betas[0]) != first:
        raise ValueError(f"`betas` should start at {first:g}, got {float(betas[0]):g}.")
    if last is not None and float(betas[-1]) != last:
        raise ValueError(f"`betas` should end at {last:g}, got {float(betas[-1]):g}.")
    return betas


def _own_biases(model: object) -> tuple[torch.Tensor, torch.Tensor]:
    """The linear and the quadratic biases that a tempered path follows: those that ``model``
    holds itself, detached and checked by
    :meth:`~dwave.plugins.torch.graph.GraphIndex.resolve_biases`.

    Raises:
        TypeError: If ``model`` is not a graph module that holds biases of its own.
        ValueError: If a bias is not finite.
    """
    if isinstance(model, GraphIndex):
        try:
            linear, quadratic = model.resolve_biases()
        except TypeError:
            pass
        else:
            return linear.detach(), quadratic.detach()
    raise TypeError(
        "Tempered sampling follows the biases that a model holds itself, as a "
        f"GraphRestrictedBoltzmannMachine holds its parameters; a {type(model).__name__} holds "
        "none."
    )


def _path_layout(
    model: GraphIndex,
    partition: list[torch.Tensor],
    base: torch.Tensor | None,
    like: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], bool, torch.Tensor]:
    """The bookkeeping of the path that depends on the graph alone.

    Args:
        model (GraphIndex): The model: a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, with its
            visible and hidden units, or another graph module, all of whose nodes are visible.
        partition (list[torch.Tensor]): Blocks of node indices of a proper colouring.
        base (torch.Tensor, optional): Linear biases of the base model, one per visible unit.
        like (torch.Tensor): A tensor with the device and the dtype of the model's biases.

    Raises:
        TypeError: If ``model`` declares hidden units and is not a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`.
        ValueError: If ``base`` does not hold one bias per visible unit, or a bias that is not
            finite.

    Returns:
        tuple: The indices of the spins a chain retains (the visible units when the hidden units
        are summed out, every node otherwise); the indices of the hidden units that are summed
        out (none when two of them are adjacent); the blocks of retained spins that are updated
        together, as positions among the retained spins; whether any edge joins two retained
        spins; and the linear biases of the base model on the retained spins.
    """
    device, dtype = like.device, like.dtype
    every = torch.arange(model.n_nodes, device=device)
    visible, retained, summed, lateral = every, every, every[:0], model.n_edges > 0
    if isinstance(model, GraphRestrictedBoltzmannMachine):
        visible = model.visible_idx
        if model.n_hidden and not model.connected_hidden:
            retained, summed, lateral = visible, model.hidden_idx, model.connected_visible
    elif getattr(model, "n_hidden", 0):
        raise TypeError(
            "Tempering a model with hidden units requires a GraphRestrictedBoltzmannMachine, "
            f"which says how they are summed out; got a {type(model).__name__}."
        )
    position = torch.full((model.n_nodes,), -1, dtype=torch.long, device=device)
    position[retained] = torch.arange(retained.numel(), device=device)
    groups = [position[block.to(device)] for block in partition]
    groups = [group[group >= 0] for group in groups]
    groups = [group for group in groups if group.numel()]

    base_retained = torch.zeros(retained.numel(), dtype=dtype, device=device)
    if base is not None:
        base = torch.as_tensor(base).detach()
        if tuple(base.shape) != (visible.numel(),):
            raise ValueError(
                f"`base` should hold {visible.numel()} finite linear biases (one per visible "
                f"unit), got shape {tuple(base.shape)}."
            )
        finite = base.isfinite()
        if not bool(finite.all()):
            raise ValueError(
                f"`base` should hold finite linear biases, but {int((~finite).sum())} of "
                f"{base.numel()} are NaN or infinite. A mean of exactly -1 or +1 has no finite "
                "bias: clamp the means first, as in `-torch.atanh(m.clamp(-0.98, 0.98))`."
            )
        base_retained[position[visible]] = base.to(device=device, dtype=dtype)
    return retained, summed, groups, lateral, base_retained


class _TemperedPath:
    """The path from the base model to the model at given biases: the free energies of the
    retained spins, and the block-Gibbs sweep that leaves the distribution at one inverse
    temperature invariant. The formulas and the sweep are those of
    :mod:`dwave.plugins.torch.functional`; the term of the base model is added here.

    The biases are read once, as dense blocks, when the path is built: build it anew after the
    biases change. Retained spins are tensors of shape ``(..., R)`` in the order of ``retained``.

    Args:
        linear (torch.Tensor): The linear biases of the model, checked and detached.
        matrix (torch.Tensor): The coupling matrix of its quadratic biases.
        retained, summed, groups, lateral, base: The layout of :func:`_path_layout`.
    """

    def __init__(
        self,
        linear: torch.Tensor,
        matrix: torch.Tensor,
        retained: torch.Tensor,
        summed: torch.Tensor,
        groups: list[torch.Tensor],
        lateral: bool,
        base: torch.Tensor,
    ) -> None:
        self.groups = groups
        self.base = base
        self.linear_retained, self.linear_summed = linear[retained], linear[summed]
        # Couplings of the retained spins to the hidden units that are summed out, (R, H)
        self.to_summed = matrix[retained.unsqueeze(-1), summed]
        # Couplings among the retained spins, (R, R): every edge at both of its positions
        self.lateral: torch.Tensor | None = None
        if lateral:
            whole = retained.numel() == matrix.shape[-1]
            self.lateral = matrix if whole else matrix[retained.unsqueeze(-1), retained]

    @property
    def log_base_partition(self) -> float:
        """Logarithm of the partition function at inverse temperature 0: independent retained
        spins with the biases of the base model, and uniform hidden units."""
        retained = functional.log_two_cosh(self.base.double()).sum()
        return float(retained) + self.linear_summed.numel() * math.log(2.0)

    def terms(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The parts of the free energies of retained spins that do not depend on the inverse
        temperature.

        The effective fields come from matrix products in the dtype of the model; they are
        summed over the spins in ``torch.float64``, where the differences between the free
        energies of two chains are resolved.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: The energies under the base model
            and under the couplings and linear biases of the retained spins, of shape ``(...)``
            in ``torch.float64``, and the effective fields of the summed-out hidden units, of
            shape ``(..., H)``.
        """
        energy = functional.energy(v, self.linear_retained, self.lateral, dtype=torch.float64)
        base_energy = functional.energy(v, self.base, dtype=torch.float64)
        fields = functional.effective_field(v, self.linear_summed, self.to_summed)
        return base_energy, energy, fields

    @staticmethod
    def free_energy(
        terms: tuple[torch.Tensor, torch.Tensor, torch.Tensor], beta: torch.Tensor
    ) -> torch.Tensor:
        """Free energies at inverse temperatures ``beta`` (``torch.float64``, broadcasting
        against the leading dimensions) of retained spins with the given :meth:`terms`: the
        free energy of the model at ``beta`` plus ``1 - beta`` times the energy under the base
        model."""
        base_energy, energy, fields = terms
        return (1.0 - beta) * base_energy + functional.free_energy(energy, fields.double(), beta)

    def sweep(
        self,
        v: torch.Tensor,
        beta: torch.Tensor,
        fields: torch.Tensor,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        """One block-Gibbs sweep at inverse temperatures ``beta``, in place.

        The summed-out hidden units are drawn first, all at once and exactly, given the retained
        spins: their fields are those that the free energies were computed from, so the draw
        costs no second matrix product. Given the hidden units, the retained spins are an Ising
        model of their own, and :func:`~dwave.plugins.torch.functional.block_gibbs_sweep_`, the
        one sweep of the package, updates their blocks in turn. Read as a transition of the
        retained spins alone, the sweep leaves their distribution at ``beta`` invariant
        whatever the hidden units held before, which is what exchanging and weighing chains by
        the free energies of their retained spins requires.

        Args:
            v (torch.Tensor): Retained spins of shape ``(..., R)``, updated in place.
            beta (torch.Tensor): Inverse temperatures in the dtype of ``v``, broadcasting against
                ``v`` with a trailing dimension of one.
            fields (torch.Tensor): The effective fields of the summed-out hidden units given
                ``v``, as returned by :meth:`terms`.
            generator (torch.Generator, optional): Random number generator of the draws.

        Returns:
            torch.Tensor: The hidden units drawn, of shape ``(..., H)``.
        """
        hidden = functional.draw_spins(fields, beta, generator=generator)
        # Given the hidden units, the retained spins are an Ising model of their own: its linear
        # biases are the fields that the hidden units and the model's biases put on them, its
        # couplings those among the retained spins. On the path it has the tilt of the base model
        conditional = functional.effective_field(hidden, self.linear_retained, self.to_summed.mT)
        functional.block_gibbs_sweep_(
            v,
            self.groups,
            conditional,
            self.lateral,
            beta,
            tilt=(1.0 - beta) * self.base,
            generator=generator,
        )
        return hidden


class ParallelTemperingSampler(TorchSampler):
    r"""A parallel-tempering (replica-exchange) sampler for Boltzmann machines.

    The sampler keeps one *replica* of ``num_chains`` persistent Markov chains at every inverse
    temperature of the ladder ``betas``, on the path from an independent base model to the model
    (see the module docstring). One sweep proposes to exchange the states of neighbouring
    replicas (the pairs ``(0, 1), (2, 3), ...`` on one sweep and ``(1, 2), (3, 4), ...`` on the
    next), accepting an exchange with the Metropolis probability

    .. math::

        \min\big(1, \exp\{F_k(v_k) + F_{k+1}(v_{k+1}) - F_k(v_{k+1}) - F_{k+1}(v_k)\}\big),

    :math:`F_k` being the free energy at the :math:`k`-th inverse temperature, and then updates
    every replica by a block-Gibbs sweep at its own inverse temperature. Each of these moves
    leaves the joint distribution of the replicas invariant, so the replica at
    :math:`\beta = 1` converges to the distribution of the model; :meth:`sample` returns its
    chains. A replica at :math:`\beta = 0` forgets its state at every sweep, and the exchanges
    carry its fresh states up the ladder, which is how the chains of the model cross between
    modes that block-Gibbs sampling at :math:`\beta = 1` alone would not leave.

    The sampler replaces a :class:`~dwave.plugins.torch.samplers.BlockSampler` wherever the
    model's own distribution is sampled, and ``sample(sweeps=n)`` is the same call for both: it
    advances the persistent chains by ``n`` sweeps, one when ``sweeps`` is left out, and
    returns the chains of the model. Every call of :meth:`sample` reads the current biases of
    the model, so the chains follow a model that is being trained and serve as its negative
    phase, and :attr:`state` holds the chains of the model, one row per chain, as it does in a
    block sampler. The chains of all replicas are the buffer :attr:`replicas`, saved in
    :meth:`~torch.nn.Module.state_dict`.

    Tempering runs on the biases that the bound model holds and on nothing else: it cannot hold
    observed spins fixed, and it has no ladder for biases handed to a call. :meth:`sample` with
    partially observed spins, :meth:`complete` and :meth:`sample_biases` therefore raise
    :class:`NotImplementedError`. Block-Gibbs chains serve these calls, and the sampler owns a
    block sampler for them: :attr:`block_sampler` is a
    :class:`~dwave.plugins.torch.samplers.BlockSampler` on the same model at inverse
    temperature 1, with the same colouring and random number generator, as in
    ``sampler.block_sampler.sample(spins, sweeps=5)``.
    Its chains are the chains of the model, :attr:`state`: a call of :meth:`sample` starts the
    replica of the model from them and leaves its new states in them.

    The sampler is correct in the limit of many sweeps only, and how many a model needs is not
    known in advance. :attr:`swap_rates` and :attr:`round_trips` can expose a ladder that does
    not work: a pair of replicas that hardly ever exchanges cuts the ladder in two, and without
    round trips the replica of the model is not fed from the base model. Both accumulate since
    the last :meth:`reset_statistics`, so reset them before the sweeps that a reading is about.
    Good values of both rule out a broken ladder and nothing more: no diagnostic proves that a
    run was long enough. The check that does not rest on the ladder is the two-start check: run
    two groups of chains from starts that are far apart and use no data, such as all spins
    ``+1`` and all spins ``-1`` through ``initial_states``, and compare a statistic between the
    groups. Agreement is evidence that the chains have forgotten their start, not proof;
    disagreement shows that they have not.

    Args:
        model (GraphIndex): The model to sample from: a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, or any graph
            module that holds ``linear`` and ``quadratic`` biases of its own, which is tempered
            as a model without hidden units.
        betas (Iterable[float], optional): Increasing, non-negative inverse temperatures, one of
            which is 1. The first should be 0: only there do chains decorrelate in one sweep,
            and a ladder that starts above 0 has no source of fresh states. Without a base
            model, inverse temperatures above 1 are allowed: their replicas sample the model
            with its biases scaled up, which reads the model at several scales in one run.
            Defaults to ``None``, :func:`tempering_ladder`.
        base (torch.Tensor, optional): Linear biases of the independent base model, of shape
            ``(n_visible,)``, one per visible unit in the order of the model's ``visible_idx``.
            Defaults to ``None``, the uniform distribution, which assumes nothing and is the
            choice to start from. ``-torch.atanh(m.clamp(-0.98, 0.98))`` is the base model whose
            spins have the means ``m``. A base built from the means of data starts the ladder
            where the data are, and it hides what the data lack: if the model puts mass on a
            mode that the data do not show, the replica at inverse temperature 0 hardly ever
            draws a state of that mode, and the chains of the model report the data's mode
            alone, with *higher* swap rates and more round trips than under the uniform base.
            The two-start check above tells the two cases apart.
        colouring (Callable[[Hashable], Hashable], optional): A function mapping every node of
            ``model`` to its colour; adjacent nodes must have different colours. If ``None``, a
            greedy colouring is computed. Defaults to ``None``.
        num_chains (int): Number of Markov chains of every replica. Chains are independent of
            each other; successive samples of one chain are not. Defaults to 1.
        initial_states (torch.Tensor, optional): A floating-point tensor of ``±1`` values of
            shape ``(num_chains, model.n_nodes)`` from which the chains of every replica start.
            If ``None``, the visible units start from the base model and the hidden units at
            random. Defaults to ``None``.
        seed (int, optional): Seed of the random number generator of the block sampler, which
            draws for the replicas as well (see
            :meth:`BlockSampler.generator
            <dwave.plugins.torch.samplers.BlockSampler.generator>`). Defaults to ``None``.

    Raises:
        TypeError: If ``model`` is not a graph module that holds biases of its own, declares
            hidden units without being a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, or
            ``initial_states`` is not a tensor.
        ValueError: If ``betas`` are not at least two increasing, finite, non-negative values
            including 1, ``base`` does not hold one finite bias per visible unit, ``betas``
            exceed 1 while a ``base`` is given (beyond the model, the path with a base model is
            not the model at another scale), or as
            :class:`~dwave.plugins.torch.samplers.BlockSampler` raises.

    Attributes:
        block_sampler (BlockSampler): The block sampler that the tempering sampler owns: it
            holds the model, the colouring, the random number generator and the chains of the
            model, and serves the calls that tempering cannot.
        replicas (torch.Tensor): Buffer holding the current states of the chains of every
            replica, of shape ``(len(betas), num_chains, n_nodes)``, in the order of ``betas``.
        betas (tuple[float, ...]): The inverse temperatures of the replicas.
        base (torch.Tensor | None): The linear biases of the base model, a buffer, or ``None``.
    """

    base: torch.Tensor | None
    replicas: torch.Tensor

    def __init__(
        self,
        model: GraphIndex,
        betas: Iterable[float] | None = None,
        base: torch.Tensor | None = None,
        colouring: Callable[[Hashable], Hashable] | None = None,
        num_chains: int = 1,
        initial_states: torch.Tensor | None = None,
        seed: int | None = None,
    ) -> None:
        # The initializer of the base class would register the model a second time: the block
        # sampler holds it, and the property `model` reads it there, so that `state_dict` lists
        # the biases once
        torch.nn.Module.__init__(self)
        linear, _ = _own_biases(model)
        # The block sampler serves the calls that tempering cannot, on the model itself: at
        # inverse temperature 1, whatever the ladder holds
        self.block_sampler = BlockSampler(
            model,
            colouring=colouring,
            num_chains=num_chains,
            beta=1.0,
            initial_states=initial_states,
            seed=seed,
        )
        ladder = _validate_betas(tempering_ladder() if betas is None else betas, None, None)
        self.betas = tuple(ladder.tolist())
        if 1.0 not in self.betas:
            raise ValueError("`betas` should include 1, the inverse temperature of the model.")
        if base is not None and self.betas[-1] > 1.0:
            raise ValueError(
                "`betas` above 1 need the uniform base model (`base=None`): beyond the model, "
                "the path with a base model is not the model at another scale."
            )
        self._target = self.betas.index(1.0)
        device = linear.device
        retained, summed, groups, self._lateral, base_retained = _path_layout(
            model, self.block_sampler.partition, base, linear
        )
        # The buffers below are derived from the constructor arguments: they move with the
        # sampler and are not saved
        self.register_buffer(
            "base",
            None if base is None else torch.as_tensor(base).detach().to(linear, copy=True),
            persistent=False,
        )
        self.register_buffer("_retained", retained, persistent=False)
        self.register_buffer("_summed", summed, persistent=False)
        self.register_buffer("_base_retained", base_retained, persistent=False)
        self.register_buffer(
            "_group_idx", torch.cat(groups) if groups else retained[:0], persistent=False
        )
        self._group_ptr = (0, *torch.tensor([g.numel() for g in groups]).cumsum(0).tolist())

        # Every replica starts from the chains of the model: the given ones, or visible units
        # drawn from the base model beside hidden units drawn at random
        state = self.block_sampler.state
        if initial_states is None and base is not None:
            fields = base_retained.expand(state.shape[0], -1)
            generator = self.block_sampler.generator(state.device)
            state[:, retained] = functional.draw_spins(fields, generator=generator)
        self.register_buffer("replicas", state.unsqueeze(0).repeat(len(self.betas), 1, 1))

        self._sweeps = 0
        zeros = torch.zeros(len(self.betas) - 1, dtype=torch.float64, device=device)
        self.register_buffer("_accepted", zeros, persistent=False)
        self.register_buffer("_proposed", zeros.clone(), persistent=False)
        shape = (len(self.betas), state.shape[0])
        long_zeros = torch.zeros(shape, dtype=torch.long, device=device)
        self.register_buffer("_label", long_zeros, persistent=False)
        self.register_buffer("_last_end", long_zeros.clone(), persistent=False)
        self.register_buffer("_half_trips", long_zeros.clone(), persistent=False)
        self.reset_statistics()

    # ------------------------------------------------------------------ what the sampler holds ---

    @property
    def model(self) -> GraphIndex:
        """The model whose distribution the sampler draws from. It is a submodule of
        :attr:`block_sampler` and of nothing else, so a checkpoint lists its biases once."""
        return self.block_sampler.model

    @property
    def state(self) -> torch.Tensor:
        """The chains of the model, of shape ``(num_chains, n_nodes)``: the buffer ``state`` of
        :attr:`block_sampler`. :meth:`sample` starts the replica at inverse temperature 1 from
        it and writes that replica's new states into it."""
        return self.block_sampler.state

    @property
    def num_chains(self) -> int:
        """Number of Markov chains of every replica."""
        return self.block_sampler.num_chains

    # ------------------------------------------------------------------ diagnostics --------------

    def reset_statistics(self) -> None:
        """Start :attr:`swap_rates`, :attr:`round_trips` and :attr:`round_trips_per_chain` anew.

        The three accumulate over every sweep since the last reset, so a reading mixes all the
        sweeps since then: reset after a burn-in, after a change of the model, and before the
        sweeps that a reading is to describe. A round trip takes many sweeps, and the journeys
        under way at a reset are not counted, so a short window completes fewer round trips per
        sweep than a long one: compare round trips over windows of equal length. Swap rates do
        not depend on the length of the window."""
        self._accepted.zero_()
        self._proposed.zero_()
        # Which state sits at each inverse temperature: states keep their label when replicas
        # exchange them, so that the journey of a label between the lowest inverse temperature
        # and the model's can be followed. The end a label has last visited: 1 the lowest
        # inverse temperature, 2 the model's.
        self._label.copy_(torch.arange(len(self.betas), device=self._label.device).unsqueeze(-1))
        self._last_end.zero_()
        self._last_end[0], self._last_end[self._target] = 1, 2
        self._half_trips.zero_()

    @property
    def swap_rates(self) -> torch.Tensor:
        """Share of the proposed exchanges between each pair of neighbouring replicas that were
        accepted since the last :meth:`reset_statistics`, of shape ``(len(betas) - 1,)``;
        ``nan`` for a pair that was never proposed. A pair near zero cuts the ladder in two:
        add inverse temperatures between the two."""
        never = torch.full_like(self._accepted, math.nan)
        return torch.where(self._proposed > 0, self._accepted / self._proposed.clamp(min=1), never)

    @property
    def round_trips_per_chain(self) -> torch.Tensor:
        """Number of round trips completed in every chain since the last
        :meth:`reset_statistics`, an integer tensor of shape ``(num_chains,)``.

        A round trip is the journey of a state between the lowest inverse temperature and the
        model's, there and back: a state has made one each time it has reached either of the
        two ends, then the other, then the first again. The count of a chain is the total over
        the ``len(betas)`` states that its replicas pass among themselves; divided by
        ``len(betas)`` it is the number of round trips per state. Chains whose counts are far
        apart did not see the ladder alike, and a chain at zero was never fed from the base
        model.

        When the model's inverse temperature is the lowest of the ladder, the two ends are one
        replica and there is no journey to make: every count is then 0 however long the run.
        """
        return (self._half_trips // 2).sum(0)

    @property
    def round_trips(self) -> float:
        """Number of round trips completed since the last :meth:`reset_statistics`, averaged
        over the chains: the mean of :attr:`round_trips_per_chain`, which defines the count.
        Near zero, states hardly ever cross the ladder, the replica of the model is rarely fed
        from the base model, and its samples are little better than those of block-Gibbs
        sampling at unit inverse temperature. A ladder whose lowest inverse temperature is the
        model's own gives 0: no hotter replica feeds the model's with states."""
        return float(self.round_trips_per_chain.double().mean())

    # ------------------------------------------------------------------ sampling -----------------

    def _path(self) -> _TemperedPath:
        """The path at the current biases of the model.

        Raises:
            ValueError: If a bias of the model is not finite.
            RuntimeError: If the replicas and the biases differ in dtype or device.
        """
        linear, quadratic = _own_biases(self.model)
        self.validate_chains(self.replicas, linear)
        ptr = self._group_ptr
        groups = [self._group_idx[start:stop] for start, stop in zip(ptr[:-1], ptr[1:])]
        return _TemperedPath(
            linear,
            self.model.quadratic_matrix(quadratic),
            self._retained,
            self._summed,
            groups,
            self._lateral,
            self._base_retained,
        )

    def _exchange(
        self,
        path: _TemperedPath,
        v: torch.Tensor,
        terms: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        betas: torch.Tensor,
    ) -> None:
        """Propose to exchange the retained spins of neighbouring replicas, in place, together
        with the effective fields of their hidden units, and follow the states along the ladder.
        ``betas`` are the inverse temperatures in ``torch.float64`` on the device of ``v``.
        """
        low = torch.arange(self._sweeps % 2, len(self.betas) - 1, 2, device=v.device)
        if low.numel():
            # The free energy of every state at its own inverse temperature and at the one of
            # the replica it would move to
            partner = betas.clone()
            partner[low], partner[low + 1] = betas[low + 1], betas[low]
            own = path.free_energy(terms, betas.unsqueeze(-1))
            moved = path.free_energy(terms, partner.unsqueeze(-1))
            log_accept = own[low] + own[low + 1] - moved[low] - moved[low + 1]
            uniform = torch.rand(
                log_accept.shape,
                generator=self.block_sampler.generator(v.device),
                dtype=log_accept.dtype,
                device=v.device,
            )
            swap = uniform.log() < log_accept
            # The hidden fields travel with the spins they were computed from, the labels too
            for tensor in (v, terms[2], self._label):
                mask = swap if tensor.ndim == 2 else swap.unsqueeze(-1)
                lower, upper = tensor[low], tensor[low + 1]
                tensor[low] = torch.where(mask, upper, lower)
                tensor[low + 1] = torch.where(mask, lower, upper)
            self._accepted[low] += swap.double().mean(-1)
            self._proposed[low] += 1.0
        if self._target == 0:  # the model's replica is the lowest: there is no journey to count
            return
        chains = torch.arange(v.shape[1], device=v.device)
        for end, rung in ((1, 0), (2, self._target)):  # a label that reaches the other end
            arrived = self._label[rung]
            seen = self._last_end[arrived, chains]
            self._half_trips[arrived, chains] += ((seen != 0) & (seen != end)).long()
            self._last_end[arrived, chains] = end

    @torch.no_grad()
    def sample(self, spins: torch.Tensor | None = None, *, sweeps: int = 1) -> torch.Tensor:
        """Advance the replicas and return the chains of the model.

        Every replica performs ``sweeps`` sweeps, each an exchange of states between
        neighbouring replicas followed by a block-Gibbs update at the replica's own inverse
        temperature under the current biases of the model, and the chains of the replica at unit
        inverse temperature are returned. Successive calls continue the same chains:
        ``sampler.sample(sweeps=1000)`` burns them in, and
        ``torch.stack([sampler.sample(sweeps=50) for _ in range(20)])`` then collects twenty
        samples of every chain, fifty sweeps apart, with shape ``(20, num_chains, n_nodes)``.
        Keep the chain dimension. The chains are independent of each other and the successive
        samples of one chain are not, so the standard error of an average comes from the spread
        of the chains' own averages, not from all rows pooled.

        Args:
            spins (torch.Tensor, optional): Not supported: tempering cannot hold observed spins
                fixed. Defaults to ``None``; partially observed spins are sampled by
                :attr:`block_sampler`, as in ``sampler.block_sampler.sample(spins, sweeps=5)``.
            sweeps (int): Number of sweeps of the replicas. Defaults to 1.

        Raises:
            NotImplementedError: If ``spins`` is given.
            ValueError: If ``sweeps`` is not a positive integer, or a bias of the model is not
                finite.
            RuntimeError: If the replicas and the biases of the model differ in dtype or device,
                because the model was cast or moved after the sampler was built. Cast or move
                the sampler instead, which converts both.

        Returns:
            torch.Tensor: Spins of shape ``(num_chains, n_nodes)``.
        """
        if spins is not None:
            raise NotImplementedError(
                "Tempering runs on the bound model's own biases and cannot hold observed spins "
                "fixed. Sample the unknown spins with block-Gibbs chains: "
                "`sampler.block_sampler.sample(spins, sweeps=...)`, the block sampler that this "
                "sampler owns, or a BlockSampler of your own."
            )
        sweeps = _positive_int(sweeps, "sweeps")
        path = self._path()
        replicas, chains = self.replicas, self.block_sampler.state
        generator = self.block_sampler.generator(replicas.device)
        betas = torch.tensor(self.betas, dtype=torch.float64, device=replicas.device)
        beta = betas.to(replicas.dtype).view(-1, 1, 1)
        replicas[self._target] = chains  # the chains of the model are the block sampler's
        v = replicas[..., self._retained]
        for _ in range(sweeps):
            terms = path.terms(v)
            self._exchange(path, v, terms, betas)
            hidden = path.sweep(v, beta, terms[2], generator)
            self._sweeps += 1
        replicas[..., self._retained] = v
        replicas[..., self._summed] = hidden
        chains.copy_(replicas[self._target])
        return chains.clone()

    def sample_biases(
        self, linear: torch.Tensor, quadratic: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        """Not supported: tempering has no ladder for biases handed to a call.

        Raises:
            NotImplementedError: Always. :attr:`block_sampler` samples explicit biases on the
                graph, as in ``sampler.block_sampler.sample_biases(linear, quadratic,
                sweeps=30)``.
        """
        raise NotImplementedError(
            "Tempering runs on the bound model's own biases, not on biases handed to a call. "
            "Sample explicit biases with block-Gibbs chains: "
            "`sampler.block_sampler.sample_biases(linear, quadratic, sweeps=...)`, the block "
            "sampler that this sampler owns, or a BlockSampler of your own."
        )

    def complete(self, spins: torch.Tensor, **kwargs) -> torch.Tensor:
        """Not supported: tempering cannot hold the observed spins fixed.

        Raises:
            NotImplementedError: Always. :attr:`block_sampler` completes observations, as in
                ``sampler.block_sampler.complete(spins, sweeps=5)``.
        """
        raise NotImplementedError(
            "Tempering runs on the bound model's own biases and cannot hold observed spins "
            "fixed. Complete observations with block-Gibbs chains: "
            "`sampler.block_sampler.complete(spins, sweeps=...)`, the block sampler that this "
            "sampler owns, or a BlockSampler of your own."
        )


@dataclass(frozen=True)
class PartitionEstimate:
    r"""The estimate of :func:`annealed_importance_sampling`.

    Every chain :math:`c` carries an importance weight :math:`w_c`, an unbiased estimate of the
    partition function :math:`Z`; the estimate is the logarithm of their mean.

    Attributes:
        log_partition (torch.Tensor): The estimate of :math:`\log Z`, the logarithm of the
            partition function of the model, a 0-d tensor in ``torch.float64``: the logarithm of
            the mean of the weights. The mean of the weights is unbiased for :math:`Z`, so its
            logarithm errs towards too *small* a :math:`\log Z`, the more so the more the
            weights are spread, and a log likelihood computed with it towards too high a value.
            To first order in the reciprocal of the number of chains, its standard error is
            :attr:`standard_error` :math:`s` and its bias :math:`-s^2 / 2`. With few inverse
            temperatures the weights are far apart, the expansion does not hold, and the
            estimate falls short by far more than that.
        log_weights (torch.Tensor): The logarithms of the importance weights of the chains, of
            shape ``(num_chains,)``, each the logarithm of an unbiased estimate of :math:`Z`.
        betas (torch.Tensor): The inverse temperatures that the chains visited, of shape
            ``(K + 1,)`` in ``torch.float64``, from 0 to 1.
        log_weight_increments (torch.Tensor): What every step between two successive inverse
            temperatures added to the logarithm of every weight, of shape ``(K, num_chains)``:
            row :math:`k` holds :math:`F_{\beta_k}(v) - F_{\beta_{k+1}}(v)` of the state
            :math:`v` of each chain at that step. Their sum over the steps plus the logarithm of
            the base model's partition function is ``log_weights``. The spread of a row over
            the chains shows where along the path the weights come apart: put more inverse
            temperatures there.
    """

    log_partition: torch.Tensor
    log_weights: torch.Tensor
    betas: torch.Tensor
    log_weight_increments: torch.Tensor

    @property
    def standard_error(self) -> torch.Tensor:
        r"""The standard error of :attr:`log_partition` to first order,
        :math:`s = \sigma / (\mu \sqrt{n})`, where :math:`\mu` and :math:`\sigma` are the mean
        and the standard deviation of the :math:`n` weights; a 0-d tensor, ``nan`` for a single
        chain.

        It is the standard error of the mean weight relative to that mean, which the logarithm
        turns into an absolute error. The expansion holds while the weights are close together.
        When a few weights dominate, :math:`\sigma` is itself estimated from those few and the
        standard error comes out too small: read :attr:`effective_sample_size` beside it. No
        standard error computed from the weights covers mass that no chain reached.
        """
        num_chains = self.log_weights.numel()
        if num_chains < 2:
            return torch.full_like(self.log_partition, math.nan)
        # The weights relative to their mean, which is exp(log_partition)
        relative = torch.exp(self.log_weights - self.log_partition)
        return relative.std() / math.sqrt(num_chains)

    @property
    def effective_sample_size(self) -> torch.Tensor:
        r"""The effective number of chains, :math:`(\sum_c w_c)^2 / \sum_c w_c^2`, a 0-d tensor
        between 1 and the number of chains.

        Equal weights give the number of chains; one weight that carries the mean gives 1. The
        estimate rests on about this many chains, so a value of a few says that
        :attr:`standard_error` cannot be trusted and that more inverse temperatures are needed.
        """
        log_sum = torch.logsumexp(self.log_weights, 0)
        log_sum_of_squares = torch.logsumexp(2.0 * self.log_weights, 0)
        return torch.exp(2.0 * log_sum - log_sum_of_squares)


@torch.no_grad()
def annealed_importance_sampling(
    model: GraphIndex,
    betas: Iterable[float] | None = None,
    base: torch.Tensor | None = None,
    colouring: Callable[[Hashable], Hashable] | None = None,
    num_chains: int = 100,
    seed: int | None = None,
) -> PartitionEstimate:
    r"""Estimate the partition function of a Boltzmann machine by annealed importance sampling.

    Every chain starts with a draw of the base model, whose partition function :math:`Z_0` is
    known, and visits the inverse temperatures :math:`0 = \beta_0 < \dots < \beta_K = 1` of the
    path to the model (see the module docstring) in turn. Before it moves on to
    :math:`\beta_k`, the chain is weighed by the ratio of the unnormalized distributions at
    :math:`\beta_k` and :math:`\beta_{k-1}` of its current state, and then updated by a
    block-Gibbs sweep at :math:`\beta_k`. The product of the ratios,

    .. math::

        w = \prod_{k=1}^{K} \exp\{F_{\beta_{k-1}}(v_k) - F_{\beta_k}(v_k)\},

    has the expectation :math:`Z / Z_0` for any number of inverse temperatures (R. M. Neal,
    *Annealed Importance Sampling*, Statistics and Computing 11, 2001), and its variance falls as
    their number grows. With the hidden units summed out and the base model at the means of the
    data, this is the estimator of R. Salakhutdinov and I. Murray, *On the Quantitative Analysis
    of Deep Belief Networks*, ICML 2008.

    The estimate itself is available for every model. With it, the log likelihood of
    observations ``data`` is ``-model.free_energy(data) - estimate.log_partition`` under a fully
    visible model and under a model whose hidden units are not adjacent, the models for which
    :meth:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine.free_energy` sums the
    hidden units out.

    The expectation is exact; a single run is not. Chains that start in one mode of the model
    and are swept through too few inverse temperatures to leave it weigh that mode alone, and
    the estimate is then the logarithm of that mode's share of :math:`Z`, with weights that
    agree with each other. Read :attr:`~PartitionEstimate.standard_error` and
    :attr:`~PartitionEstimate.effective_sample_size` of the estimate, and repeat the run with
    more inverse temperatures until the estimates agree within their standard errors.

    Args:
        model (GraphIndex): The model: a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, or any graph
            module that holds ``linear`` and ``quadratic`` biases of its own, which is treated
            as a model without hidden units.
        betas (Iterable[float], optional): Increasing inverse temperatures from 0 to 1. Defaults
            to ``None``, 1000 evenly spaced ones.
        base (torch.Tensor, optional): Linear biases of the independent base model, of shape
            ``(n_visible,)``; see :class:`ParallelTemperingSampler`. Defaults to ``None``, the
            uniform distribution, which is the choice to start from. A base model at the means
            of data starts every chain where the data are. If the model has mass that the data
            lack, such as a second mode, a run in which no chain reaches it gives the estimate
            of the data's mode alone: too small, with weights that are *less* spread than under
            the uniform base, so the standard error is smaller while the estimate is further
            off. A run in which a few chains reach it rests on those few: its
            :attr:`~PartitionEstimate.effective_sample_size` falls to a handful. Compare with
            the estimate under the uniform base before you rely on one.
        colouring (Callable[[Hashable], Hashable], optional): A function mapping every node of
            ``model`` to its colour; adjacent nodes must have different colours. If ``None``, a
            greedy colouring is computed. Defaults to ``None``.
        num_chains (int): Number of chains, i.e. of weights. Defaults to 100.
        seed (int, optional): Seed of the random number generator of the chains. If ``None``,
            the global PyTorch generator is used. Defaults to ``None``.

    Raises:
        TypeError: If ``model`` is not a graph module that holds biases of its own, or declares
            hidden units without being a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`.
        ValueError: If ``betas`` are not increasing from 0 to 1, ``num_chains`` is not a positive
            integer, ``base`` does not hold one finite bias per visible unit, a bias of the
            model is not finite, or ``colouring`` is not a proper colouring.

    Returns:
        PartitionEstimate: The estimate of the logarithm of the partition function, the
        logarithms of the weights it is the mean of, what every inverse temperature added to
        them, and the standard error of the estimate.
    """
    num_chains = _positive_int(num_chains, "num_chains")
    betas = torch.linspace(0.0, 1.0, 1000, dtype=torch.float64) if betas is None else betas
    betas = _validate_betas(betas, 0.0, 1.0)
    linear, quadratic = _own_biases(model)
    # A block sampler holds the colouring and the random number generator of the chains
    sampler = BlockSampler(model, colouring=colouring, seed=seed)
    device, dtype = linear.device, linear.dtype
    generator = sampler.generator(device)
    retained, summed, groups, lateral, base_retained = _path_layout(
        model, sampler.partition, base, linear
    )
    matrix = model.quadratic_matrix(quadratic)
    path = _TemperedPath(linear, matrix, retained, summed, groups, lateral, base_retained)
    betas = betas.to(device)

    v = functional.draw_spins(base_retained.expand(num_chains, -1), generator=generator)
    last = betas.numel() - 1
    log_weights = torch.zeros(num_chains, dtype=torch.float64, device=device)
    increments = torch.empty(last, num_chains, dtype=torch.float64, device=device)
    terms = path.terms(v)
    for k in range(1, last + 1):
        increment = path.free_energy(terms, betas[k - 1]) - path.free_energy(terms, betas[k])
        increments[k - 1] = increment
        log_weights += increment
        if k < last:  # the chains are not read after the last weight
            path.sweep(v, betas[k].to(dtype), terms[2], generator)
            terms = path.terms(v)
    log_weights += path.log_base_partition
    log_partition = torch.logsumexp(log_weights, 0) - math.log(num_chains)
    return PartitionEstimate(
        log_partition=log_partition,
        log_weights=log_weights,
        betas=betas,
        log_weight_increments=increments,
    )
