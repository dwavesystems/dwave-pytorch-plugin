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
"""
from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass

import torch

from dwave.plugins.torch.models.boltzmann_machine import (
    GraphRestrictedBoltzmannMachine,
    _log_two_cosh,
)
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


def _require_model(model: object) -> GraphRestrictedBoltzmannMachine:
    if not isinstance(model, GraphRestrictedBoltzmannMachine):
        raise TypeError(
            "Tempered sampling follows the biases of a GraphRestrictedBoltzmannMachine, got a "
            f"{type(model).__name__}."
        )
    return model


def _path_layout(
    model: GraphRestrictedBoltzmannMachine,
    partition: list[torch.Tensor],
    base: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], bool, torch.Tensor]:
    """The bookkeeping of the path that depends on the graph alone.

    Args:
        model (GraphRestrictedBoltzmannMachine): The model.
        partition (list[torch.Tensor]): Blocks of node indices of a proper colouring.
        base (torch.Tensor, optional): Linear biases of the base model, one per visible unit.

    Raises:
        ValueError: If ``base`` does not hold one finite bias per visible unit.

    Returns:
        tuple: The indices of the spins a chain retains (the visible units when the hidden units
        are summed out, every node otherwise); the indices of the hidden units that are summed
        out (none when two of them are adjacent); the blocks of retained spins that are updated
        together, as positions among the retained spins; whether any edge joins two retained
        spins; and the linear biases of the base model on the retained spins.
    """
    device, dtype = model.linear.device, model.linear.dtype
    if model.n_hidden and not model.connected_hidden:
        retained, summed, lateral = model.visible_idx, model.hidden_idx, model.connected_visible
    else:
        retained = torch.arange(model.n_nodes, device=device)
        summed, lateral = retained[:0], model.n_edges > 0
    position = torch.full((model.n_nodes,), -1, dtype=torch.long, device=device)
    position[retained] = torch.arange(retained.numel(), device=device)
    groups = [position[block.to(device)] for block in partition]
    groups = [group[group >= 0] for group in groups]
    groups = [group for group in groups if group.numel()]

    base_retained = torch.zeros(retained.numel(), dtype=dtype, device=device)
    if base is not None:
        base = torch.as_tensor(base).detach()
        if tuple(base.shape) != (model.n_visible,) or not bool(base.isfinite().all()):
            raise ValueError(
                f"`base` should hold {model.n_visible} finite linear biases (one per visible "
                f"unit), got shape {tuple(base.shape)}."
            )
        base_retained[position[model.visible_idx]] = base.to(device=device, dtype=dtype)
    return retained, summed, groups, lateral, base_retained


def _draw(logits: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    """Spins that are ``+1`` with probability ``sigmoid(logits)``."""
    return 2.0 * torch.bernoulli(torch.sigmoid(logits), generator=generator) - 1.0


class _TemperedPath:
    """The path from the base model to the model at the model's current biases: the free
    energies of the retained spins, and the block-Gibbs sweep that leaves the distribution at
    one inverse temperature invariant.

    The biases are read once, as dense blocks, when the path is built: build it anew after the
    biases change. Retained spins are tensors of shape ``(..., R)`` in the order of ``retained``.
    """

    def __init__(
        self,
        model: GraphRestrictedBoltzmannMachine,
        retained: torch.Tensor,
        summed: torch.Tensor,
        groups: list[torch.Tensor],
        lateral: bool,
        base: torch.Tensor,
    ) -> None:
        linear = model.linear.detach()
        matrix = model.quadratic_matrix(model.quadratic.detach())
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
        retained = _log_two_cosh(self.base.double()).sum()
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
        local = self.linear_retained
        if self.lateral is not None:
            local = local + 0.5 * (v @ self.lateral)  # every edge sits at two positions
        energy = (v * local).double().sum(-1)
        base_energy = (v * self.base).double().sum(-1)
        fields = self.linear_summed + v @ self.to_summed
        return base_energy, energy, fields

    @staticmethod
    def free_energy(
        terms: tuple[torch.Tensor, torch.Tensor, torch.Tensor], beta: torch.Tensor
    ) -> torch.Tensor:
        """Free energies at inverse temperatures ``beta`` (``torch.float64``, broadcasting
        against the leading dimensions) of retained spins with the given :meth:`terms`."""
        base_energy, energy, fields = terms
        summed = _log_two_cosh(beta.unsqueeze(-1) * fields.double()).sum(-1)
        return (1.0 - beta) * base_energy + beta * energy - summed

    def sweep(
        self,
        v: torch.Tensor,
        beta: torch.Tensor,
        fields: torch.Tensor,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        """One block-Gibbs sweep at inverse temperatures ``beta``, in place.

        The summed-out hidden units are drawn first, all at once and exactly, given the retained
        spins; the blocks of retained spins are then updated in turn. Read as a transition of
        the retained spins alone, the sweep leaves their distribution at ``beta`` invariant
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
        hidden = _draw(-2.0 * beta * fields, generator)
        fixed = self.linear_retained + hidden @ self.to_summed.mT
        tilt = (1.0 - beta) * self.base
        for group in self.groups:
            field = fixed[..., group]
            if self.lateral is not None:
                field = field + v @ self.lateral[:, group]
            v[..., group] = _draw(-2.0 * (beta * field + tilt[..., group]), generator)
        return hidden


class ParallelTemperingSampler(BlockSampler):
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

    The sampler is used like a :class:`~dwave.plugins.torch.samplers.BlockSampler`: every call
    of :meth:`sample` reads the current biases of the model, so the chains follow a model that
    is being trained and serve as its negative phase, and the chains of all replicas are the
    buffer :attr:`state`, saved in :meth:`~torch.nn.Module.state_dict`.

    The sampler is correct in the limit of many sweeps only, and how many a model needs is not
    known in advance. :attr:`swap_rates` and :attr:`round_trips` can expose a ladder that does
    not work: a pair of replicas that hardly ever exchanges cuts the ladder in two, and without
    round trips the replica of the model is not fed from the base model. Good values of both
    rule out a broken ladder and nothing more: no diagnostic proves that a run was long enough.
    Agreement of the samples of chains started from different ``initial_states`` is evidence
    that the chains have forgotten their start, not proof.

    Conditional sampling (:meth:`sample` with partially observed spins, and ``complete``) and
    :meth:`sample_biases` are the block-Gibbs updates of
    :class:`~dwave.plugins.torch.samplers.BlockSampler` at unit inverse temperature, ``sweeps``
    of them per call; they do not involve the replicas. The number of sweeps is an argument of
    every call, for the replicas as well: a burn-in and the thinning between samples differ from
    call to call, so the sampler takes no ``schedule``, and the attribute it inherits is not
    read.

    Args:
        model (GraphRestrictedBoltzmannMachine): The model to sample from.
        betas (Iterable[float], optional): Increasing, non-negative inverse temperatures, one of
            which is 1. The first should be 0: only there do chains decorrelate in one sweep,
            and a ladder that starts above 0 has no source of fresh states. Without a base
            model, inverse temperatures above 1 are allowed: their replicas sample the model
            with its biases scaled up, which reads the model at several scales in one run.
            Defaults to ``None``, :func:`tempering_ladder`.
        base (torch.Tensor, optional): Linear biases of the independent base model, of shape
            ``(n_visible,)``, one per visible unit in the order of the model's ``visible_idx``.
            ``-torch.atanh(m.clamp(-0.98, 0.98))`` is the base model whose spins have the means
            ``m``, e.g. those of the data, which puts the easy end of the path closer to the
            model than the uniform distribution. Defaults to ``None``, the uniform distribution.
        colouring (Callable[[Hashable], Hashable], optional): A function mapping every node of
            ``model`` to its colour; adjacent nodes must have different colours. If ``None``, a
            greedy colouring is computed. Defaults to ``None``.
        num_chains (int): Number of Markov chains of every replica. Chains are independent of
            each other; successive samples of one chain are not. Defaults to 1.
        initial_states (torch.Tensor, optional): A tensor of ``±1`` values of shape
            ``(num_chains, model.n_nodes)`` from which the chains of every replica start. If
            ``None``, the visible units start from the base model and the hidden units at
            random. Defaults to ``None``.
        seed (int, optional): Seed of the sampler's private random number generator, as in
            :class:`~dwave.plugins.torch.samplers.BlockSampler`. Defaults to ``None``.

    Raises:
        TypeError: If ``model`` is not a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`.
        ValueError: If ``betas`` are not at least two increasing, finite, non-negative values
            including 1, ``base`` does not hold one finite bias per visible unit, ``betas``
            exceed 1 while a ``base`` is given (beyond the model, the path with a base model is
            not the model at another scale), or as
            :class:`~dwave.plugins.torch.samplers.BlockSampler` raises.

    Attributes:
        state (torch.Tensor): Buffer holding the current states of the chains of every replica,
            of shape ``(len(betas), num_chains, n_nodes)``, in the order of ``betas``.
        betas (tuple[float, ...]): The inverse temperatures of the replicas.
        base (torch.Tensor | None): The linear biases of the base model, a buffer, or ``None``.
    """

    base: torch.Tensor | None

    def __init__(
        self,
        model: GraphRestrictedBoltzmannMachine,
        betas: Iterable[float] | None = None,
        base: torch.Tensor | None = None,
        colouring: Callable[[Hashable], Hashable] | None = None,
        num_chains: int = 1,
        initial_states: torch.Tensor | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            _require_model(model),
            colouring=colouring,
            num_chains=num_chains,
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
        device = model.linear.device
        retained, summed, groups, self._lateral, base_retained = _path_layout(
            model, self.partition, base
        )
        # The buffers below are derived from the constructor arguments: they move with the
        # sampler and are not saved
        self.register_buffer(
            "base",
            None if base is None else torch.as_tensor(base).detach().to(model.linear, copy=True),
            persistent=False,
        )
        self.register_buffer("_retained", retained, persistent=False)
        self.register_buffer("_summed", summed, persistent=False)
        self.register_buffer("_base_retained", base_retained, persistent=False)
        self.register_buffer(
            "_group_idx", torch.cat(groups) if groups else retained[:0], persistent=False
        )
        self._group_ptr = (0, *torch.tensor([g.numel() for g in groups]).cumsum(0).tolist())

        # Every replica starts from the same chains: the given ones, or visible units drawn from
        # the base model beside hidden units drawn at random
        state = self.state
        if initial_states is None and base is not None:
            logits = -2.0 * base_retained.expand(num_chains, -1)
            state[:, retained] = _draw(logits, self._rng(state.device))
        self.state = state.unsqueeze(0).repeat(len(self.betas), 1, 1)

        self._sweeps = 0
        zeros = torch.zeros(len(self.betas) - 1, dtype=torch.float64, device=device)
        self.register_buffer("_accepted", zeros, persistent=False)
        self.register_buffer("_proposed", zeros.clone(), persistent=False)
        shape = (len(self.betas), num_chains)
        long_zeros = torch.zeros(shape, dtype=torch.long, device=device)
        self.register_buffer("_label", long_zeros, persistent=False)
        self.register_buffer("_last_end", long_zeros.clone(), persistent=False)
        self.register_buffer("_half_trips", long_zeros.clone(), persistent=False)
        self.reset_statistics()

    # ------------------------------------------------------------------ diagnostics --------------

    def reset_statistics(self) -> None:
        """Start :attr:`swap_rates` and :attr:`round_trips` anew, for example after a burn-in
        or a change of the model."""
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
    def round_trips(self) -> float:
        """Number of round trips completed since the last :meth:`reset_statistics`: journeys
        of a state between the lowest inverse temperature and the model's, there and back. The
        count is the total over the ``len(betas)`` states that the replicas of one chain pass
        among themselves, averaged over the chains; divided by ``len(betas)`` it is the number
        of round trips per state. Near zero, states hardly ever cross the ladder, the replica
        of the model is rarely fed from the base model, and its samples are little better than
        those of block-Gibbs sampling at unit inverse temperature."""
        return float((self._half_trips // 2).sum(0).double().mean())

    # ------------------------------------------------------------------ sampling -----------------

    def _path(self) -> _TemperedPath:
        """The path at the current biases of the model."""
        ptr = self._group_ptr
        groups = [self._group_idx[start:stop] for start, stop in zip(ptr[:-1], ptr[1:])]
        return _TemperedPath(
            self.model, self._retained, self._summed, groups, self._lateral, self._base_retained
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
                generator=self._rng(v.device),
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
        chains = torch.arange(v.shape[1], device=v.device)
        for end, rung in ((1, 0), (2, self._target)):  # a label that reaches the other end
            arrived = self._label[rung]
            seen = self._last_end[arrived, chains]
            self._half_trips[arrived, chains] += ((seen != 0) & (seen != end)).long()
            self._last_end[arrived, chains] = end

    @torch.no_grad()
    def sample(
        self, x: torch.Tensor | None = None, num_samples: int | None = None, sweeps: int = 1
    ) -> torch.Tensor:
        """Advance the replicas and return the chains of the model.

        Without ``x``, every replica performs ``sweeps`` sweeps, each an exchange of states
        between neighbouring replicas followed by a block-Gibbs update at the replica's own
        inverse temperature under the current biases of the model, and the chains of the replica
        at unit inverse temperature are returned. Successive calls continue the same chains:
        ``sampler.sample(sweeps=1000)`` burns them in, and
        ``torch.cat([sampler.sample(sweeps=50) for _ in range(20)])`` then collects twenty
        samples of every chain, fifty sweeps apart. With ``x``, the ``torch.nan`` entries of
        ``x`` are sampled conditioned on its ``±1`` entries by ``sweeps`` block-Gibbs sweeps at
        unit inverse temperature from random spins, as in
        :meth:`BlockSampler.sample <dwave.plugins.torch.samplers.BlockSampler.sample>`; the
        replicas are not involved. One sweep is exact when the unobserved spins of a row are
        not adjacent; adjacent ones need more.

        Args:
            x (torch.Tensor, optional): Partially observed spins of shape ``(..., n_nodes)`` with
                ``torch.nan`` marking the spins to sample. Defaults to ``None``.
            num_samples (int, optional): Number of conditional samples per row of ``x``.
                Defaults to ``None``, one sample per row. It belongs to conditional sampling:
                without ``x`` the number of samples is the number of chains.
            sweeps (int): Number of sweeps: of the replicas, or of the conditional sampling of
                ``x``. Defaults to 1.

        Raises:
            ValueError: If ``sweeps`` is not positive, or ``num_samples`` is given without ``x``
                or is not positive.

        Returns:
            torch.Tensor: Spins of shape ``(num_chains, n_nodes)`` if ``x`` is ``None``,
            otherwise of shape ``(..., num_samples, n_nodes)``.
        """
        if sweeps < 1:
            raise ValueError("`sweeps` should be a positive integer.")
        if x is not None:
            return self._sample_conditional(
                x, 1 if num_samples is None else num_samples, (1.0,) * sweeps
            )
        self._refuse_num_samples(num_samples)
        path = self._path()
        generator = self._rng(self.state.device)
        betas = torch.tensor(self.betas, dtype=torch.float64, device=self.state.device)
        beta = betas.to(self.state.dtype).view(-1, 1, 1)
        v = self.state[..., self._retained]
        for _ in range(sweeps):
            terms = path.terms(v)
            self._exchange(path, v, terms, betas)
            hidden = path.sweep(v, beta, terms[2], generator)
            self._sweeps += 1
        self.state[..., self._retained] = v
        self.state[..., self._summed] = hidden
        return self.state[self._target].clone()

    @torch.no_grad()
    def sample_biases(
        self, linear: torch.Tensor, quadratic: torch.Tensor, num_samples: int = 1, sweeps: int = 1
    ) -> torch.Tensor:
        """Performs block-Gibbs updates on a batch of Ising models given by their biases, as
        :meth:`BlockSampler.sample_biases
        <dwave.plugins.torch.samplers.BlockSampler.sample_biases>` does, with ``sweeps`` sweeps
        at unit inverse temperature from random spins. The replicas are not involved.

        Args:
            linear (torch.Tensor): Linear biases of shape ``(*batch, n_nodes)``, one model per
                batch element; ``(n_nodes,)`` for a single model.
            quadratic (torch.Tensor): Quadratic biases of the edges of shape
                ``(*batch, n_edges)``, in the order of the graph's edges.
            num_samples (int): Number of chains, i.e. samples, per model. Defaults to 1.
            sweeps (int): Number of sweeps. Defaults to 1.

        Raises:
            ValueError: If the biases have inconsistent shapes, or ``num_samples`` or ``sweeps``
                is not positive.

        Returns:
            torch.Tensor: Spins of shape ``(*batch, num_samples, n_nodes)``.
        """
        if sweeps < 1:
            raise ValueError("`sweeps` should be a positive integer.")
        return self._sample_biases(linear, quadratic, num_samples, (1.0,) * sweeps)


@dataclass(frozen=True)
class PartitionEstimate:
    r"""The estimate of :func:`annealed_importance_sampling`.

    Attributes:
        log_partition (torch.Tensor): The estimate of :math:`\log Z`, the logarithm of the
            partition function of the model, a 0-d tensor in ``torch.float64``: the logarithm of
            the mean of the weights. The mean of the weights is unbiased for :math:`Z`, so its
            logarithm errs towards too *small* a :math:`\log Z`, the more so the more the
            weights are spread, and a log likelihood computed with it towards too high a value.
            To first order in the reciprocal of the number of chains :math:`n`, the estimate
            has the standard error :math:`s = \sigma / (\mu \sqrt{n})`, where :math:`\mu` and
            :math:`\sigma` are the mean and the standard deviation of the weights, and the
            bias :math:`-s^2 / 2`. While the weights are close together, the bias is therefore
            far smaller than the spread of the estimate; when a few weights dominate, the
            expansion does not apply.
        log_weights (torch.Tensor): The logarithms of the importance weights of the chains, of
            shape ``(num_chains,)``, each the logarithm of an unbiased estimate of :math:`Z`.
            Their spread is the diagnostic of the estimate: when a few weights carry the mean,
            the estimate rests on a few chains, and more inverse temperatures are needed.
    """

    log_partition: torch.Tensor
    log_weights: torch.Tensor


@torch.no_grad()
def annealed_importance_sampling(
    model: GraphRestrictedBoltzmannMachine,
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
    observations ``x`` is ``-model.free_energy(x) - estimate.log_partition`` under a fully
    visible model and under a model whose hidden units are not adjacent, the models for which
    :meth:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine.free_energy` sums the
    hidden units out.

    Args:
        model (GraphRestrictedBoltzmannMachine): The model.
        betas (Iterable[float], optional): Increasing inverse temperatures from 0 to 1. Defaults
            to ``None``, 1000 evenly spaced ones.
        base (torch.Tensor, optional): Linear biases of the independent base model, of shape
            ``(n_visible,)``; see :class:`ParallelTemperingSampler`. A base model at the means of
            the data lowers the variance of the weights. Defaults to ``None``, the uniform
            distribution.
        colouring (Callable[[Hashable], Hashable], optional): A function mapping every node of
            ``model`` to its colour; adjacent nodes must have different colours. If ``None``, a
            greedy colouring is computed. Defaults to ``None``.
        num_chains (int): Number of chains, i.e. of weights. Defaults to 100.
        seed (int, optional): Seed of the random number generator of the chains. If ``None``,
            the global PyTorch generator is used. Defaults to ``None``.

    Raises:
        TypeError: If ``model`` is not a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`.
        ValueError: If ``betas`` are not increasing from 0 to 1, ``num_chains`` is not positive,
            ``base`` does not hold one finite bias per visible unit, or ``colouring`` is not a
            proper colouring.

    Returns:
        PartitionEstimate: The estimate of the logarithm of the partition function and the
        logarithms of the weights it is the mean of.
    """
    if num_chains < 1:
        raise ValueError("Number of chains should be a positive integer.")
    betas = torch.linspace(0.0, 1.0, 1000, dtype=torch.float64) if betas is None else betas
    betas = _validate_betas(betas, 0.0, 1.0)
    # A block sampler holds the colouring and the random number generator
    sampler = BlockSampler(_require_model(model), colouring=colouring, seed=seed)
    device, dtype = model.linear.device, model.linear.dtype
    generator = sampler._rng(device)
    retained, summed, groups, lateral, base_retained = _path_layout(
        model, sampler.partition, base
    )
    path = _TemperedPath(model, retained, summed, groups, lateral, base_retained)
    betas = betas.to(device)

    v = _draw(-2.0 * base_retained.expand(num_chains, -1), generator)
    log_weights = torch.zeros(num_chains, dtype=torch.float64, device=device)
    terms = path.terms(v)
    last = betas.numel() - 1
    for k in range(1, last + 1):
        log_weights += path.free_energy(terms, betas[k - 1]) - path.free_energy(terms, betas[k])
        if k < last:  # the chains are not read after the last weight
            path.sweep(v, betas[k].to(dtype), terms[2], generator)
            terms = path.terms(v)
    log_weights += path.log_base_partition
    log_partition = torch.logsumexp(log_weights, 0) - math.log(num_chains)
    return PartitionEstimate(log_partition=log_partition, log_weights=log_weights)
