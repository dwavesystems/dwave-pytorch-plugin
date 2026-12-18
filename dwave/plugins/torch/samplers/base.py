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

import abc

import torch

from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.models.boltzmann_machine import GraphRestrictedBoltzmannMachine
from dwave.plugins.torch.spins import validate_spins

__all__ = ["TorchSampler"]


class TorchSampler(torch.nn.Module, abc.ABC):
    """Base class for all PyTorch plugin samplers.

    A sampler is a :class:`torch.nn.Module` bound to the graph of a
    :class:`~dwave.plugins.torch.graph.GraphIndex`, which it holds as the submodule
    :attr:`model`. Consequently :meth:`~torch.nn.Module.to`, :meth:`~torch.nn.Module.cuda`,
    :meth:`~torch.nn.Module.state_dict` and friends act on the graph module and on the sampler's
    own state (e.g. persistent Markov chains) together.

    There are two ways to sample. :meth:`sample` draws from the biases that the bound module
    holds itself, its ``linear`` and ``quadratic`` tensors: a
    :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine` holds them as its
    parameters, and any other graph module that holds the two tensors is sampled alike.
    :meth:`sample` also draws partially observed spins given the observed ones, and
    :meth:`complete` fills in the hidden units of observed data with it, which is how the
    positive phase of
    :meth:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine.quasi_objective` is
    formed for models with hidden units that cannot be marginalized exactly; hidden units exist
    in the model class alone. :meth:`sample_biases` draws from Ising models on the same graph
    whose biases are given explicitly, one model per batch element, which is how the inputs of
    an :class:`~dwave.plugins.torch.nn.Ising` layer are sampled. Calling the sampler is
    equivalent to :meth:`sample`, keywords included: ``sampler(spins, sweeps=5)`` is
    ``sampler.sample(spins, sweeps=5)``. A sampler that cannot serve one of these
    calls raises :class:`NotImplementedError` and names the sampler that can: a
    :class:`~dwave.plugins.torch.samplers.ParallelTemperingSampler` tempers the bound model's
    own distribution and nothing else.

    Every call checks its inputs before it draws. Spins are checked by
    :func:`~dwave.plugins.torch.spins.validate_spins`, which states the convention: a
    floating-point tensor of ``-1`` and ``+1``. Biases are read through
    :meth:`~dwave.plugins.torch.graph.GraphIndex.resolve_biases` and must be finite, whether
    they are the module's own or given explicitly.

    A sampler of your own subclasses this class and implements :meth:`sample` and
    :meth:`sample_biases`. Three methods are there for subclasses: :meth:`model_biases` reads
    and checks the biases of the bound module, :meth:`validate_partial_spins` checks partially
    observed spins and tells the observed entries from the unknown ones, and
    :meth:`validate_chains` refuses chains that the model has left behind.

    Args:
        model (GraphIndex): The graph module the sampler is bound to: one that holds biases,
            such as a :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, to
            sample from them, or any :class:`~dwave.plugins.torch.graph.GraphIndex`, such as an
            :class:`~dwave.plugins.torch.nn.Ising` layer, to sample explicit biases on its graph.
    """

    def __init__(self, model: GraphIndex) -> None:
        super().__init__()
        if not isinstance(model, GraphIndex):
            raise TypeError(
                "`model` should be a GraphIndex, such as a GraphRestrictedBoltzmannMachine or an "
                f"Ising layer, got {type(model).__name__}."
            )
        self.model = model

    @abc.abstractmethod
    def sample(self, spins: torch.Tensor | None = None) -> torch.Tensor:
        """Draw samples from the biases that the bound module holds.

        Args:
            spins (torch.Tensor, optional): If ``None``, samples are drawn from the joint
                distribution of all model variables and returned with shape
                ``(num_samples, n_nodes)``. Otherwise ``spins`` is a floating-point tensor of
                shape ``(..., n_nodes)`` of partially observed spins: entries equal to
                ``torch.nan`` are sampled conditioned on the ``±1`` entries, which are kept
                fixed. The result has shape ``(..., num_samples, n_nodes)``. Spins in another
                floating dtype than the model's biases are converted to it, which is exact for
                ``±1``.

        Raises:
            TypeError: If :attr:`model` holds no biases of its own, or ``spins`` is not a
                tensor.
            ValueError: If ``spins`` has an integer or boolean dtype, does not have one column
                per node, or holds an entry other than ``-1``, ``+1`` and ``torch.nan``; or if a
                bias of the model is not finite.

        Returns:
            torch.Tensor: Spin samples with entries in ``{-1, +1}``, one column per node in the
            order of ``model.nodes``.
        """

    @abc.abstractmethod
    def sample_biases(self, linear: torch.Tensor, quadratic: torch.Tensor) -> torch.Tensor:
        """Draw samples from Ising models on the graph of :attr:`model` given by their biases.

        Args:
            linear (torch.Tensor): Linear biases of shape ``(*batch, n_nodes)``, one model per
                batch element; ``(n_nodes,)`` for a single model.
            quadratic (torch.Tensor): Quadratic biases of the edges of shape
                ``(*batch, n_edges)``, in the order of the graph's edges and in the dtype of
                ``linear``.

        Raises:
            TypeError: If ``linear`` or ``quadratic`` is not a tensor.
            ValueError: If the biases are not finite floating-point tensors of one dtype with
                one entry per node and per edge for the same batch of models.

        Returns:
            torch.Tensor: Spins with entries in ``{-1, +1}`` of shape
            ``(*batch, num_samples, n_nodes)``, where the number of samples per model is
            determined by the sampler.
        """

    def forward(self, spins: torch.Tensor | None = None, **kwargs) -> torch.Tensor:
        """Alias of :meth:`sample`: ``spins`` and every keyword argument are passed on, so that
        calling the sampler takes what :meth:`sample` of its class takes."""
        return self.sample(spins, **kwargs)

    def complete(self, spins: torch.Tensor, **kwargs) -> torch.Tensor:
        """Complete observed visible spins with samples of the hidden units.

        For every row of ``spins``, the hidden units of the model are sampled conditioned on the
        observed spins with :meth:`sample`. The result is suitable as the ``data`` argument of
        :meth:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine.quasi_objective`: its
        visible entries are the observations themselves, so gradients propagate to ``spins``,
        and its hidden entries are samples, which are constants.

        With completed observations, the data term of the objective is a Monte Carlo estimate
        like the model term: the hidden units are filled in with samples, where a model whose
        hidden units are not adjacent sums them out in closed form. The estimate is as good as
        the conditional samples. A :class:`~dwave.plugins.torch.samplers.BlockSampler` starts
        the hidden units of every row at random and sweeps them ``sweeps`` times with the
        visible spins held fixed, a number that every call states:
        ``sampler.complete(spins, sweeps=5)``. That is a short Markov chain. With the Gibbs update,
        one sweep draws hidden units that are not adjacent exactly from their distribution given
        the observation. Hidden units that are adjacent, and all hidden units under the
        Metropolis update, follow that distribution only approximately, the closer the more
        sweeps they take: give them several.

        Args:
            spins (torch.Tensor): Observed spins of shape ``(..., n_visible)`` with one column
                per visible node, in the order of
                :attr:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine.visible_idx`.
                Every entry is ``-1`` or ``+1``; the dtype is floating, as in :meth:`sample`.
            **kwargs: Keyword arguments passed on to :meth:`sample`: ``sweeps`` and
                ``num_samples`` of a :class:`~dwave.plugins.torch.samplers.BlockSampler`, the
                keywords of the wrapped sampler for a
                :class:`~dwave.plugins.torch.samplers.DimodSampler`.

        Raises:
            TypeError: If :attr:`model` is not a
                :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, the one
                class with hidden units, or ``spins`` is not a tensor.
            ValueError: If ``spins`` has an integer or boolean dtype, does not have one column
                per visible node, or holds an entry other than ``-1`` and ``+1``.

        Returns:
            torch.Tensor: Spins of shape ``(..., num_samples, n_nodes)``.
        """
        model = self.model
        if not isinstance(model, GraphRestrictedBoltzmannMachine):
            raise TypeError(
                "Completing observations fills in hidden units, which only a "
                "GraphRestrictedBoltzmannMachine has; this sampler is bound to a "
                f"{type(model).__name__}."
            )
        padded = model.pad_visible(spins)  # checks the observations
        with torch.no_grad():
            samples = self.sample(padded, **kwargs)
        # The number of samples is spelled out: a batch without rows leaves `-1` ambiguous
        samples = samples.reshape(*spins.shape[:-1], samples.shape[-2], model.n_nodes).clone()
        samples[..., model.visible_idx] = spins.unsqueeze(-2).to(samples)
        return samples

    def model_biases(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The biases that the bound module holds, for a subclass to draw from in :meth:`sample`.

        The biases are read at every call, so a sampler follows a model that is being trained.
        They are checked by :meth:`~dwave.plugins.torch.graph.GraphIndex.resolve_biases` and
        detached: a draw carries no gradient.

        Raises:
            TypeError: If the bound module holds no biases of its own.
            ValueError: If a bias is not finite: no distribution is defined to draw from.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The linear biases, of shape ``(n_nodes,)``, and
            the quadratic biases of the edges, of shape ``(n_edges,)``.
        """
        try:
            linear, quadratic = self.model.resolve_biases()
        except TypeError:
            raise TypeError(
                f"This sampler is bound to a {type(self.model).__name__}, which holds no biases "
                "of its own to sample. Bind it to a module that holds `linear` and `quadratic`, "
                "such as a GraphRestrictedBoltzmannMachine, or sample explicit biases with "
                "`sample_biases`."
            ) from None
        return linear.detach(), quadratic.detach()

    @staticmethod
    def validate_chains(chains: torch.Tensor, linear: torch.Tensor) -> None:
        """Raise unless persistent chains have the dtype and the device of the biases they are
        swept with, for a subclass that keeps chains in a buffer.

        The two differ after the model alone was cast or moved, which leaves the chains of the
        samplers built before behind.

        Args:
            chains (torch.Tensor): The chains that the sampler keeps.
            linear (torch.Tensor): The linear biases of the model, as :meth:`model_biases`
                returns them.

        Raises:
            RuntimeError: If the dtypes or the devices differ.
        """
        if chains.dtype != linear.dtype or chains.device != linear.device:
            raise RuntimeError(
                f"The chains of the sampler are {chains.dtype} on {chains.device}, but the "
                f"biases of the model are {linear.dtype} on {linear.device}: the model was cast "
                "or moved after the sampler was built, directly or through another sampler. Cast "
                "or move this sampler, which converts its model and its chains together, for "
                "example `sampler.to(model.linear.dtype)` or `sampler.to(model.linear.device)`."
            )

    def validate_partial_spins(
        self, spins: torch.Tensor, linear: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Size]:
        """Validate partially observed spins, move them to the device and dtype of the model's
        biases, and flatten their batch dimensions, for a subclass to sample the unknown spins
        in :meth:`sample`.

        Args:
            spins (torch.Tensor): Floating-point tensor of shape ``(..., n_nodes)`` with ``±1``
                (observed) and ``torch.nan`` (to be sampled) entries.
            linear (torch.Tensor, optional): Linear biases whose device and dtype the spins
                take. Defaults to ``None``, the bound module's own.

        Raises:
            TypeError: If ``spins`` is not a tensor, or the bound module holds no biases of its
                own.
            ValueError: If ``spins`` has an integer or boolean dtype, has the wrong trailing
                dimension or contains values other than ``±1`` and ``torch.nan``.

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Size]: The validated spins flattened to shape
            ``(batch, n_nodes)``, a boolean mask of the same shape that is ``True`` where spins
            are observed (clamped), and the batch shape ``(...)`` of ``spins`` with which to
            restore the leading dimensions of the result.
        """
        if linear is None:
            linear, _ = self.model_biases()
        n_nodes = self.model.n_nodes
        validate_spins(spins, "spins", dim=n_nodes, unknown=True)
        batch_shape = spins.shape[:-1]
        spins = spins.to(device=linear.device, dtype=linear.dtype)
        spins = spins.reshape(-1, n_nodes)
        clamp_mask = ~torch.isnan(spins)
        return spins, clamp_mask, batch_shape
