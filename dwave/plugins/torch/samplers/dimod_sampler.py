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
"""A dimod sampler behind the calls of the plugin's samplers, and the conversions between
tensors and dimod objects that it submits and reads."""

from __future__ import annotations

import inspect
import math
from collections.abc import Hashable, Sequence
from typing import Any

import dimod
import torch

from dwave.plugins.torch import functional
from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.samplers.base import TorchSampler

__all__ = ["DimodSampler", "sampleset_to_tensor", "to_bqm"]


def sampleset_to_tensor(
    ordered_vars: Sequence[Hashable], sample_set: dimod.SampleSet
) -> torch.Tensor:
    """Converts a ``dimod.SampleSet`` to a ``torch.Tensor`` of spins with one row per read.

    The rows are spins whatever the variable type of the sample set: the bits ``b`` of a sample
    set in ``BINARY`` become the spins ``2 * b - 1``.

    Aggregated samples, i.e. those with ``num_occurrences > 1``, are repeated accordingly, so
    that every row of the result has equal weight and statistics of all the rows are statistics
    of the reads. The rows keep the order of the sample set, with the repeats of a sample next
    to each other. A sampler that aggregates its reads may also sort them, for example by
    energy: the first rows are then not a random part of the reads, so shuffle the rows before
    splitting them.

    Args:
        ordered_vars (Sequence[Hashable]): The desired order of the columns.
        sample_set (dimod.SampleSet): A sample set in the ``SPIN`` or the ``BINARY`` variable
            type.

    Raises:
        ValueError: If the variable type of the sample set is neither ``SPIN`` nor ``BINARY``.

    Returns:
        torch.Tensor: The samples as a ``(num_reads, len(ordered_vars))`` tensor of
        ``torch.float32`` on the CPU, with entries in ``{-1, +1}``.
    """
    if sample_set.vartype not in (dimod.SPIN, dimod.BINARY):
        raise ValueError(
            "Only a sample set in the SPIN or the BINARY variable type holds spins, got "
            f"{sample_set.vartype.name}."
        )
    var_to_sample_i = {v: i for i, v in enumerate(sample_set.variables)}
    permutation = [var_to_sample_i[v] for v in ordered_vars]
    record = sample_set.record
    sample = torch.as_tensor(record.sample[:, permutation], dtype=torch.float32)
    if sample_set.vartype is dimod.BINARY:
        sample = 2.0 * sample - 1.0
    # astype copies the field of the record array, which torch cannot view
    repeats = torch.as_tensor(record.num_occurrences.astype("int64"))
    return torch.repeat_interleave(sample, repeats, dim=0)


def _checked_range(bounds: Sequence[float] | None, name: str) -> tuple[float, float] | None:
    """Clipping bounds as a pair ``(low, high)`` of floats, or ``None`` for no clipping.

    Raises:
        ValueError: If ``bounds`` is not a pair of numbers with ``low <= high``.
    """
    if bounds is None:
        return None
    try:
        low, high = (float(bound) for bound in bounds)
    except (TypeError, ValueError):
        raise ValueError(
            f"`{name}` should be a pair (low, high) of numbers, got {bounds!r}."
        ) from None
    if not low <= high:  # also refuses a bound that is NaN
        raise ValueError(
            f"`{name}` should be a pair (low, high) with low <= high, got {bounds!r}: clipping to "
            "a range in the other order would set every bias to its second entry."
        )
    return low, high


def _scale_and_clip(
    biases: torch.Tensor, prefactor: float, bounds: tuple[float, float] | None
) -> tuple[torch.Tensor, int]:
    """Multiplies ``biases`` by ``prefactor`` and then clips them to ``bounds``, if given.

    Returns:
        tuple[torch.Tensor, int]: The scaled and clipped biases, and the number of them that the
        clipping changed.
    """
    scaled = prefactor * biases
    if bounds is None:
        return scaled, 0
    clipped = scaled.clip(*bounds)
    return clipped, int((clipped != scaled).sum())


def to_bqm(
    graph: GraphIndex,
    linear: torch.Tensor | None = None,
    quadratic: torch.Tensor | None = None,
    prefactor: float = 1.0,
    linear_range: tuple[float, float] | None = None,
    quadratic_range: tuple[float, float] | None = None,
) -> dimod.BinaryQuadraticModel:
    """Converts an Ising model on a graph to a ``dimod.BinaryQuadraticModel``.

    The biases are multiplied by ``prefactor`` and then clipped to ``linear_range`` and
    ``quadratic_range`` (if given), which is how a model is prepared for a sampler that samples
    at an inverse temperature of its own and accepts bounded biases only, e.g. a quantum
    annealer. The model is built from the tensors directly; ``bqm.to_ising()`` gives dimod's
    Ising dictionaries if they are needed.

    Args:
        graph (GraphIndex): The graph of the model, for example a
            :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`, converted with
            its own biases as ``to_bqm(model)``, or an :class:`~dwave.plugins.torch.nn.Ising`
            layer. Its nodes label the variables and its edges are the interactions.
        linear (torch.Tensor, optional): Linear biases of shape ``(graph.n_nodes,)``, in the
            order of ``graph.nodes``. Defaults to ``None``, the graph module's own.
        quadratic (torch.Tensor, optional): Quadratic biases of shape ``(graph.n_edges,)``, in
            the order of ``graph.edges`` and in the dtype of ``linear``. Defaults to ``None``,
            the graph module's own.
        prefactor (float): The factor that multiplies all biases before they are clipped;
            finite. Defaults to 1.
        linear_range (tuple[float, float], optional): Minimum and maximum of the linear biases,
            in this order.
        quadratic_range (tuple[float, float], optional): Minimum and maximum of the quadratic
            biases, in this order.

    Raises:
        TypeError: If biases are left out and the graph module holds none of its own, or a
            bias is not a tensor.
        ValueError: If the number of biases does not match the number of nodes or edges; the
            biases are not finite values of one floating dtype, as
            :meth:`~dwave.plugins.torch.graph.GraphIndex.validate_biases` requires;
            ``prefactor`` is not finite; or a range is not a pair ``(low, high)`` with
            ``low <= high``.

    Returns:
        dimod.BinaryQuadraticModel: The (scaled and clipped) model in the ``SPIN`` vartype, with
        its variables in the order of ``graph.nodes``.
    """
    # One model, not a batch: the shapes that `resolve_biases` accepts for a batch are refused
    for name, biases, size, unit in (
        ("linear", linear, graph.n_nodes, "node"),
        ("quadratic", quadratic, graph.n_edges, "edge"),
    ):
        if isinstance(biases, torch.Tensor) and tuple(biases.shape) != (size,):
            raise ValueError(
                f"Expected {size} {name} biases (one per {unit}), got shape "
                f"{tuple(biases.shape)}."
            )
    linear, quadratic = graph.resolve_biases(linear, quadratic)  # finite, in one floating dtype
    if not math.isfinite(prefactor):
        raise ValueError(f"`prefactor` should be finite, got {prefactor}.")
    linear_range = _checked_range(linear_range, "linear_range")
    quadratic_range = _checked_range(quadratic_range, "quadratic_range")
    linear = _scale_and_clip(linear.detach(), prefactor, linear_range)[0].cpu().numpy()
    quadratic = _scale_and_clip(quadratic.detach(), prefactor, quadratic_range)[0].cpu().numpy()
    interactions = (graph.edge_idx_i.cpu().numpy(), graph.edge_idx_j.cpu().numpy(), quadratic)
    return dimod.BinaryQuadraticModel.from_numpy_vectors(
        linear, interactions, 0.0, "SPIN", variable_order=list(graph.nodes)
    )


def _known_keywords(sampler: Any) -> set[str] | None:
    """The keyword arguments that a dimod sampler knows, or ``None`` if it does not say.

    A dimod sampler lists the keyword arguments it accepts in its ``parameters``, and a composite
    adds those of the samplers it wraps. Some composites leave out keywords that their
    ``sample`` method names itself, so those count as known too, for the sampler and for every
    sampler it wraps (its ``children``). A sampler without ``sample`` is read at its
    ``sample_ising``.
    """
    listed = getattr(sampler, "parameters", None)
    if listed is None:
        return None
    known = set(listed)
    try:  # the parameters that the method names after the model it is given
        if hasattr(sampler, "sample"):
            named = list(inspect.signature(sampler.sample).parameters.values())[1:]
        else:
            named = list(inspect.signature(sampler.sample_ising).parameters.values())[2:]
    except (AttributeError, TypeError, ValueError):
        named = []
    known.update(p.name for p in named if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))
    for child in getattr(sampler, "children", ()):
        known |= _known_keywords(child) or set()
    return known


class DimodSampler(TorchSampler):
    """PyTorch plugin wrapper for a dimod sampler.

    Unconditional sampling submits the model, multiplied by ``prefactor`` and clipped to the
    given ranges (see :meth:`to_bqm`), to :meth:`dimod.Sampler.sample`, or to ``sample_ising``
    if the wrapped object offers that method alone. Conditional sampling submits, for every row
    of partially observed spins, the Ising model of the unobserved variables on the subgraph
    they induce. That model is the submitted model given the observed spins, so both calls
    sample one model. Its quadratic biases are the scaled and clipped couplings among the
    unobserved variables. Its linear biases are their effective fields: the scaled and clipped
    linear biases plus the scaled and clipped couplings to the observed spins. An effective
    field outside ``linear_range`` is clipped to it, like every linear bias that is submitted,
    and the reads of that row then follow another distribution than the conditional one.
    :meth:`sample_biases` submits a batch of Ising models given by their biases, scaled and
    clipped like the model, one model after the other.

    Every submission is one call of the wrapped sampler, so conditional sampling makes one call
    per row and :meth:`sample_biases` one call per model. Keyword arguments of a sampling call
    are passed on to the wrapped sampler for that call and take precedence over
    ``sample_kwargs``, e.g. ``sampler.sample(num_reads=1000)``. A keyword that the wrapped
    sampler does not know raises :class:`TypeError` instead of being dropped; the number of rows
    of a call is the sampler's ``num_reads``, not a ``num_samples``.

    Every model is submitted on its own graph: the variables of the binary quadratic model are
    the nodes and its interactions the edges, and this class maps nothing onto another graph.
    For a quantum annealer, the model is therefore defined on the annealer's own graph, with
    qubits as its nodes and couplers as its edges. A model on another graph is mapped by the
    wrapped sampler, which may be a composition of Ocean's composites:
    ``FixedEmbeddingComposite(SpinReversalTransformComposite(qpu), embedding)`` represents every
    node by a *chain* of qubits and returns the reads in the variables of the model. Give it one
    embedding of the whole graph, which also serves the subgraphs that conditional sampling
    submits. A composite that embeds its first submission and reuses that embedding, such as
    ``LazyFixedEmbeddingComposite``, raises an error at a later submission with a variable that
    the first one lacked. Chains of qubits change the reads. A read in which the qubits of a
    chain disagree is settled by the composite, by default by a majority vote in which a tie
    goes to ``+1``, so that a broken chain of two qubits always reads ``+1``. Such a read no
    longer follows the model, and how often chains break depends on ``chain_strength``, a
    keyword of the embedding composite. The share of broken chains of every read is
    ``sampler.sample_set.record.chain_break_fraction``. The reads in which every chain is
    intact follow the model if the wrapped sampler draws the embedded problem from its
    Boltzmann distribution at unit inverse temperature, which a quantum annealer is not
    guaranteed to do: intact chains are necessary, not sufficient. ``prefactor`` and the two
    ranges act on the biases of the model before the composite embeds them: they neither scale
    nor clip ``chain_strength``, which is therefore chosen against the scaled biases. An
    inverse temperature fitted to reads from chains of qubits moves with the chain strength as
    well, so it is not the device's alone: fit it on a model of the wrapped sampler's own
    graph, which needs no chains, and set the prefactor from that. The guide of the samplers
    measures what chains do to the reads of a classical stand-in for a quantum annealer.

    The reads follow the model only as far as the wrapped sampler draws from the Boltzmann
    distribution of the biases it is given, at unit inverse temperature. A device at another
    inverse temperature is accounted for by ``prefactor``. A bias that is clipped is submitted
    at another value than the model's, so the reads are then those of another model:
    :attr:`num_clipped` counts the biases that the latest call clipped. The reads of a quantum
    annealer are not guaranteed to be Boltzmann samples at any inverse temperature:
    :func:`~dwave.plugins.torch.pseudolikelihood.fit_inverse_temperature` then estimates an
    *effective* inverse temperature, an estimate of 1 says that the reads have the inverse
    temperature of the model and not that they follow its distribution, and a gradient computed
    from such reads is approximate beyond its Monte Carlo noise. The rows of a call are spins
    in the order of the wrapped sampler's answer, which need not be the order of the reads: see
    :func:`sampleset_to_tensor`.

    Args:
        model (GraphIndex): The model to sample from, or the graph module (for example an Ising
            layer) on whose graph explicit biases are sampled.
        sampler (dimod.Sampler): Dimod sampler: an object whose ``sample`` method takes a binary
            quadratic model, or one that offers ``sample_ising`` alone, and returns a
            :class:`dimod.SampleSet`.
        prefactor (float): The factor that multiplies the biases before the wrapped sampler gets
            them. A sampler that draws from the Boltzmann distribution of the biases it is
            given at unit inverse temperature, as the Metropolis and Gibbs samplers of a CPU
            usually do, takes the default of 1. A device that samples at an inverse temperature
            beta of its own, such as a quantum annealer, takes 1/beta.
            :func:`~dwave.plugins.torch.pseudolikelihood.fit_inverse_temperature` of reads drawn
            with a prefactor estimates beta times that prefactor, so dividing the prefactor by
            the estimate brings the reads to the inverse temperature of the model::

                fit = fit_inverse_temperature(model, sampler.sample())
                if fit.beta == torch.inf:  # too cold to measure
                    sampler.prefactor /= 2
                elif fit.beta > 0:
                    sampler.prefactor /= float(fit.beta)
                else:
                    raise ValueError("the reads contradict the model's biases")

            Sample and fit again after a change of the prefactor: the goal is an estimate of 1.
            An estimate that is infinite or not positive gives no prefactor. An infinite one
            says that no spin of any read is excited against its effective field: the reads are
            too cold for the estimate, that is, their inverse temperature is too high to
            measure, hence the halved prefactor. A negative one says that the reads contradict
            the biases, usually a sign error upstream, which no prefactor repairs. The
            prefactor must be finite and positive, at construction and whenever the attribute
            is assigned, so a division by such an estimate raises :class:`ValueError`. A sampler
            that rescales the biases it is given undoes the prefactor: for a D-Wave quantum
            annealer, pass ``auto_scale=False`` among ``sample_kwargs``. Defaults to 1.
        linear_range (tuple[float, float], optional): Linear biases are clipped to
            ``linear_range``, a pair ``(low, high)`` with ``low <= high``, prior to sampling.
            This clipping occurs after the multiplication by ``prefactor``. When None, no
            clipping is applied. Defaults to None.
        quadratic_range (tuple[float, float], optional): Quadratic biases are clipped to
            ``quadratic_range``, a pair ``(low, high)`` with ``low <= high``, prior to sampling.
            This clipping occurs after the multiplication by ``prefactor``. When None, no
            clipping is applied. Defaults to None.
        sample_kwargs (dict[str, Any], optional): Keyword arguments for the dimod sampler,
            passed with every submission. A seed among them is therefore the same for every
            submission, which repeats the random numbers of a seeded sampler from call to call.
            A dimod sampler lists the keyword arguments it accepts in its ``parameters``. A
            keyword that it does not know raises :class:`TypeError`, here and in every sampling
            call: one that neither the sampler nor a sampler it wraps lists there or names in
            the signature of its ``sample`` method (of ``sample_ising``, for an object without
            ``sample``). The keywords of a wrapped object without ``parameters`` are not
            checked.

    Raises:
        TypeError: If the wrapped sampler does not know a keyword of ``sample_kwargs``.
        ValueError: If ``prefactor`` is not finite and positive, or a range is not a pair
            ``(low, high)`` with ``low <= high``.

    Attributes:
        sampler (dimod.Sampler): The wrapped dimod sampler.
        sample_kwargs (dict[str, Any]): Keyword arguments passed to the dimod sampler.
    """

    def __init__(
        self,
        model: GraphIndex,
        sampler: dimod.Sampler,
        prefactor: float = 1.0,
        linear_range: tuple[float, float] | None = None,
        quadratic_range: tuple[float, float] | None = None,
        sample_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model)
        self.sampler = sampler
        self.prefactor = prefactor
        self.linear_range = linear_range
        self.quadratic_range = quadratic_range
        self.sample_kwargs = dict(sample_kwargs or {})
        self._sampler_kwargs({})  # refuses a keyword that the wrapped sampler does not know
        self._sample_set: dimod.SampleSet | None = None
        self._num_clipped = (0, 0)

    @property
    def prefactor(self) -> float:
        """The factor that multiplies the biases before they are clipped and submitted.
        Assigning a value that is not finite and positive raises :class:`ValueError`."""
        return self._prefactor

    @prefactor.setter
    def prefactor(self, prefactor: float) -> None:
        value = float(prefactor)
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(
                f"`prefactor` should be finite and positive, got {value}. Dividing it by an "
                "estimate of the inverse temperature that is infinite or not positive gives no "
                "prefactor: see `DimodSampler`."
            )
        self._prefactor = value

    @property
    def linear_range(self) -> tuple[float, float] | None:
        """The range ``(low, high)`` that linear biases are clipped to, or ``None``. Assigning a
        range with ``low > high`` raises :class:`ValueError`."""
        return self._linear_range

    @linear_range.setter
    def linear_range(self, bounds: tuple[float, float] | None) -> None:
        self._linear_range = _checked_range(bounds, "linear_range")

    @property
    def quadratic_range(self) -> tuple[float, float] | None:
        """The range ``(low, high)`` that quadratic biases are clipped to, or ``None``.
        Assigning a range with ``low > high`` raises :class:`ValueError`."""
        return self._quadratic_range

    @quadratic_range.setter
    def quadratic_range(self, bounds: tuple[float, float] | None) -> None:
        self._quadratic_range = _checked_range(bounds, "quadratic_range")

    @property
    def sample_set(self) -> dimod.SampleSet:
        """The sample set returned by the dimod sampler in the latest sampling call (for
        conditional sampling and for :meth:`sample_biases`, the one of the last row), in the
        variable type of the sampler's answer.

        Raises:
            RuntimeError: If nothing has been sampled yet.
        """
        if self._sample_set is None:
            # NOTE: an AttributeError would be swallowed by ``torch.nn.Module.__getattr__``
            raise RuntimeError("no samples found; call 'sample()' first")
        return self._sample_set

    @property
    def num_clipped(self) -> tuple[int, int]:
        """The numbers of linear and of quadratic biases that the latest call clipped, as a pair
        ``(linear, quadratic)``; ``(0, 0)`` before the first call.

        A clipped bias is submitted at the end of its range instead of its scaled value, so a
        count above zero says that the reads come from another model. :meth:`sample` without
        arguments and :meth:`to_bqm` count the biases of the model, and :meth:`to_bqm` submits
        nothing, which makes it the way to count before sampling. :meth:`sample_biases` counts
        over all its models. :meth:`sample` with partially observed spins counts the biases of
        the model once, and adds to the linear count the effective fields of its rows that
        ``linear_range`` clipped.
        """
        return self._num_clipped

    def _scaled(
        self, linear: torch.Tensor, quadratic: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Biases as they are submitted: multiplied by :attr:`prefactor` and clipped to
        :attr:`linear_range` and :attr:`quadratic_range`. The numbers of clipped biases are
        added to :attr:`num_clipped`."""
        linear, clipped_linear = _scale_and_clip(linear, self.prefactor, self.linear_range)
        quadratic, clipped_quadratic = _scale_and_clip(
            quadratic, self.prefactor, self.quadratic_range
        )
        self._num_clipped = (
            self._num_clipped[0] + clipped_linear,
            self._num_clipped[1] + clipped_quadratic,
        )
        return linear, quadratic

    def to_bqm(self) -> dimod.BinaryQuadraticModel:
        """The model as it is submitted to the dimod sampler: the binary quadratic model of its
        biases multiplied by :attr:`prefactor` and clipped to :attr:`linear_range` and
        :attr:`quadratic_range`. :attr:`num_clipped` then holds the numbers of clipped biases.

        Raises:
            TypeError: If the bound module holds no biases of its own.
            ValueError: If a bias of the model is not finite.

        Returns:
            dimod.BinaryQuadraticModel: The model in the ``SPIN`` vartype with its variables in
            the order of the nodes; see the function :func:`to_bqm` of this module.
        """
        linear, quadratic = self.model_biases()
        self._num_clipped = (0, 0)
        return to_bqm(self.model, *self._scaled(linear, quadratic))

    def _sampler_kwargs(self, sample_kwargs: dict[str, Any]) -> dict[str, Any]:
        """The keyword arguments of the submissions of one call: those of the call, which take
        precedence, and :attr:`sample_kwargs`.

        Raises:
            TypeError: If the wrapped sampler lists the keyword arguments it accepts in its
                ``parameters`` and does not know a keyword: neither it nor a sampler it wraps
                lists the keyword or names it in the signature of its ``sample`` method.
        """
        kwargs = {**self.sample_kwargs, **sample_kwargs}
        accepted = _known_keywords(self.sampler)
        if accepted is None:  # the wrapped object does not say which keywords it accepts
            return kwargs
        unknown = [key for key in kwargs if key not in accepted]
        if unknown:
            hint = (
                " The number of rows that a dimod sampler returns is its number of reads, "
                "`num_reads`."
                if "num_samples" in unknown
                else ""
            )
            raise TypeError(
                f"The wrapped {type(self.sampler).__name__} accepts no keyword argument "
                f"{', '.join(repr(key) for key in unknown)}.{hint} It accepts: "
                f"{', '.join(sorted(map(str, accepted))) or 'none'}."
            )
        return kwargs

    def _submit(
        self, bqm: dimod.BinaryQuadraticModel, nodes: tuple, kwargs: dict[str, Any]
    ) -> torch.Tensor:
        """Submit a binary quadratic model to the dimod sampler with the keyword arguments
        ``kwargs`` and return the reads as a CPU tensor of spins with one column per node of
        ``nodes``, in that order. A sampler without ``sample`` is given the model through its
        ``sample_ising``."""
        if hasattr(self.sampler, "sample"):
            self._sample_set = self.sampler.sample(bqm, **kwargs)
        else:
            linear, quadratic, _ = bqm.to_ising()  # the offset is zero
            self._sample_set = self.sampler.sample_ising(linear, quadratic, **kwargs)
        return sampleset_to_tensor(nodes, self._sample_set)

    def _stack_reads(
        self, results: list[torch.Tensor], batch_shape: torch.Size, num_reads: int
    ) -> torch.Tensor:
        """The reads of the submissions of one call as a tensor of shape
        ``(*batch_shape, num_reads, n_nodes)``; ``num_reads`` is used when there was no
        submission to tell the number of reads.

        Raises:
            ValueError: If the sampler returned different numbers of reads for different models.
        """
        n_nodes = self.model.n_nodes
        if not results:  # a batch without rows
            return torch.empty(*batch_shape, num_reads, n_nodes)
        sizes = {result.shape[0] for result in results}
        if len(sizes) > 1:
            raise ValueError(
                f"Expected all samples to have shape ({results[0].shape[0]}, {n_nodes}), got "
                f"sample sizes {sorted(sizes)}."
            )
        return torch.stack(results).reshape(*batch_shape, results[0].shape[0], n_nodes)

    def sample(self, spins: torch.Tensor | None = None, **sample_kwargs: Any) -> torch.Tensor:
        """Sample the biases of the model with the dimod sampler and return its reads as spins.

        Args:
            spins (torch.Tensor, optional): Partially observed spins of shape ``(..., n_nodes)``
                in a floating dtype; entries equal to ``torch.nan`` are sampled, ``±1`` entries
                are kept fixed. Another floating dtype than that of the model's biases is
                converted to it. If ``None``, samples are drawn from the joint distribution.
            **sample_kwargs: Keyword arguments for the dimod sampler that apply to this call and
                take precedence over :attr:`sample_kwargs`, for example ``num_reads``.

        Raises:
            TypeError: If the bound module holds no biases of its own, ``spins`` is not a
                tensor, or the wrapped sampler does not know a keyword argument.
            ValueError: If ``spins`` has an integer or boolean dtype or an invalid shape,
                contains values other than ``±1`` or ``torch.nan``, a bias of the model is not
                finite, or the sampler returns a different number of samples for different rows.

        Returns:
            torch.Tensor: Spins with entries in ``{-1, +1}`` of shape ``(num_reads, n_nodes)`` if
            ``spins`` is ``None`` and ``(..., num_reads, n_nodes)`` otherwise, in the dtype and
            on the device of the model's biases. A row of ``spins`` without a ``torch.nan``
            entry needs no submission; it is returned ``num_reads`` times, once if the keyword
            arguments name no ``num_reads``.
        """
        model = self.model
        linear, quadratic = self.model_biases()
        kwargs = self._sampler_kwargs(sample_kwargs)
        self._num_clipped = (0, 0)

        if spins is None:
            bqm = to_bqm(model, *self._scaled(linear, quadratic))
            return self._submit(bqm, model.nodes, kwargs).to(linear)

        spins, clamp_mask, batch_shape = self.validate_partial_spins(spins, linear)
        like, n_nodes = linear, model.n_nodes
        # The number of reads of a row that needs no submission
        num_reads = int(kwargs.get("num_reads") or 1)

        # The biases as `sample()` submits them, scaled and clipped, and the effective fields
        # that they give the free variables under the observed spins, for all rows at once (an
        # unknown spin, set to zero, contributes nothing): the model of a row is the submitted
        # model given its observed spins.
        linear, quadratic = self._scaled(linear, quadratic)
        with torch.no_grad():
            fields = functional.scattered_effective_field(
                torch.nan_to_num(spins, nan=0.0),
                linear,
                quadratic,
                model.edge_idx_i,
                model.edge_idx_j,
            ).cpu()
        quadratic = quadratic.cpu()
        spins_cpu, free_cpu = spins.cpu(), (~clamp_mask).cpu()
        edge_idx_i, edge_idx_j = model.edge_idx_i.cpu(), model.edge_idx_j.cpu()
        clipped_fields = 0

        # The free variables of a row induce a subgraph of the model; rows with the same pattern of
        # free variables (for example the hidden units of every observation) share it.
        subgraphs: dict[bytes, tuple[torch.Tensor, torch.Tensor, GraphIndex]] = {}
        results = []
        for row in range(spins_cpu.shape[0]):
            free = free_cpu[row]
            key = free.numpy().tobytes()
            if key not in subgraphs:
                free_idx = torch.nonzero(free).flatten()
                free_edges = torch.nonzero(free[edge_idx_i] & free[edge_idx_j]).flatten()
                subgraph = GraphIndex(
                    [model.nodes[k] for k in free_idx.tolist()],
                    [model.edges[k] for k in free_edges.tolist()],
                )
                subgraphs[key] = (free_idx, free_edges, subgraph)
            free_idx, free_edges, subgraph = subgraphs[key]

            if not subgraph.n_nodes:
                results.append(spins_cpu[row].expand(num_reads, n_nodes).clone())
                continue

            # The couplings are scaled and clipped already; the fields are the linear biases of
            # this submission and are clipped as such
            row_fields, clipped = _scale_and_clip(fields[row, free_idx], 1.0, self.linear_range)
            clipped_fields += clipped
            bqm = to_bqm(subgraph, row_fields, quadratic[free_edges])
            free_samples = self._submit(bqm, subgraph.nodes, kwargs)
            full = spins_cpu[row].expand(free_samples.shape[0], n_nodes).clone()
            full[:, free_idx] = free_samples.to(full.dtype)
            results.append(full)

        self._num_clipped = (self._num_clipped[0] + clipped_fields, self._num_clipped[1])
        return self._stack_reads(results, batch_shape, num_reads).to(like)

    def sample_biases(
        self, linear: torch.Tensor, quadratic: torch.Tensor, **sample_kwargs: Any
    ) -> torch.Tensor:
        """Sample a batch of Ising models given by their biases with the dimod sampler.

        Every model is multiplied by :attr:`prefactor`, clipped to :attr:`linear_range` and
        :attr:`quadratic_range`, and submitted to :meth:`dimod.Sampler.sample` in turn.

        Args:
            linear (torch.Tensor): Linear biases of shape ``(*batch, n_nodes)``, one model per
                batch element; ``(n_nodes,)`` for a single model.
            quadratic (torch.Tensor): Quadratic biases of the edges of shape
                ``(*batch, n_edges)``, in the order of the graph's edges and in the dtype of
                ``linear``.
            **sample_kwargs: Keyword arguments for the dimod sampler that apply to this call and
                take precedence over :attr:`sample_kwargs`, for example ``num_reads``.

        Raises:
            TypeError: If ``linear`` or ``quadratic`` is not a tensor, or the wrapped sampler
                does not know a keyword argument.
            ValueError: If the biases are not finite floating-point tensors of one dtype, have
                inconsistent shapes, or the sampler returns a different number of reads for
                different models.

        Returns:
            torch.Tensor: Spins with entries in ``{-1, +1}`` of shape
            ``(*batch, num_reads, n_nodes)``, in the dtype and on the device of ``linear``.
        """
        model = self.model
        kwargs = self._sampler_kwargs(sample_kwargs)
        linear, quadratic = model.resolve_biases(linear, quadratic)
        self._num_clipped = (0, 0)
        scaled_linear, scaled_quadratic = self._scaled(linear.detach(), quadratic.detach())
        linear_cpu = scaled_linear.reshape(-1, model.n_nodes).cpu()
        # The number of models is spelled out: `-1` is ambiguous on a graph without edges
        quadratic_cpu = scaled_quadratic.reshape(len(linear_cpu), model.n_edges).cpu()
        results = [
            self._submit(to_bqm(model, h, J), model.nodes, kwargs)
            for h, J in zip(linear_cpu, quadratic_cpu)
        ]
        # A batch without models makes no submission that could tell the number of reads
        num_reads = int(kwargs.get("num_reads") or 1)
        return self._stack_reads(results, linear.shape[:-1], num_reads).to(linear)
