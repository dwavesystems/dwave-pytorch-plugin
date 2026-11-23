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

from typing import Any

import dimod
import torch

from dwave.plugins.torch.graph import GraphIndex
from dwave.plugins.torch.samplers.base import TorchSampler
from dwave.plugins.torch.utils import sampleset_to_tensor, to_bqm

__all__ = ["DimodSampler"]


class DimodSampler(TorchSampler):
    """PyTorch plugin wrapper for a dimod sampler.

    Unconditional sampling submits the model, scaled by ``prefactor`` and clipped to the given
    ranges (see :meth:`to_bqm`), to :meth:`dimod.Sampler.sample`. Conditional sampling submits,
    for every row of partially observed spins, the Ising model of the unobserved variables on the
    subgraph they induce: its linear biases are their effective fields (linear biases plus
    couplings to the observed spins) and its quadratic biases the couplings among them, scaled and
    clipped like the full model. :meth:`sample_biases` submits a batch of Ising models given by
    their biases, scaled and clipped in the same way, one model after the other. Every submission
    is one call of the wrapped sampler, so conditional sampling makes one call per row and
    :meth:`sample_biases` one call per model.

    Args:
        model (GraphIndex): The model to sample from, or the graph module (for example an Ising
            layer) on whose graph explicit biases are sampled.
        sampler (dimod.Sampler): Dimod sampler.
        prefactor (float): The prefactor for which the Hamiltonian is scaled by. This quantity
            is typically the temperature at which the sampler operates at. Standard CPU-based
            samplers such as Metropolis- or Gibbs-based samplers will often default to sampling
            at an unit temperature, thus a unit prefactor should be used. In the case of a quantum
            annealer, a reasonable choice of a prefactor is 1/beta where beta is the effective
            inverse temperature and can be estimated using
            :meth:`GraphRestrictedBoltzmannMachine.estimate_beta`. Defaults to 1.
        linear_range (tuple[float, float], optional): Linear biases are clipped to
            ``linear_range`` prior to sampling. This clipping occurs after the ``prefactor``
            scaling has been applied. When None, no clipping is applied. Defaults to None.
        quadratic_range (tuple[float, float], optional): Quadratic biases are clipped to
            ``quadratic_range`` prior to sampling. This clipping occurs after the ``prefactor``
            scaling has been applied. When None, no clipping is applied. Defaults to None.
        sample_kwargs (dict[str, Any], optional): Keyword arguments for the dimod sampler.

    Attributes:
        sampler (dimod.Sampler): The wrapped dimod sampler.
        prefactor (float): The scaling applied to the Hamiltonian prior to sampling.
        linear_range (tuple[float, float] | None): The range linear biases are clipped to.
        quadratic_range (tuple[float, float] | None): The range quadratic biases are clipped to.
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
        self.prefactor = float(prefactor)
        self.linear_range = None if linear_range is None else tuple(linear_range)
        self.quadratic_range = None if quadratic_range is None else tuple(quadratic_range)
        self.sample_kwargs = dict(sample_kwargs or {})
        self._sample_set: dimod.SampleSet | None = None

    @property
    def sample_set(self) -> dimod.SampleSet:
        """The sample set returned by the dimod sampler in the latest sampling call (for
        conditional sampling and for :meth:`sample_biases`, the one of the last row).

        Raises:
            RuntimeError: If nothing has been sampled yet.
        """
        if self._sample_set is None:
            # NOTE: an AttributeError would be swallowed by ``torch.nn.Module.__getattr__``
            raise RuntimeError("no samples found; call 'sample()' first")
        return self._sample_set

    def _bqm(
        self, graph: GraphIndex, linear: torch.Tensor, quadratic: torch.Tensor
    ) -> dimod.BinaryQuadraticModel:
        """The binary quadratic model of biases on ``graph``, scaled by :attr:`prefactor` and
        clipped to :attr:`linear_range` and :attr:`quadratic_range`."""
        return to_bqm(
            graph, linear, quadratic, self.prefactor, self.linear_range, self.quadratic_range
        )

    def to_bqm(self) -> dimod.BinaryQuadraticModel:
        """The model as it is submitted to the dimod sampler: the binary quadratic model of its
        biases scaled by :attr:`prefactor` and clipped to :attr:`linear_range` and
        :attr:`quadratic_range`.

        Raises:
            TypeError: If the sampler is not bound to a
                :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`.

        Returns:
            dimod.BinaryQuadraticModel: The model in the ``SPIN`` vartype with its variables in
            the order of the nodes; see :func:`~dwave.plugins.torch.utils.to_bqm`.
        """
        model = self._require_model()
        return self._bqm(model, model.linear, model.quadratic)

    def _submit(self, bqm: dimod.BinaryQuadraticModel, nodes: tuple) -> torch.Tensor:
        """Submit a binary quadratic model to the dimod sampler and return the reads as a CPU
        tensor with one column per node of ``nodes``, in that order."""
        self._sample_set = self.sampler.sample(bqm, **self.sample_kwargs)
        return sampleset_to_tensor(nodes, self._sample_set)

    def _check_num_reads(self, results: list[torch.Tensor]) -> None:
        """Raise if the sampler returned different numbers of reads for different models."""
        num_reads = {result.shape[0] for result in results}
        if len(num_reads) > 1:
            raise ValueError(
                f"Expected all samples to have shape ({results[0].shape[0]}, "
                f"{self.model.n_nodes}), got sample sizes {sorted(num_reads)}."
            )

    def sample(self, x: torch.Tensor | None = None) -> torch.Tensor:
        """Sample the model's parameters with the dimod sampler and return the corresponding tensor.

        Args:
            x (torch.Tensor, optional): Partially observed spins of shape ``(..., n_nodes)``;
                entries equal to ``torch.nan`` are sampled, ``±1`` entries are kept fixed. If
                ``None``, samples are drawn from the joint distribution.

        Raises:
            TypeError: If the sampler is not bound to a
                :class:`~dwave.plugins.torch.models.GraphRestrictedBoltzmannMachine`.
            ValueError: If ``x`` has an invalid shape, contains values other than ``±1`` or
                ``torch.nan``, or the sampler returns a different number of samples for
                different rows.

        Returns:
            torch.Tensor: Spins with entries in ``{-1, +1}`` of shape ``(num_reads, n_nodes)`` if
            ``x`` is ``None`` and ``(..., num_reads, n_nodes)`` otherwise.
        """
        model = self._require_model()
        device = model.linear.device

        if x is None:
            return self._submit(self.to_bqm(), model.nodes).to(device)

        x, clamp_mask, batch_shape = self._validate_conditional_input(x)
        n_nodes = model.n_nodes

        # Effective fields of the free variables given the observed spins, for all rows at once
        # (NaN entries contribute nothing). Scaling and clipping happen when the models are built.
        with torch.no_grad():
            fields = model.effective_field(x).cpu()
            quadratic = model.quadratic.detach().cpu()
        x_cpu, free_cpu = x.cpu(), (~clamp_mask).cpu()
        edge_idx_i, edge_idx_j = model.edge_idx_i.cpu(), model.edge_idx_j.cpu()

        # The free variables of a row induce a subgraph of the model; rows with the same pattern of
        # free variables (for example the hidden units of every observation) share it.
        subgraphs: dict[bytes, tuple[torch.Tensor, torch.Tensor, GraphIndex]] = {}
        results = []
        for row in range(x_cpu.shape[0]):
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
                num_reads = int(self.sample_kwargs.get("num_reads", 1))
                results.append(x_cpu[row].expand(num_reads, n_nodes).clone())
                continue

            bqm = self._bqm(subgraph, fields[row, free_idx], quadratic[free_edges])
            free_samples = self._submit(bqm, subgraph.nodes)
            full = x_cpu[row].expand(free_samples.shape[0], n_nodes).clone()
            full[:, free_idx] = free_samples.to(full.dtype)
            results.append(full)

        self._check_num_reads(results)
        return torch.stack(results).reshape(*batch_shape, -1, n_nodes).to(device)

    def sample_biases(self, linear: torch.Tensor, quadratic: torch.Tensor) -> torch.Tensor:
        """Sample a batch of Ising models given by their biases with the dimod sampler.

        Every model is scaled by :attr:`prefactor`, clipped to :attr:`linear_range` and
        :attr:`quadratic_range`, and submitted to :meth:`dimod.Sampler.sample` in turn.

        Args:
            linear (torch.Tensor): Linear biases of shape ``(*batch, n_nodes)``, one model per
                batch element; ``(n_nodes,)`` for a single model.
            quadratic (torch.Tensor): Quadratic biases of the edges of shape
                ``(*batch, n_edges)``, in the order of the graph's edges.

        Raises:
            ValueError: If the biases have inconsistent shapes or the sampler returns a different
                number of reads for different models.

        Returns:
            torch.Tensor: Spins with entries in ``{-1, +1}`` of shape
            ``(*batch, num_reads, n_nodes)``, on the device of ``linear``.
        """
        model = self.model
        batch_shape = self.model.validate_biases(linear, quadratic)
        linear_cpu = linear.detach().reshape(-1, model.n_nodes).cpu()
        quadratic_cpu = quadratic.detach().reshape(-1, model.n_edges).cpu()
        results = [
            self._submit(self._bqm(model, h, J), model.nodes)
            for h, J in zip(linear_cpu, quadratic_cpu)
        ]
        self._check_num_reads(results)
        return torch.stack(results).reshape(*batch_shape, -1, model.n_nodes).to(linear.device)
