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

import unittest

import torch

from dwave.plugins.torch.models.boltzmann_machine import GraphRestrictedBoltzmannMachine as GRBM
from dwave.plugins.torch.nn import Ising
from dwave.plugins.torch.samplers.base import TorchSampler
from dwave.plugins.torch.graph import GraphIndex


class ConstantSampler(TorchSampler):
    """Returns the all-ones state."""

    def sample(self, spins=None, num_samples=1):
        if spins is None:
            return torch.ones(num_samples, self.model.n_nodes)
        spins, clamp_mask, batch_shape = self.validate_partial_spins(spins)
        completed = torch.where(clamp_mask, spins, torch.ones_like(spins))
        completed = completed.unsqueeze(-2).repeat_interleave(num_samples, -2)
        return completed.reshape(*batch_shape, num_samples, -1)

    def sample_biases(self, linear, quadratic, num_samples=1):
        batch_shape = self.model.validate_biases(linear, quadratic)
        return torch.ones(*batch_shape, num_samples, self.model.n_nodes)


class TestTorchSampler(unittest.TestCase):
    """Test TorchSampler base class."""

    def setUp(self) -> None:
        self.model = GRBM(list("abc"), [("a", "b"), ("b", "c")])

    def test_subclass_without_sample(self):
        class EmptySubClass(TorchSampler):
            def something_else(self):
                pass

        with self.assertRaises(TypeError):
            EmptySubClass(self.model)  # type: ignore

        class OnlySample(TorchSampler):
            def sample(self, spins=None):
                return torch.ones(1, 3)

        with self.assertRaises(TypeError):
            OnlySample(self.model)  # type: ignore

    def test_requires_graph(self):
        with self.assertRaisesRegex(TypeError, "GraphIndex"):
            ConstantSampler(torch.nn.Linear(3, 3))

    def test_simple_subclass(self):
        sampler = ConstantSampler(self.model)
        torch.testing.assert_close(sampler.sample(), torch.ones(1, 3))
        with self.subTest("Calling the sampler is equivalent to sampling"):
            torch.testing.assert_close(sampler(), torch.ones(1, 3))
            spins = torch.tensor([[-1.0, float("nan"), -1.0]])
            torch.testing.assert_close(sampler(spins), torch.tensor([[[-1.0, 1.0, -1.0]]]))
        with self.subTest("The call passes the keywords of `sample` on"):
            self.assertEqual((4, 3), tuple(sampler(num_samples=4).shape))
            self.assertEqual((1, 4, 3), tuple(sampler(spins, num_samples=4).shape))
            with self.assertRaises(TypeError):  # as `sample` itself refuses it
                sampler(spins, sweeps=2)

    def test_model_is_submodule(self):
        sampler = ConstantSampler(self.model)
        self.assertIsInstance(sampler, torch.nn.Module)
        self.assertIs(self.model, sampler.model)
        self.assertListEqual([self.model], list(sampler.children()))
        # the sampler's checkpoint is the model's, nested: its biases and whatever else it saves
        self.assertSetEqual(
            {f"model.{key}" for key in self.model.state_dict()}, set(sampler.state_dict())
        )
        self.assertTrue({"model.linear", "model.quadratic"} <= set(sampler.state_dict()))
        self.assertEqual(len(list(self.model.parameters())), len(list(sampler.parameters())))

        with self.subTest("Moving the sampler moves the model"):
            result = sampler.to(torch.device("meta"))
            self.assertIs(sampler, result)
            self.assertEqual(torch.device("meta"), self.model.linear.device)
            self.assertEqual(torch.device("meta"), self.model.edge_idx_i.device)

    def test_graph_bound_sampler(self):
        graph = GraphIndex(list("abc"), [("a", "b"), ("b", "c")])
        sampler = ConstantSampler(graph)
        self.assertIs(graph, sampler.model)
        spins = sampler.sample_biases(torch.zeros(2, 3), torch.zeros(2, 2))
        self.assertEqual((2, 1, 3), tuple(spins.shape))

        with self.subTest("Methods that need biases of the module say that it holds none"):
            with self.assertRaisesRegex(TypeError, "GraphIndex, which holds no biases of its own"):
                sampler.validate_partial_spins(torch.ones(1, 3))
            with self.assertRaisesRegex(TypeError, "GraphIndex, which holds no biases of its own"):
                sampler.model_biases()
            with self.assertRaisesRegex(TypeError, "only a GraphRestrictedBoltzmannMachine has"):
                sampler.complete(torch.ones(1, 3))

        with self.subTest("An Ising layer is a graph module"):
            layer = Ising(list("abc"), [("a", "b")])
            self.assertIs(layer, ConstantSampler(layer).model)

    def test_any_graph_module_that_holds_biases(self):
        # A sampler draws from the biases that its module holds, whatever the class of the
        # module: here one field shared by all nodes and one coupling shared by all edges
        class Tied(GraphIndex):
            def __init__(self, nodes, edges):
                super().__init__(nodes, edges)
                self.field = torch.nn.Parameter(torch.tensor(0.2, dtype=torch.float64))
                self.coupling = torch.nn.Parameter(torch.tensor(-0.3, dtype=torch.float64))

            linear = property(lambda self: self.field.expand(self.n_nodes))
            quadratic = property(lambda self: self.coupling.expand(self.n_edges))

        tied = Tied(list("abc"), [("a", "b"), ("b", "c")])
        sampler = ConstantSampler(tied)
        linear, quadratic = sampler.model_biases()
        torch.testing.assert_close(linear, torch.full((3,), 0.2, dtype=torch.float64))
        torch.testing.assert_close(quadratic, torch.full((2,), -0.3, dtype=torch.float64))
        self.assertFalse(linear.requires_grad or quadratic.requires_grad)

        with self.subTest("Partially observed spins take the dtype of its biases"):
            spins = torch.tensor([[1.0, torch.nan, -1.0]])
            out, clamp_mask, batch_shape = sampler.validate_partial_spins(spins)
            self.assertEqual(torch.float64, out.dtype)
            torch.testing.assert_close(sampler.sample(spins), torch.tensor([[[1.0, 1.0, -1.0]]]).double())

        with self.subTest("Hidden units exist in the model class alone"):
            with self.assertRaisesRegex(
                TypeError, "only a GraphRestrictedBoltzmannMachine has; .* bound to a Tied"
            ):
                sampler.complete(torch.ones(1, 3))

        with self.subTest("Biases that are not finite are refused"):
            with torch.no_grad():
                tied.coupling.fill_(float("inf"))
            with self.assertRaisesRegex(ValueError, "quadratic.*finite"):
                sampler.model_biases()

    def test_complete(self):
        model = GRBM(list("abc"), [("a", "b"), ("b", "c")], hidden_nodes=["b"])
        sampler = ConstantSampler(model)
        spins = torch.tensor([[1.0, -1.0], [-1.0, -1.0]], requires_grad=True)
        completed = sampler.complete(spins)
        self.assertEqual((2, 1, 3), tuple(completed.shape))
        torch.testing.assert_close(completed[:, 0, [0, 2]], spins.detach())
        self.assertTrue(torch.all(completed[..., 1] == 1))

        with self.subTest("Gradients propagate to the observations"):
            completed.sum().backward()
            torch.testing.assert_close(spins.grad, torch.ones(2, 2))

        with self.subTest("Keyword arguments are passed on to sample"):
            completed = sampler.complete(spins.detach().reshape(2, 1, 2), num_samples=3)
            self.assertEqual((2, 1, 3, 3), tuple(completed.shape))
            self.assertTrue(torch.all(completed[..., [0, 2]] == spins.detach().reshape(2, 1, 1, 2)))
            self.assertTrue(torch.all(completed[..., 1] == 1))

        with self.subTest("Wrong number of visible units"):
            with self.assertRaisesRegex(ValueError, "one column per visible unit"):
                sampler.complete(torch.ones(2, 3))

    def test_complete_checks_the_observations(self):
        # Observations are spins: a floating-point tensor of -1 and +1 without an unknown entry.
        # A wrong input raises a named error before the sampler is asked for anything
        model = GRBM(list("abc"), [("a", "b"), ("b", "c")], hidden_nodes=["b"])
        sampler = ConstantSampler(model)
        nan = float("nan")
        for spins, error, message in (
            (torch.tensor([[1, -1]]), ValueError, "must have a floating dtype, got torch.int64"),
            (torch.tensor([[True, False]]), ValueError, "must have a floating dtype"),
            (torch.tensor([[0.0, 1.0]]), ValueError, "must hold .* 0s and 1s: these are bits"),
            # an unknown entry among the observations used to come back as NaN in the result
            (torch.tensor([[nan, 1.0]]), ValueError, r"must hold only -1 and \+1; 1 of 2"),
            (torch.tensor([[0.5, 1.0]]), ValueError, r"must hold only -1 and \+1"),
            ([[1.0, -1.0]], TypeError, "must be a torch.Tensor, got list"),
        ):
            with self.assertRaisesRegex(error, message):
                sampler.complete(spins)

        with self.subTest("Observations in another floating dtype than the model's"):
            completed = sampler.complete(torch.tensor([[1.0, -1.0]], dtype=torch.float64))
            self.assertEqual(torch.float32, completed.dtype)
            torch.testing.assert_close(completed, torch.tensor([[[1.0, 1.0, -1.0]]]))

    def test_validate_chains(self):
        # For a subclass that keeps chains: they must have the dtype and the device of the biases
        # they are swept with, which a model cast on its own leaves behind
        linear = torch.zeros(3)
        self.assertIsNone(TorchSampler.validate_chains(torch.ones(2, 3), linear))
        sampler = ConstantSampler(self.model)
        with self.assertRaisesRegex(
            RuntimeError,
            "chains of the sampler are torch.float64 on cpu, but the biases of the model are "
            "torch.float32 on cpu.*Cast or move this sampler",
        ):
            sampler.validate_chains(torch.ones(2, 3, dtype=torch.float64), linear)

    def test_validate_partial_spins(self):
        sampler = ConstantSampler(self.model)

        with self.subTest("Valid input"):
            spins = torch.tensor([[1.0, float("nan"), -1.0], [float("nan"), float("nan"), 1.0]])
            out, clamp_mask, batch_shape = sampler.validate_partial_spins(spins)
            torch.testing.assert_close(out, spins, equal_nan=True)
            self.assertListEqual(clamp_mask.tolist(), [[True, False, True], [False, False, True]])
            self.assertEqual((2,), tuple(batch_shape))

        with self.subTest("Batch dimensions are flattened, in the dtype of the model"):
            out, clamp_mask, batch_shape = sampler.validate_partial_spins(
                torch.ones(2, 5, 3, dtype=torch.float64)
            )
            self.assertEqual((10, 3), tuple(out.shape))
            self.assertEqual((2, 5), tuple(batch_shape))
            self.assertEqual(self.model.linear.dtype, out.dtype)
            self.assertTrue(clamp_mask.all())

        with self.subTest("Integers, booleans and anything but a tensor are refused"):
            for spins in (torch.ones(2, 3, dtype=torch.int64), torch.ones(2, 3, dtype=torch.bool)):
                with self.assertRaisesRegex(ValueError, "spins must have a floating dtype"):
                    sampler.validate_partial_spins(spins)
            with self.assertRaisesRegex(TypeError, "spins must be a torch.Tensor, got list"):
                sampler.validate_partial_spins([[1.0, -1.0, 1.0]])

        with self.subTest("Wrong shape"):
            with self.assertRaisesRegex(ValueError, "spins must have one column for each of the 3"):
                sampler.validate_partial_spins(torch.ones(2, 2))

        with self.subTest("Non-spin values"):
            with self.assertRaisesRegex(ValueError, r"spins must hold only -1, \+1 and NaN"):
                sampler.validate_partial_spins(torch.tensor([[0.5, 1.0, float("nan")]]))
            with self.assertRaisesRegex(ValueError, "these are bits"):
                sampler.validate_partial_spins(torch.tensor([[0.0, 1.0, 1.0]]))

    def test_validate_biases(self):
        # Explicit biases are checked against the graph of the model by validate_biases
        sampler = ConstantSampler(self.model)
        samples = sampler.sample_biases(torch.zeros(2, 5, 3), torch.zeros(2, 5, 2))
        self.assertEqual((2, 5, 1, 3), tuple(samples.shape))
        self.assertEqual((1, 3), tuple(sampler.sample_biases(torch.zeros(3), torch.zeros(2)).shape))
        with self.assertRaisesRegex(ValueError, "one per node"):
            sampler.sample_biases(torch.zeros(2, 4), torch.zeros(2, 2))
        with self.assertRaisesRegex(ValueError, "same batch of models"):
            sampler.sample_biases(torch.zeros(2, 3), torch.zeros(2))
        with self.assertRaisesRegex(ValueError, "one per edge"):
            sampler.sample_biases(torch.zeros(2, 3), torch.zeros(2, 3))


if __name__ == "__main__":
    unittest.main()
