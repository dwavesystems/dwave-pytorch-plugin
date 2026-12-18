.. image:: https://img.shields.io/pypi/v/dwave-pytorch-plugin.svg
    :target: https://pypi.org/project/dwave-pytorch-plugin
    :alt: Latest version on PyPI

.. image:: https://img.shields.io/pypi/pyversions/dwave-pytorch-plugin.svg
    :target: https://pypi.org/project/dwave-pytorch-plugin
    :alt: Supported Python versions

.. image:: https://circleci.com/gh/dwavesystems/dwave-pytorch-plugin.svg?style=svg
    :target: https://circleci.com/gh/dwavesystems/dwave-pytorch-plugin
    :alt: CircleCI build status

.. image:: https://codecov.io/gh/dwavesystems/dwave-pytorch-plugin/branch/main/graph/badge.svg
    :target: https://codecov.io/gh/dwavesystems/dwave-pytorch-plugin
    :alt: Test coverage on Codecov

====================
dwave-pytorch-plugin
====================

.. start_pytorch_plugin_about

``dwave-pytorch-plugin`` is a PyTorch library for training, sampling and evaluating Boltzmann
machines, with a classical sampler or a D-Wave quantum computer in the training loop.

A Boltzmann machine is a generative model of binary data on a graph. Every node is a variable
with the values ``-1`` and ``+1``, called a *spin*, and every edge is a pairwise interaction.
Training one by maximum likelihood needs samples of the current model at every gradient step. A
D-Wave quantum computer can supply them: it returns approximate samples of such a model on the
graph of its qubits. But PyTorch has neither the model nor a sampler for it, and D-Wave's samplers
take and return the objects of their own library, ``dimod``, not tensors. This package closes
that gap. The model is a ``torch.nn.Module``, the samplers take the module and return tensors,
and objectives and loss functions turn samples into gradients.

The package is written for machine-learning researchers and practitioners who know PyTorch. No
quantum hardware is required: the samplers ``BlockSampler`` and ``ParallelTemperingSampler`` run
on a CPU or GPU. A quantum processing unit (QPU), the processor of a D-Wave quantum computer, can
take their place in the same training loop, for a model defined on the QPU's own graph.

With the package you can:

* **define a model** on any graph, with or without hidden units
  (``GraphRestrictedBoltzmannMachine``: its interactions are restricted to the edges of the
  graph);
* **draw samples** on a CPU or GPU, or from a QPU or any other sampler with the ``dimod``
  interface (``BlockSampler``, ``ParallelTemperingSampler``, ``DimodSampler``);
* **fit the model to data**, with a sampler in the loop (``quasi_objective``) or without one:
  by maximum pseudolikelihood (``fit_pseudolikelihood``) or by the Bethe inverse, a closed-form
  estimate from the means and covariances of the data (``fit_bethe``);
* **measure what you have**: the model's normalizing constant, called its partition function,
  and its log likelihood (``annealed_importance_sampling``), and how far samples are from
  held-out data (``Evaluator``). Three simple baseline models give such a distance its context:
  fair coins, independent spins, and a dichotomized Gaussian, the signs of a correlated
  Gaussian vector (``BASELINES``);
* **build the model into a network**: gradients that pass from a statistic of samples back to
  the parameters that produced the samples (``expectation``, and the ``Ising`` layer, a
  Boltzmann machine whose parameters a network produces), and the functions that make a
  Boltzmann machine the prior of a discrete variational autoencoder (``gumbel_spins``,
  ``pseudo_kl_divergence_loss``).

.. end_pytorch_plugin_about

Installation
============

.. code-block:: bash

    pip install dwave-pytorch-plugin

The package needs Python 3.10 or later. It installs PyTorch, NumPy, NetworkX and two D-Wave
libraries: ``dimod``, and ``dwave-system``, which provides the sampler class for D-Wave's quantum
computers. Some uses need more:

* **A GPU** needs only a PyTorch build for your accelerator. Models and samplers are
  ``torch.nn.Module`` objects, and ``sampler.to("cuda")`` moves a sampler together with its model
  and its Markov chains.
* **A QPU** needs access to D-Wave's Leap quantum cloud service, and the solver configuration
  that ``dwave-system`` reads; see `D-Wave's documentation <https://docs.dwavequantum.com>`_. The
  section `License`_ carries a notice on this use.
* **The example scripts** are in the repository, not in the installed package. Some of them use
  ``dwave-samplers`` (classical ``dimod`` samplers) or ``dwave-graphs`` (the graphs of D-Wave's
  QPUs), which ``dwave-system`` installs from version 1.37 at the latest, and every figure needs
  ``matplotlib``.

To install from source, clone the repository and run the following in it. The file
``requirements.txt`` pins the versions that the continuous-integration tests use, PyTorch's
included, so use a fresh environment.

.. code-block:: bash

    pip install -r requirements.txt .

Quickstart
==========

The example fits a Boltzmann machine on a 4-by-4 grid to data and then draws new samples from it.
The data come from a second model with known parameters, the *teacher*, so that the result can be
checked. Two conventions are enough to read it. Data and samples are floating-point tensors whose
entries are exactly ``-1.0`` or ``+1.0``, with one column per node, in the order in which the
nodes were given. The models, samplers, fits, layers and evaluation check what they are handed:
anything else, such as bits ``0`` and ``1``, raises an error that says so. The parameters are
called *biases*, as in ``dimod``: a *linear bias* ``h`` per node and a *quadratic bias* ``J`` per
edge, which machine-learning texts call the bias and the weight. The energy of spins ``s`` is the
sum of ``h_i * s_i`` over the nodes plus the sum of ``J_ij * s_i * s_j`` over the edges, and a
configuration has a probability proportional to ``exp(-energy)``. So a negative quadratic bias
makes two spins agree.

.. code-block:: python

    import networkx as nx
    import torch
    from dwave.plugins.torch.models import GraphRestrictedBoltzmannMachine
    from dwave.plugins.torch.samplers import BlockSampler

    torch.manual_seed(0)  # for the random biases and the batches; a sampler has its own seed
    graph = nx.grid_2d_graph(4, 4)  # 16 nodes and 24 edges; a node can be any hashable label

    # Stand-in for your data: 4000 samples of a teacher model with random biases. Each row is the
    # state of one Markov chain after 100 rounds of updates, called sweeps
    teacher = GraphRestrictedBoltzmannMachine(
        graph.nodes, graph.edges, linear=0.3 * torch.randn(16), quadratic=0.5 * torch.randn(24)
    )
    data = BlockSampler(teacher, num_chains=4000, seed=0).sample(sweeps=100)
    data.shape, data.dtype  # (4000, 16), torch.float32

    # Training: 500 steps on batches of 500 rows, with 500 Markov chains that are kept between
    # the steps (three independent choices). A call of sampler.sample() advances the chains by
    # one sweep and returns their states
    model = GraphRestrictedBoltzmannMachine(graph.nodes, graph.edges)
    sampler = BlockSampler(model, num_chains=500, seed=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    for step in range(500):
        batch = data[torch.randint(len(data), (500,))]
        optimizer.zero_grad()
        model.quasi_objective(data=batch, samples=sampler.sample()).backward()
        optimizer.step()

    # Check 1: new samples of the fitted model, drawn like the data, have the data's moments:
    # the mean of every spin (16 numbers) and the mean product of the two spins of every edge (24)
    samples = BlockSampler(model, num_chains=4000, seed=2).sample(sweeps=100)
    of_data = model.moments(data)  # shape (40,): 16 mean spins, then 24 mean edge products
    of_model = model.moments(samples)
    gap = (of_data - of_model).abs().max().item()
    # Check 2: the fitted biases are the teacher's, which lie between -0.85 and 0.93
    fitted = torch.cat([model.linear, model.quadratic])  # shape (40,)
    error = (fitted - torch.cat([teacher.linear, teacher.quadratic])).abs().max().item()
    print(f"largest gap of a moment {gap:.2f}, largest error of a bias {error:.2f}")
    # largest gap of a moment 0.04, largest error of a bias 0.06

The method ``quasi_objective`` turns data and samples into a scalar whose gradient estimates the
gradient of the negative log likelihood. Its value is not a likelihood; the `Samplers`_ guide
shows how to estimate one. The example therefore checks the result in two other ways:

* Check 1 needs no teacher. It shows that training has converged: the model reproduces the
  moments it was fitted to. A gap of 0.04 is within sampling noise. Each gap is the difference
  of two means over 4000 rows, which has a standard error of up to 0.022, and the largest of 40
  such gaps is typically 2.4 standard errors, about 0.05. The check does not show that the model
  describes your data well. For that, score samples against held-out data, as the `Evaluation`_
  guide shows.
* Check 2 is possible only because the data come from a known model. The largest error, 0.06,
  is small beside the range of the teacher's biases.

The comments give the values of one run on a CPU; another version of PyTorch can change the last
digit. The `Models`_ guide explains each line and shows both checks as a figure. To put a QPU
into this loop, define the model on the QPU's graph, or embed it there so that each node becomes
a chain of qubits, and replace the sampler, as the `Samplers`_ guide shows.

Guides
======

The package has four subpackages, ``models``, ``samplers``, ``nn`` and ``evaluation``, and each
has a guide. A guide also covers the single-file modules that its subpackage builds on, which the
second column lists. Each guide has code that runs as written and figures of what the code
produces.

.. list-table::
    :header-rows: 1
    :widths: 17 23 60

    * - Guide
      - Modules
      - What it shows
    * - `Models`_
      - ``models``, ``pseudolikelihood``, ``bethe``, ``graph``
      - The conventions of the package. Defining a Boltzmann machine and training it on data.
        Hidden units. Fitting without a sampler, by maximum pseudolikelihood or the Bethe
        inverse. The three baseline models.
    * - `Samplers`_
      - ``samplers``
      - Block-Gibbs sampling on a CPU or GPU. Parallel tempering for distributions with several
        modes. How to check a run: two groups of Markov chains started far apart, and standard
        errors over the chains. The partition function and the log likelihood, by annealed
        importance sampling. A QPU, or any ``dimod`` sampler, in the same training loop, and
        how to measure and correct the inverse temperature at which it samples. A model whose
        graph the QPU lacks, embedded so that each node becomes a chain of qubits.
    * - `Layers and losses`_
      - ``nn``
      - Gradients of statistics of samples. The ``Ising`` layer, a Boltzmann machine whose
        biases a network produces. Training against data with the maximum mean discrepancy, a
        distance between two sets of samples. A discrete variational autoencoder with a
        Boltzmann machine as its prior.
    * - `Evaluation`_
      - ``evaluation``, ``kernels``
      - Scoring the samples of any generative model against held-out data by the maximum mean
        discrepancy, with standard errors. The share of the data's structure that a model
        captures. Comparing two models. Reading a result one interaction order at a time:
        means, pairs, triples and so on. Baselines as the context of a score.

Two more modules serve all four guides. ``spins`` holds the checks that the models, samplers,
fits, layers and evaluation apply to the spins they are given. ``functional`` holds the
mathematics on plain tensors, such as the energy and one sweep of block-Gibbs sampling. Its
functions are the one exception to the checks: they check nothing. The samplers and fits call
them in their loops, on tensors they have checked once, and you call them when you build a
sampler or an estimator of your own.

The module names are relative to ``dwave.plugins.torch``. Import from the modules: the top-level
package exports only ``__version__``.

The guides show how to use each tool. The reference says what each function computes exactly,
when an estimate is unbiased and what a fit assumes. It has two parts. The docstrings are the
first: read one with ``help``, as in ``help(BlockSampler)``, or in the source files that the
guides link. Two documents are the second: `docs/evaluation.md`_ and `docs/baselines.md`_.

Example scripts
===============

The scripts are in the directory ``examples`` of the repository. Clone it, install the package
from the clone so that the two match, and run one with ``python examples/<name>.py``. Each script
is the long form of a section of a guide, of the quickstart above or of a reference document,
and runs offline, in seconds on a CPU unless noted. With ``--outdir <directory>`` a script also
draws the figures of its section. The repository keeps its own copies in ``docs/media``, and
``examples/figure_style.py`` holds the look that the figures share.

**Models**

* `examples/quickstart.py`_ is the long form of the `Quickstart`_ above, with both checks made
  before and after training.
* `examples/restricted_boltzmann_machine.py`_ trains a restricted Boltzmann machine, a model
  whose edges all join a visible unit to a hidden one, on noisy copies of four patterns.
* `examples/pseudolikelihood.py`_ fits a model on a 4-by-4 grid without a sampler, by maximum
  pseudolikelihood and by the Bethe inverse. It also estimates the inverse temperature of samples
  that were drawn at an inverse temperature of 2, and gives the estimate's standard error; the
  `Samplers`_ guide applies the same estimator to a QPU. The script ends with biases so strong
  that the samples no longer determine the fit, which then warns.
* `examples/baselines.py`_ fits the three baselines and one deliberately wrong variant of the
  dichotomized Gaussian to a synthetic sample and prints what each captures. It then fits the
  baselines to the pattern data of ``restricted_boltzmann_machine.py``.

**Samplers**

* `examples/block_sampler.py`_ shows block-Gibbs sampling on a 4-by-4 grid: the blocks, the
  sweeps that a chain needs, and sampling with observed spins held fixed.
* `examples/parallel_tempering.py`_ samples a model with two modes, by block Gibbs and by
  parallel tempering. It then estimates the partition function and a log likelihood by annealed
  importance sampling and checks them against enumeration. Last, it checks its own runs: two
  groups of Markov chains started far apart, standard errors over the chains, and what goes
  wrong when tempering starts from independent spins at the means of the data.
* `examples/dimod_sampler.py`_ wraps a ``dimod`` sampler and measures and corrects the
  inverse temperature at which it samples, with a classical ``dimod`` sampler in place of a QPU.
  It then embeds a model in a Zephyr graph, one of the graph families of D-Wave's QPUs: every
  node becomes a chain of qubits, and the script measures what these chains do to the samples.
  It needs ``dwave-samplers`` and ``dwave-graphs``.
* `examples/boltzmann_machine.py`_ trains a Boltzmann machine for three steps on a Zephyr graph
  through a ``DimodSampler``. At every step it prints the estimate of the sampler's inverse
  temperature. It uses a classical ``dimod`` sampler; to use a QPU and that QPU's own graph, set
  ``use_qpu=True`` in the ``run`` call at the end of the script. It needs ``dwave-samplers`` and
  ``dwave-graphs``, and it draws no figure.

**Layers and losses**

* `examples/expectation.py`_ differentiates statistics of samples. It checks the gradient that
  ``expectation`` attaches against the exact one, trains a network through the ``Ising`` layer,
  and trains a model against data with the maximum mean discrepancy.
* `examples/discrete_variational_autoencoder.py`_ defines and trains a discrete variational
  autoencoder whose prior is a Boltzmann machine. It then compares new samples of the prior with the
  spins that the encoder produces, with uniformly random spins as the control.

**Evaluation**

* `examples/evaluation.py`_ scores a Boltzmann machine and the three baselines against held-out
  data of 16 spins. It then runs the larger example of `docs/evaluation.md`_: four models scored
  against data of 48 spins, one interaction order at a time. It takes about a minute. The
  functions that draw the evaluation's figures are in this script, since the package itself
  draws nothing.

Testing
=======

The tests use ``unittest``. Install the package from source as above, then run from the root of
the repository:

.. code-block:: bash

    pip install -r tests/requirements.txt
    python -m unittest

The suite needs no QPU and takes a few minutes. One test runs the Python code of this page, of
the four guides and of the two documents under ``docs/``, except the code that needs a QPU. It
also checks that the links between these pages resolve. It does not check the values in the
comments. Another test runs every example script and checks that the scripts draw exactly the
figures of ``docs/media``. Continuous integration runs the suite on Linux, macOS and Windows, for
Python 3.10 to 3.14.

Contributing
============

`CONTRIBUTING.rst`_ points to the contributing guide of Ocean, D-Wave's software suite. A change
that affects users comes with a release note, created with ``reno new <short-description>``.

License
=======

The package is released under the Apache License 2.0; see the file
`LICENSE <https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/LICENSE>`__.

The source of the Boltzmann machine,
`dwave/plugins/torch/models/boltzmann_machine.py`_, carries a further notice about its use with
quantum computers. Its lines, without their comment markers, read::

    The use of the Boltzmann Machine implementations below (including the
    GraphRestrictedBoltzmannMachine) with a quantum computing system is
    protected by the intellectual property rights of D-Wave Quantum Inc.
    and its affiliates.

    The use of the Boltzmann Machine implementations below (including the
    GraphRestrictedBoltzmannMachine) with D-Wave's quantum computing
    system will require access to D-Wave’s LeapTM quantum cloud service and
    will be governed by the Leap Cloud Subscription Agreement available at:
    https://cloud.dwavesys.com/leap/legal/cloud_subscription_agreement/

The script `examples/discrete_variational_autoencoder.py`_ carries the same notice for its
discrete autoencoder. It names the "discrete autoencoder implementations" and the
``DiscreteVariationalAutoencoder``, a class of that script, in place of the Boltzmann machine.

.. _Models: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/dwave/plugins/torch/models/README.md
.. _Samplers: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/dwave/plugins/torch/samplers/README.md
.. _Layers and losses: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/dwave/plugins/torch/nn/README.md
.. _Evaluation: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/dwave/plugins/torch/evaluation/README.md
.. _docs/evaluation.md: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/docs/evaluation.md
.. _docs/baselines.md: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/docs/baselines.md
.. _CONTRIBUTING.rst: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/CONTRIBUTING.rst
.. _dwave/plugins/torch/models/boltzmann_machine.py: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/dwave/plugins/torch/models/boltzmann_machine.py
.. _examples/quickstart.py: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/examples/quickstart.py
.. _examples/restricted_boltzmann_machine.py: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/examples/restricted_boltzmann_machine.py
.. _examples/pseudolikelihood.py: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/examples/pseudolikelihood.py
.. _examples/baselines.py: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/examples/baselines.py
.. _examples/block_sampler.py: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/examples/block_sampler.py
.. _examples/parallel_tempering.py: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/examples/parallel_tempering.py
.. _examples/dimod_sampler.py: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/examples/dimod_sampler.py
.. _examples/boltzmann_machine.py: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/examples/boltzmann_machine.py
.. _examples/expectation.py: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/examples/expectation.py
.. _examples/discrete_variational_autoencoder.py: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/examples/discrete_variational_autoencoder.py
.. _examples/evaluation.py: https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/examples/evaluation.py
