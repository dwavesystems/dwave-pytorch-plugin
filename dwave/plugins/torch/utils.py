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
"""Deprecated alias of the conversions between tensors and dimod objects.

``to_bqm`` and ``sampleset_to_tensor`` live in :mod:`dwave.plugins.torch.samplers`, beside the
sampler that submits and reads with them. This module re-exports the two names and warns once,
when it is imported.
"""
import warnings

from dwave.plugins.torch.samplers.dimod_sampler import sampleset_to_tensor, to_bqm

__all__ = ["sampleset_to_tensor", "to_bqm"]

warnings.warn(
    "dwave.plugins.torch.utils is deprecated: import `to_bqm` and `sampleset_to_tensor` from "
    "dwave.plugins.torch.samplers.",
    DeprecationWarning,
    stacklevel=2,
)
