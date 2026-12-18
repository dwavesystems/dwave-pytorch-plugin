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
"""Kernel-score evaluation of generative models of spins by interaction order.

The quick start is the ``README.md`` beside this module, and ``docs/evaluation.md`` holds the
exact statements. The package draws no figure itself: ``examples/evaluation.py`` holds the
plotting code behind the figures of both documents.
"""

from dwave.plugins.torch.evaluation.estimator import *
from dwave.plugins.torch.evaluation.evaluator import *
