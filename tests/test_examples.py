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
"""Every example script runs, and together the scripts draw exactly the figures of the docs.

Each script of ``examples/`` is run once as a user would run it, in a process of its own, with
``--outdir`` pointing at a temporary directory where the script accepts that option. A script
passes when it exits with status 0. The figures are compared with ``docs/media`` by file name
only: the same script draws slightly different bytes on another platform or with another version
of matplotlib, so the stored copies are refreshed by hand with
``python examples/<name>.py --outdir docs/media``. A stored figure that no script draws, or a
drawn figure that is not stored, fails the last test.

The scripts need the packages of ``tests/requirements.txt`` (matplotlib, ``dwave-samplers``,
``dwave-graphs``); without them the whole module is skipped. No script needs a quantum computer.
"""

import importlib.util
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
MEDIA = ROOT / "docs" / "media"
# Modules that the scripts import and that are not examples themselves
HELPERS = {"figure_style.py"}
REQUIRED = ("matplotlib", "dwave.samplers", "dwave.graphs")
# The slowest script takes about a minute on a laptop; a script that runs this long hangs
TIMEOUT_SECONDS = 900


def _available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


MISSING = [module for module in REQUIRED if not _available(module)]


def example_scripts() -> list[pathlib.Path]:
    """The example scripts, in alphabetical order."""
    return sorted(path for path in EXAMPLES.glob("*.py") if path.name not in HELPERS)


@unittest.skipIf(MISSING, f"the example scripts need {', '.join(MISSING)}")
class TestExamples(unittest.TestCase):
    """Runs every script once, before the tests, and keeps what each run returned."""

    runs: dict[str, subprocess.CompletedProcess] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls._outdir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._outdir.cleanup)
        environment = dict(os.environ)
        # The scripts import the package of this checkout, also where another one is installed
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT)] + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else [])
        )
        environment["MPLBACKEND"] = "Agg"
        cls.runs = {}
        for script in example_scripts():
            command = [sys.executable, str(script)]
            if '"--outdir"' in script.read_text(encoding="utf-8"):
                command += ["--outdir", cls._outdir.name]
            cls.runs[script.name] = subprocess.run(
                command,
                cwd=ROOT,
                env=environment,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
            )

    def test_there_are_examples(self):
        self.assertGreaterEqual(len(self.runs), 11)

    def test_every_script_exits_cleanly(self):
        for name, run in self.runs.items():
            with self.subTest(script=name):
                tail = "\n".join(run.stderr.strip().splitlines()[-15:])
                self.assertEqual(0, run.returncode, f"{name} failed:\n{tail}")

    def test_every_script_prints_something(self):
        # A script that prints nothing checks nothing a reader could compare with its guide
        for name, run in self.runs.items():
            with self.subTest(script=name):
                self.assertTrue(run.stdout.strip(), f"{name} printed nothing")

    def test_the_scripts_draw_exactly_the_stored_figures(self):
        drawn = {path.name for path in pathlib.Path(self._outdir.name).glob("*.png")}
        stored = {path.name for path in MEDIA.glob("*.png")}
        self.assertEqual(
            set(), stored - drawn, "figures of docs/media that no example script draws"
        )
        self.assertEqual(
            set(), drawn - stored, "figures that a script draws and docs/media does not hold"
        )


if __name__ == "__main__":
    unittest.main()
