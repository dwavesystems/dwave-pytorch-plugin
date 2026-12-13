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
"""The Python code of the README, of the guides and of the documents runs as written, and their
links resolve.

Every ``.. code-block:: python`` of ``README.rst`` and every ``python`` fence of the Markdown
documents is executed, in the order of the document and in one namespace per document, so that a
block may use the names of the blocks before it, as a reader who follows the page does. A block
that calls ``DWaveSampler(`` needs a quantum computer: it is compiled, to check its syntax, and
not run.

Links are checked without a network. A relative link of a Markdown document must name a file of
the repository, and a ``#fragment`` must name a heading of the Markdown file it points into.
``README.rst`` is also shown on PyPI, so its links into the repository are absolute: the path of
each must exist."""

import contextlib
import io
import pathlib
import re
import textwrap
import unittest
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/dwavesystems/dwave-pytorch-plugin/blob/main/"


def rst_python_blocks(text: str) -> list[str]:
    """The bodies of the ``.. code-block:: python`` directives of a reStructuredText document."""
    blocks, lines, k = [], text.splitlines(), 0
    while k < len(lines):
        match = re.match(r"^(\s*)\.\. code-block:: python\s*$", lines[k])
        k += 1
        if not match:
            continue
        indent = len(match.group(1))
        while k < len(lines) and re.match(r"^\s*:\w[\w-]*:", lines[k]):  # directive options
            k += 1
        body = []
        while k < len(lines):
            line = lines[k]
            if line.strip() and len(line) - len(line.lstrip()) <= indent:
                break
            body.append(line)
            k += 1
        blocks.append(textwrap.dedent("\n".join(body)).strip("\n") + "\n")
    return blocks


def markdown_python_blocks(text: str) -> list[str]:
    """The bodies of the ``python`` fences of a Markdown document."""
    return [
        textwrap.dedent(body)
        for body in re.findall(r"^[ \t]*```python[ \t]*\n(.*?)^[ \t]*```[ \t]*$", text, re.M | re.S)
    ]


def _markdown_prose(text: str) -> str:
    """A Markdown document without its code and its mathematics, where no link can stand."""
    text = re.sub(r"^[ \t]*```.*?^[ \t]*```[ \t]*$", "", text, flags=re.M | re.S)
    text = re.sub(r"\$\$.*?\$\$", "", text, flags=re.S)
    return re.sub(r"`[^`\n]*`|\$[^$\n]*\$", "", text)


def markdown_links(text: str) -> list[str]:
    """The targets of the links and images of a Markdown document."""
    return re.findall(r"\]\(\s*<?([^()<>\s]+)>?(?:\s+\"[^\"]*\")?\s*\)", _markdown_prose(text))


def markdown_anchors(text: str) -> set[str]:
    """The anchors that GitHub gives the headings of a Markdown document.

    A heading is lowercased, loses every character that is not a letter, a digit, a space, a
    hyphen or an underscore, and has its spaces replaced by hyphens. A repeated heading gets the
    suffixes ``-1``, ``-2`` and so on."""
    text = re.sub(r"^[ \t]*```.*?^[ \t]*```[ \t]*$", "", text, flags=re.M | re.S)
    anchors, seen = set(), {}
    for title in re.findall(r"^#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$", text, re.M):
        slug = re.sub(r"[^\w\- ]", "", title.strip().lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return anchors


DOCUMENTS = {
    "README.rst": rst_python_blocks,
    "dwave/plugins/torch/models/README.md": markdown_python_blocks,
    "dwave/plugins/torch/samplers/README.md": markdown_python_blocks,
    "dwave/plugins/torch/nn/README.md": markdown_python_blocks,
    "dwave/plugins/torch/evaluation/README.md": markdown_python_blocks,
    "docs/evaluation.md": markdown_python_blocks,
    "docs/baselines.md": markdown_python_blocks,
}


class TestDocumentation(unittest.TestCase):
    def test_extraction(self):
        rst = textwrap.dedent("""
            Text.

            .. code-block:: python

                a = 1
                if a:
                    b = 2

            More text.

              .. code-block:: python
                 :linenos:

                 c = a + b

            .. code-block:: bash

                pip install nothing
        """)
        self.assertEqual(rst_python_blocks(rst), ["a = 1\nif a:\n    b = 2\n", "c = a + b\n"])
        markdown = "Text.\n\n```python\na = 1\n```\n\n```\nnot python\n```\n\n```python\nb = a\n```\n"
        self.assertEqual(markdown_python_blocks(markdown), ["a = 1\n", "b = a\n"])

    def test_link_extraction(self):
        markdown = textwrap.dedent("""
            # A title: with `code`, a (parenthesis) and M1. a number

            See [the guide](../guide/README.md#a-section) and ![a chart (two panels)](media/a.png).
            Not links: `x[0](y)`, $f[a](b)$ and

            ```python
            values[0](argument)
            ```

            ## A title: with `code`, a (parenthesis) and M1. a number
        """)
        self.assertEqual(markdown_links(markdown), ["../guide/README.md#a-section", "media/a.png"])
        self.assertEqual(
            markdown_anchors(markdown),
            {
                "a-title-with-code-a-parenthesis-and-m1-a-number",
                "a-title-with-code-a-parenthesis-and-m1-a-number-1",
            },
        )

    def test_code_runs_as_written(self):
        for name, extract in DOCUMENTS.items():
            path = ROOT / name
            self.assertTrue(path.exists(), f"{name} is missing")
            blocks = extract(path.read_text(encoding="utf-8"))
            self.assertTrue(blocks, f"{name} holds no Python code to check")
            namespace = {"__name__": "__documentation__"}
            for k, block in enumerate(blocks, start=1):
                with self.subTest(document=name, block=k, first_line=block.splitlines()[0]):
                    code = compile(block, f"{name} (Python block {k})", "exec")
                    if "DWaveSampler(" in block:
                        continue  # needs a quantum computer
                    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                        warnings.simplefilter("ignore")
                        exec(code, namespace)

    def _check_target(self, source: pathlib.Path, target: str) -> None:
        """A link ``target`` of the document ``source`` names a file, and a heading if it says so."""
        path, _, fragment = target.partition("#")
        destination = (source.parent / path).resolve() if path else source
        self.assertTrue(destination.exists(), f"{target} names no file")
        self.assertTrue(destination.is_relative_to(ROOT), f"{target} leaves the repository")
        if fragment and destination.suffix == ".md":
            anchors = markdown_anchors(destination.read_text(encoding="utf-8"))
            self.assertIn(fragment, anchors, f"{target} names no heading")

    def test_links_resolve(self):
        for name in DOCUMENTS:
            source = ROOT / name
            text = source.read_text(encoding="utf-8")
            if source.suffix == ".md":
                targets = [
                    target
                    for target in markdown_links(text)
                    if not re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", target)  # a URL with a scheme
                ]
                self.assertTrue(targets, f"{name} links to nothing")
            else:  # links into the repository are absolute; resolve them from the root
                targets = re.findall(re.escape(REPOSITORY) + r"([^\s>`]+)", text)
                source = ROOT / "README.rst"
            for target in targets:
                with self.subTest(document=name, target=target):
                    self._check_target(source, target)


if __name__ == "__main__":
    unittest.main()
