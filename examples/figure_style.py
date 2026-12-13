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
"""The shared look of the figures that the example scripts draw for the documentation.

An example that takes ``--outdir`` imports this module inside its drawing function, so the
examples run without ``matplotlib`` when no figure is asked for. Run an example from the root of
the repository, for instance ``python examples/parallel_tempering.py --outdir docs/media``.

Colour does one job per figure:

* Series that must be told apart take the categorical colours ``SERIES`` in their fixed order:
  blue, vermillion, green. A fourth line takes ``PINK`` together with a line style of its own and
  a label on the line.
* A quantity that a figure compares against, such as an exact value, the data or the line
  ``y = x``, is not a series. Draw it with :func:`reference_line` or :func:`identity_line`, or in
  ``CONTEXT`` grey.
* Signed quantities, such as correlations, take the diverging map ``DIVERGING`` with zero at its
  centre, and spins the two-colour map of :func:`spin_colormap`.

Text is ``INK`` or ``MUTED``, never the colour of a series.
"""
import os
from typing import Any

INK = "#1a1a1a"  # titles, labels and legends
MUTED = "#6a6a6a"  # axes, ticks and reference lines
GRID = "#dcdcdc"  # hairline grid
CONTEXT = "#9a9a9a"  # marks that give context: a state before training, a control
EMPTY = "#f0f0f0"  # the spin -1 in a picture of spins

BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"
PINK = "#CC79A7"
SERIES = (BLUE, VERMILLION, GREEN)

DIVERGING = "RdBu_r"  # blue below zero, red above, a neutral centre

# Keyword arguments of ``ax.plot`` for points: a white edge keeps overlapping points apart
POINTS = dict(linestyle="none", marker="o", markersize=6.5, markeredgecolor="white",
              markeredgewidth=0.9)


def new_figure(ncols: int = 1, nrows: int = 1, width: float | None = None,
               height: float = 4.0, **subplot_kwargs: Any) -> tuple[Any, Any]:
    """Create a figure of the documentation's sizes.

    Args:
        ncols (int): Number of columns of axes.
        nrows (int): Number of rows of axes.
        width (float | None): Width in inches. The default is 7.2 for one column and 9.6 for more.
        height (float): Height in inches.
        **subplot_kwargs (Any): Passed to ``Figure.subplots``, for example ``sharey=True``.

    Returns:
        tuple[Any, Any]: The ``matplotlib`` figure, and its axes: one object for a single
        panel, otherwise an array.
    """
    from matplotlib.figure import Figure

    if width is None:
        width = 7.2 if ncols == 1 else 9.6
    fig = Figure(figsize=(width, height), layout="constrained")
    axes = fig.subplots(nrows, ncols, **subplot_kwargs)
    return fig, axes


def style(ax: Any, grid: bool = True) -> None:
    """Give axes the documentation's quiet frame: two muted spines and a hairline grid.

    Args:
        ax (Any): The ``matplotlib`` axes.
        grid (bool): Whether to draw the grid. Pictures of spins and of matrices take none.
    """
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9, width=0.8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    if grid:
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def title(ax: Any, text: str) -> None:
    """Set a left-aligned title: one plain sentence that says what the panel shows.

    Args:
        ax (Any): The ``matplotlib`` axes.
        text (str): The title.
    """
    ax.set_title(text, loc="left", fontsize=10.5, color=INK)


def legend(ax: Any, **kwargs: Any) -> Any:
    """Add a frameless legend in the text colour.

    Args:
        ax (Any): The ``matplotlib`` axes.
        **kwargs (Any): Passed to ``ax.legend``, for example ``loc="upper right"``.

    Returns:
        Any: The legend.
    """
    kwargs.setdefault("fontsize", 9)
    return ax.legend(frameon=False, labelcolor=INK, **kwargs)


def reference_line(ax: Any, value: float, label: str, horizontal: bool = True,
                   at: float = 1.0, before: bool = False) -> None:
    """Draw a quantity to compare against as a dashed line that carries its name.

    The name sits above a horizontal line and to the right of a vertical one. Move it with
    ``at`` and ``before`` when it would cover data there.

    Args:
        ax (Any): The ``matplotlib`` axes.
        value (float): Where the line sits.
        label (str): The name of the quantity, with its number if it has one: ``"exact 0.34"``.
        horizontal (bool): Whether the line is horizontal (a value of ``y``) or vertical.
        at (float): Where along the line the name sits, as a fraction of the axes: 1 is the
            right end of a horizontal line and the top of a vertical one, 0 the other end.
        before (bool): Whether the name sits on the other side: below a horizontal line, to the
            left of a vertical one.
    """
    line = ax.axhline if horizontal else ax.axvline
    line(value, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=2)
    along = "right" if at > 0.5 else "left"
    inward = -4 if at > 0.5 else 4
    if horizontal:
        ax.annotate(label, xy=(at, value), xycoords=("axes fraction", "data"),
                    xytext=(inward, -4 if before else 4), textcoords="offset points", ha=along,
                    va="top" if before else "bottom", fontsize=9, color=MUTED)
    else:
        ax.annotate(label, xy=(value, at), xycoords=("data", "axes fraction"),
                    xytext=(-4 if before else 4, inward), textcoords="offset points",
                    ha="right" if before else "left", va="top" if at > 0.5 else "bottom",
                    fontsize=9, color=MUTED)


def identity_line(ax: Any, label: str = "y = x") -> None:
    """Draw the line ``y = x`` across the data, and give both axes the same limits.

    Call it after the data are drawn. Points on the line are points where the two axes agree.

    Args:
        ax (Any): The ``matplotlib`` axes.
        label (str): The name written beside the upper end of the line, on its lower side.
    """
    low = min(ax.get_xlim()[0], ax.get_ylim()[0])
    high = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([low, high], [low, high], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    near_end = low + 0.93 * (high - low)
    ax.annotate(label, xy=(near_end, near_end), xytext=(6, -6), textcoords="offset points",
                ha="left", va="top", fontsize=9, color=MUTED)


def spin_colormap() -> Any:
    """The two colours of a picture of spins: ``-1`` nearly white, ``+1`` blue.

    Returns:
        Any: A ``matplotlib`` colormap for ``ax.imshow(spins, cmap=..., vmin=-1, vmax=1)``.
    """
    from matplotlib.colors import ListedColormap

    return ListedColormap([EMPTY, BLUE])


def save(fig: Any, outdir: str, name: str) -> str:
    """Write a figure as a PNG file and report where.

    Args:
        fig (Any): The ``matplotlib`` figure.
        outdir (str): The directory, created if missing.
        name (str): The file name, ending in ``.png``.

    Returns:
        str: The path of the file.
    """
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.savefig(path, dpi=150, facecolor="white")
    print(f"wrote {path}")
    return path
