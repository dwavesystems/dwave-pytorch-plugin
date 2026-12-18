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
"""The convention for spins and its checks: the one place where the package decides whether a
tensor holds spins.

A spin is ``-1`` or ``+1`` in a tensor of a floating dtype, with one column per variable. Every
public call of the package that takes spins checks them with :func:`validate_spins`, and every
call that takes soft spins, with values anywhere between ``-1`` and ``+1``, checks them with
:func:`validate_soft_spins`. Both raise instead of converting: a tensor of bits ``0`` and ``1``,
of integers or of another width is refused with a message that says what was found, because a
quantity computed from it would be a number with no meaning.
"""
from __future__ import annotations

import torch

__all__ = ["validate_soft_spins", "validate_spins"]


def _check_layout(
    spins: torch.Tensor, name: str, dim: int | None, ndim: int | None, min_ndim: int
) -> None:
    """Raise unless ``spins`` is a floating tensor with the expected dimensions."""
    if not isinstance(spins, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(spins).__name__}.")
    if not spins.is_floating_point():
        raise ValueError(
            f"{name} must have a floating dtype, got {spins.dtype}: spins are -1.0 and +1.0, so "
            f"cast integers with `.float()` and map bits b to spins with `2 * b - 1` first."
        )
    last = "dim" if dim is None else str(dim)
    if ndim is not None and spins.ndim != ndim:
        leading = ", ".join(["rows"] * (ndim - 1))
        expected = f"({leading}, {last})" if leading else f"({last},)"
        raise ValueError(
            f"{name} must have {ndim} dimensions, {expected}, got shape {tuple(spins.shape)}."
        )
    if spins.ndim < max(min_ndim, 1):
        raise ValueError(
            f"{name} must have at least {max(min_ndim, 1)} dimension(s) with one column per "
            f"variable in the last, got shape {tuple(spins.shape)}."
        )
    if dim is not None and spins.shape[-1] != dim:
        raise ValueError(
            f"{name} must have one column for each of the {dim} variables in its last dimension, "
            f"got shape {tuple(spins.shape)}."
        )


def _looks_like_bits(values: torch.Tensor) -> bool:
    """Whether every entry is ``0`` or ``1`` and both occur."""
    zeros, ones = values == 0, values == 1
    return bool((zeros | ones).all()) and bool(zeros.any()) and bool(ones.any())


def _all_spins(values: torch.Tensor, unknown: bool) -> bool:
    """Whether every entry is ``-1`` or ``+1`` (or, with ``unknown``, NaN): the least and the
    greatest absolute value are then both 1. One pass decides when no entry is NaN, which keeps
    the check cheap where it runs often, as in the block updates of a sampler."""
    if values.numel() == 0:
        return True
    magnitude = values.abs()
    low, high = torch.aminmax(magnitude)
    if bool(low == 1) and bool(high == 1):
        return True
    if not unknown:
        return False
    low, high = torch.aminmax(magnitude.nan_to_num_(nan=1.0))
    return bool(low == 1) and bool(high == 1)


def validate_spins(
    spins: torch.Tensor,
    name: str = "spins",
    *,
    dim: int | None = None,
    ndim: int | None = None,
    min_ndim: int = 1,
    unknown: bool = False,
) -> None:
    """Raise unless ``spins`` is a floating tensor whose entries are all ``-1`` or ``+1``.

    Args:
        spins (torch.Tensor): The tensor to check, of shape ``(..., dim)``.
        name (str): How the error messages name the tensor. Defaults to ``"spins"``.
        dim (int, optional): The number of variables, which the last dimension must equal.
            Defaults to ``None``, any.
        ndim (int, optional): The exact number of dimensions. Defaults to ``None``, any number
            of at least ``min_ndim``.
        min_ndim (int): The least number of dimensions. Defaults to 1.
        unknown (bool): Whether entries may also be ``torch.nan``, the mark of a spin that is
            not known, as in conditional sampling. Defaults to ``False``.

    Raises:
        TypeError: If ``spins`` is not a tensor.
        ValueError: If ``spins`` has an integer or boolean dtype, has another number of
            dimensions or columns than expected, or holds an entry other than ``-1`` and
            ``+1`` (and, with ``unknown``, ``torch.nan``). The message says when the tensor
            holds bits.
    """
    _check_layout(spins, name, dim, ndim, min_ndim)
    values = spins.detach()
    if _all_spins(values, unknown):
        return
    valid = values.abs() == 1
    if unknown:
        valid = valid | values.isnan()
    allowed = "-1, +1 and NaN (an unknown spin)" if unknown else "-1 and +1"
    if _looks_like_bits(values[~values.isnan()] if unknown else values):
        raise ValueError(
            f"{name} must hold only {allowed}, but holds 0s and 1s: these are bits. Map bits b "
            f"to spins with `2 * b - 1`."
        )
    count = int((~valid).sum())
    finite = values[values.isfinite()]
    span = (
        f"the finite values range from {float(finite.min()):g} to {float(finite.max()):g}"
        if finite.numel()
        else "no entry is finite"
    )
    infinite = int(values.isinf().sum()) + (0 if unknown else int(values.isnan().sum()))
    if infinite:
        span += f"; {infinite} are NaN or infinite"
    raise ValueError(
        f"{name} must hold only {allowed}; {count} of {values.numel()} entries are something "
        f"else ({span})."
    )


def validate_soft_spins(
    spins: torch.Tensor,
    name: str = "spins",
    *,
    dim: int | None = None,
    ndim: int | None = None,
    min_ndim: int = 1,
) -> None:
    """Raise unless ``spins`` is a floating tensor of finite values between ``-1`` and ``+1``.

    Soft spins, such as the output of a ``tanh``, lie anywhere in ``[-1, 1]``; spins proper are
    the special case at the two ends. Bits lie in the same interval, so their values alone
    cannot tell them from soft spins. A tensor whose entries are all exactly ``0`` or ``1``,
    with both present, is therefore refused as bits: the output of a continuous function does
    not land on exactly these two values.

    Args:
        spins (torch.Tensor): The tensor to check, of shape ``(..., dim)``.
        name (str): How the error messages name the tensor. Defaults to ``"spins"``.
        dim (int, optional): The number of variables, which the last dimension must equal.
            Defaults to ``None``, any.
        ndim (int, optional): The exact number of dimensions. Defaults to ``None``, any number
            of at least ``min_ndim``.
        min_ndim (int): The least number of dimensions. Defaults to 1.

    Raises:
        TypeError: If ``spins`` is not a tensor.
        ValueError: If ``spins`` has an integer or boolean dtype, has another number of
            dimensions or columns than expected, holds an entry that is not finite or lies
            outside ``[-1, 1]``, or holds only 0s and 1s, both present.
    """
    _check_layout(spins, name, dim, ndim, min_ndim)
    values = spins.detach()
    if values.numel():
        # One pass decides the usual case. NaN fails both comparisons and an infinite value
        # one of them; bits have the least value 0 and the greatest 1, which the tests below
        # tell from soft spins that happen to have these extremes
        low, high = torch.aminmax(values)
        if bool(low >= -1) and bool(high <= 1) and not (bool(low == 0) and bool(high == 1)):
            return
    if not bool(values.isfinite().all()):
        count = int((~values.isfinite()).sum())
        raise ValueError(
            f"{name} must hold finite values in [-1, 1]; {count} of {values.numel()} entries "
            f"are NaN or infinite."
        )
    if bool((values.abs() > 1).any()):
        raise ValueError(
            f"{name} must hold values in [-1, 1]; they range from {float(values.min()):g} to "
            f"{float(values.max()):g}."
        )
    if _looks_like_bits(values):
        raise ValueError(
            f"{name} must hold spins or soft spins in [-1, 1], but holds only 0s and 1s: "
            f"these are bits. Map bits b to spins with `2 * b - 1`."
        )
