# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Common utilities for diagnostic tools."""

import matplotlib as mpl
import numpy as np
import scipp as sc


def find_bin_index(coord: sc.Variable, size: int, pos: float) -> int | None:
    """
    Return the index of the bin containing ``pos`` or ``None`` if out of range.

    Parameters
    ----------
    coord:
        The coordinate variable representing the bin edges or centers.
    size:
        The number of bins.
    pos:
        The position to find the bin for.
    """
    edges = np.asarray(coord.values, dtype=float)
    if len(edges) == size:
        edges = centers_to_edges(edges)
    descending = edges[0] > edges[-1]
    if descending:
        edges = edges[::-1]
    index = int(np.searchsorted(edges, pos, side="right")) - 1
    if not 0 <= index < size:
        return None
    return size - 1 - index if descending else index


def centers_to_edges(centers: np.ndarray) -> np.ndarray:
    """
    Convert an array of bin centers to bin edges.

    Parameters
    ----------
    centers:
        The array of bin centers.
    """
    if len(centers) == 1:
        return np.array([centers[0] - 0.5, centers[0] + 0.5])
    mid = (centers[1:] + centers[:-1]) / 2
    return np.concatenate([[2 * centers[0] - mid[0]], mid, [2 * centers[-1] - mid[-1]]])


def check_interactive_backend() -> None:
    """
    Check if the current matplotlib backend is interactive.
    """
    if not any(b in mpl.get_backend().lower() for b in ('ipympl', 'widget')):
        raise RuntimeError(
            "This tool requires an interactive Matplotlib backend. "
            "Use `%matplotlib widget` at the start of your notebook."
        )
