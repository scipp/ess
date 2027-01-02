# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Calibration of the position along LoKI straws.

The position of a neutron along a straw is computed from the charge division.
This nominal position deviates from the true position.
The calibration is, for each straw, a polynomial that maps the nominal position
along the straw to the true position.

The polynomials of all banks are stored in one file, written by
:func:`save_straw_calibration`.
The data reduction reads the file with :func:`load_straw_calibration` and corrects
the pixel positions with :func:`apply_straw_calibration`.
The file stores the polynomials for the nominal positions defined by
:func:`nominal_positions`.

Straws without a polynomial in the file are flagged with the mask ``uncalibrated``.
A mask is used and not, e.g., zero coefficients, because every set of coefficients
is a valid polynomial: zero coefficients would move all pixels of the straw to its
midpoint.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import scipp as sc


def calibrate_positions(coefficients: sc.DataArray, x: sc.Variable) -> sc.DataArray:
    """Evaluate the calibration polynomials at nominal positions ``x``.

    Parameters
    ----------
    coefficients:
        Polynomial coefficients with dim ``power`` and coord ``reference_length``,
        e.g., from :func:`load_straw_calibration`.
        The variable of the polynomial is ``x / reference_length``.
        The mask ``uncalibrated`` is True for straws without calibration.
        Their coefficients are ignored.
    x:
        Nominal positions along the straws, e.g., pixel positions with dims
        ``(pixel,)`` or measured peak positions with dims ``(..., slit)``.

    Returns
    -------
    :
        True positions, with the mask of uncalibrated straws.
    """
    t = (sc.values(x) / coefficients.coords['reference_length']).to(
        unit='dimensionless', dtype='float64'
    )
    c = coefficients.data
    degree = c.sizes['power'] - 1
    result = c['power', degree]
    for power in range(degree - 1, -1, -1):
        result = result * t + c['power', power]
    return sc.DataArray(result, masks=dict(coefficients.masks))


def _straw_centre_and_axis(
    position: sc.Variable, dim: str
) -> tuple[sc.Variable, sc.Variable]:
    first, last = position[dim, 0], position[dim, -1]
    return 0.5 * (first + last), (last - first) / sc.norm(last - first)


def nominal_positions(position: sc.Variable, *, dim: str = 'pixel') -> sc.Variable:
    """Return the nominal positions of pixels along their straw.

    The position along a straw is measured from the midpoint between the first and
    the last pixel of the straw and is positive towards the last pixel.

    The pixel offsets of a bank in the NeXus file are not used directly, because
    their convention is not fixed. Files written at different times place the origin
    of the bank frame at one end of the straws or at the centre of the bank.
    The pixels run along -x in banks with horizontal straws but along +y in banks
    with vertical straws. In some files the straws are tilted against these axes by
    a few mrad.
    Measuring along the straw from its midpoint towards the last pixel gives one
    definition for all banks and all of these files.

    Parameters
    ----------
    position:
        Positions of the pixels as vectors, with one straw per slice along ``dim``.
        Any frame can be used, e.g., that of the pixel offsets of the bank.
    dim:
        Dimension along the straw.
    """
    centre, axis = _straw_centre_and_axis(position, dim)
    return sc.dot(position - centre, axis)


def apply_straw_calibration(
    position: sc.Variable, coefficients: sc.DataArray, *, dim: str = 'pixel'
) -> sc.Variable:
    """Move pixels along their straw to the calibrated positions.

    A pixel at the nominal position ``s`` along the straw
    (see :func:`nominal_positions`) is moved to ``polynomial(s)`` on the axis of the
    straw, which is the line through its first and last pixel.
    Pixels of uncalibrated straws are not moved.

    Parameters
    ----------
    position:
        Positions of the pixels as vectors, with dims of the straws and ``dim``.
    coefficients:
        Polynomial coefficients for the bank, e.g., from
        :func:`load_straw_calibration`.
    dim:
        Dimension along the straw.
    """
    centre, axis = _straw_centre_and_axis(position, dim)
    true = calibrate_positions(coefficients, sc.dot(position - centre, axis))
    calibrated = centre + true.data.to(unit=position.unit) * axis
    return sc.where(true.masks['uncalibrated'], position, calibrated)


_STRAW_DIMS = ('layer', 'tube', 'straw')
_FILE_HEADER = """\
# LoKI straw position calibration.
# One row per calibrated straw. Straws without a row are not calibrated.
# layer, tube, straw: Index of the straw within the bank. The detector numbers of a
#   bank increase by pixel, then straw, then tube, then layer.
# c0, c1, ...: true = c0 + c1 * nominal + c2 * nominal**2 + ...
#   Both positions are in metres along the straw, measured from the midpoint between
#   the first and the last pixel of the straw, positive towards the last pixel.
"""


def save_straw_calibration(
    filename: str | Path, calibration: Mapping[str, sc.DataArray]
) -> None:
    """Write the straw calibration of all banks to a text file (CSV).

    The file has one row per calibrated straw with the columns ``bank``, ``layer``,
    ``tube``, ``straw``, and the polynomial coefficients ``c0``, ``c1``, ...
    Straws that are masked as ``uncalibrated`` have no row.
    The file starts with comment lines that describe the format, e.g.:

    .. code-block:: text

        # LoKI straw position calibration.
        # ...
        bank,layer,tube,straw,c0,c1,c2,c3
        loki_detector_0,0,0,0,0.005,0.94,-0.014,0.2
        loki_detector_0,0,0,1,0.004,0.95,-0.012,0.1

    The polynomial maps the nominal position to the true position, both in metres:

    .. code-block:: text

        true = c0 + c1 * nominal + c2 * nominal**2 + ...

    To calibrate one bank and keep the others, load the previous file, replace the
    bank, and save:

    .. code-block:: python

        calibration = load_straw_calibration(previous, bank_sizes=DETECTOR_BANK_SIZES)
        calibration['loki_detector_3'] = coefficients
        save_straw_calibration(filename, calibration)

    Parameters
    ----------
    filename:
        Path of the file to write.
    calibration:
        Polynomial coefficients per bank with dims ``(layer, tube, straw, power)``,
        as accepted by :func:`calibrate_positions`.
        The polynomials must be for the nominal positions of
        :func:`nominal_positions`.
        Banks that are not in the mapping are not calibrated.
    """
    tables = []
    for bank, coefficients in calibration.items():
        c = coefficients.data.to(unit='m').transpose([*_STRAW_DIMS, 'power']).values
        # The coefficients are for nominal / reference_length, the file for nominal.
        scale = coefficients.coords['reference_length'].to(unit='m').value
        c = c / scale ** np.arange(c.shape[-1])
        index = np.nonzero(
            ~coefficients.masks['uncalibrated'].transpose(_STRAW_DIMS).values
        )
        table = pd.DataFrame(dict(zip(_STRAW_DIMS, index, strict=True)))
        table.insert(0, 'bank', bank)
        for power in range(c.shape[-1]):
            table[f'c{power}'] = c[..., power][index]
        tables.append(table)
    with open(filename, 'w') as f:
        f.write(_FILE_HEADER)
        if tables:
            pd.concat(tables).to_csv(f, index=False, lineterminator='\n')


def load_straw_calibration(
    filename: str | Path, *, bank_sizes: Mapping[str, Mapping[str, int]]
) -> dict[str, sc.DataArray]:
    """Load a straw calibration written by :func:`save_straw_calibration`.

    The file has one row per calibrated straw, e.g.:

    .. code-block:: text

        bank,layer,tube,straw,c0,c1,c2,c3
        loki_detector_0,0,0,0,0.005,0.94,-0.014,0.2

    Lines starting with ``#`` are ignored.

    Parameters
    ----------
    filename:
        Path of the file.
    bank_sizes:
        Sizes of the dims ``layer``, ``tube``, and ``straw`` of each bank, e.g.,
        :py:data:`ess.loki.workflow.DETECTOR_BANK_SIZES`.

    Returns
    -------
    :
        Polynomial coefficients per bank, for the banks in the file.
        Each has dims ``(layer, tube, straw, power)`` and can be passed to
        :func:`calibrate_positions` and :func:`apply_straw_calibration`.
        Straws without a row in the file are flagged with the mask
        ``uncalibrated`` and have NaN coefficients.
        :func:`apply_straw_calibration` leaves their pixels at the nominal positions.
        :class:`ess.loki.LokiWorkflow` masks these pixels and so excludes them from
        the reduction.
    """
    # Read as text and convert below: the float parser of pandas < 3.1 does not
    # reproduce the written values.
    table = pd.read_csv(filename, comment='#', dtype=str)
    columns = [f'c{power}' for power in range(len(table.columns) - 4)]
    if list(table.columns) != ['bank', *_STRAW_DIMS, *columns] or not columns:
        raise ValueError(
            f'{filename}: expected columns bank, layer, tube, straw, c0, c1, ..., '
            f'got {list(table.columns)}.'
        )
    table = table.astype(
        dict.fromkeys(_STRAW_DIMS, int) | dict.fromkeys(columns, float)
    )
    if table.duplicated(['bank', *_STRAW_DIMS]).any():
        raise ValueError(f'{filename}: more than one row for the same straw.')
    calibration = {}
    for bank, rows in table.groupby('bank'):
        if bank not in bank_sizes:
            raise ValueError(f"{filename}: unknown bank '{bank}'.")
        sizes = {dim: bank_sizes[bank][dim] for dim in _STRAW_DIMS}
        index = tuple(rows[dim].to_numpy() for dim in _STRAW_DIMS)
        if any(
            (i < 0).any() or (i >= size).any()
            for i, size in zip(index, sizes.values(), strict=True)
        ):
            raise ValueError(f'{filename}: {bank} has no straw with the given index.')
        values = np.full([*sizes.values(), len(columns)], np.nan)
        values[index] = rows[columns].to_numpy()
        data = sc.array(dims=[*sizes, 'power'], values=values, unit='m')
        calibration[bank] = sc.DataArray(
            data,
            coords={
                'power': sc.arange('power', len(columns), unit=None),
                'reference_length': sc.scalar(1.0, unit='m'),
            },
            masks={'uncalibrated': sc.isnan(data['power', 0])},
        )
    return calibration
