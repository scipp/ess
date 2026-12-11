# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Crystal coordinates for MAGIC detector events."""

import numpy as np
import sciline as sl
import scipp as sc

from ess.reduce.nexus.types import RunType, SampleRun

from .momentum_transfer import QSampleDetector


class UBMatrix(sl.Scope[RunType, sc.Variable], sc.Variable):
    """Oriented reciprocal basis in the sample frame, with Q_sample = 2π UB hkl."""


class HKLDetector(sl.Scope[RunType, sc.DataArray], sc.DataArray):
    """Pixel-binned detector with signed fractional event coordinate hkl_vec."""


def hkl_detector(
    data: QSampleDetector[SampleRun], ub: UBMatrix[SampleRun]
) -> HKLDetector[SampleRun]:
    """Express sample-frame Q in the supplied reciprocal basis."""
    if ub.ndim or ub.dtype != sc.DType.linear_transform3:
        raise ValueError('UB must be a scalar 3-by-3 linear transform.')
    if not np.isfinite(ub.value).all() or np.linalg.matrix_rank(ub.value) != 3:
        raise ValueError('UB must be finite and nonsingular.')
    # Convert the small matrix once, before applying it to every event.
    scale = sc.scalar(1.0, unit=ub.unit).to(unit='1/angstrom').value
    q_to_hkl = sc.spatial.linear_transform(
        value=np.linalg.inv(ub.value) / (2 * np.pi * scale), unit='angstrom'
    )
    q = data.bins.coords['Q_sample'].to(unit='1/angstrom', copy=False)
    return HKLDetector[SampleRun](data.bins.assign_coords(hkl_vec=q_to_hkl * q))
