# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Elastic momentum transfer for a stationary MAGIC PSC154 setting."""

import numpy as np
import sciline as sl
import scipp as sc
import scippnexus as snx
from scippneutron.conversion.beamline import straight_scattered_beam, two_theta

from ess.reduce.nexus.types import Position, RunType, SampleRun
from ess.reduce.unwrap import WavelengthDetector

from .wavelength import AnalysisWavelengthBand, wavelength_limits


class QLabDetector(sl.Scope[RunType, sc.DataArray], sc.DataArray):
    """Events with laboratory-frame momentum transfer, grouped by detector pixel."""


def laboratory_q(
    data: WavelengthDetector[SampleRun],
    sample: Position[snx.NXsample, SampleRun],
    band: AnalysisWavelengthBand,
) -> QLabDetector[SampleRun]:
    """Compute Q_lab = k_incident - k_scattered for events inside the analysis band."""
    unit = data.bins.coords['wavelength'].bins.unit
    lo, hi = wavelength_limits(band, unit=unit)
    # Scipp slices exclude the upper edge. Mantid includes both endpoints.
    start = sc.scalar(lo, unit=unit)
    stop = sc.scalar(np.nextafter(hi, np.inf), unit=unit)
    selected = data.bins['wavelength', start:stop].drop_coords('wavelength')

    # PSC154 collimation slit sets 3 and 4 define local +Z at the sample.
    # The curved guide places the moderator off this final beam axis.
    incident = sc.vector([0, 0, 1], unit='m')
    scattered = straight_scattered_beam(
        position=selected.coords['position'], sample_position=sample
    )
    direction = incident / sc.norm(incident) - scattered / sc.norm(scattered)
    wavelength = selected.bins.coords['wavelength'].to(
        unit='angstrom', dtype='float64', copy=False
    )
    q = (2 * np.pi * direction) / wavelength
    angle = two_theta(incident_beam=incident, scattered_beam=scattered)
    return QLabDetector[SampleRun](
        selected.assign_coords(two_theta=angle).bins.assign_coords(Q_lab=q)
    )
