# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

"""Event wavelengths for merged MAGIC PSC154 simulations."""

from dataclasses import dataclass
from typing import NewType

import numpy as np
import scipp as sc
from scippneutron.conversion.tof import wavelength_from_tof

from ess.reduce.nexus.types import (
    RawChoppers,
    RawDetector,
    SampleRun,
    SourcePulsePattern,
)
from ess.reduce.unwrap import DetectorLtotal, WavelengthDetector

FrameSplit = NewType('FrameSplit', sc.Variable)
"""Time offsets below the split gain one source period."""

AnalysisWavelengthBand = NewType('AnalysisWavelengthBand', sc.Variable)
"""Inclusive wavelength limits for selecting Q events and the default chopper fit."""

WavelengthFitBand = NewType('WavelengthFitBand', sc.Variable)
"""Two endpoints of the wavelength interval used for fitting the emission time."""


def wavelength_fit_band(band: AnalysisWavelengthBand) -> WavelengthFitBand:
    """Use the analysis band for the chopper fit unless explicitly overridden."""
    return WavelengthFitBand(band)


def wavelength_limits(
    band: sc.Variable, *, unit: sc.Unit | str = 'angstrom'
) -> tuple[float, float]:
    bounds = band.to(unit=unit, dtype='float64').values
    if np.shape(bounds) != (2,) or not (0 < bounds[0] < bounds[1] < np.inf):
        raise ValueError('Expected two increasing positive wavelength limits.')
    return bounds[0], bounds[1]


@dataclass(frozen=True)
class EmissionTimeCalibration:
    """Mean emission time as intercept + slope * wavelength."""

    intercept: sc.Variable
    slope: sc.Variable


def _stationary(log: sc.DataArray | sc.Variable, unit: str, name: str) -> float:
    values = np.asarray(log.to(unit=unit, dtype='float64').values).ravel()
    if not values.size or not np.isfinite(values[0]) or np.any(values != values[0]):
        raise ValueError(f'Expected a finite, constant {name} for this scan.')
    return float(values[0])


def fit_emission_time(
    choppers: RawChoppers[SampleRun],
    band: WavelengthFitBand,
    pattern: SourcePulsePattern[SampleRun],
) -> EmissionTimeCalibration:
    """Fit the mean emission time of neutrons transmitted by both shaping disks.

    The merged simulation uses uniform production over the 2857 µs ESS pulse
    with the PSC154 moderator lag of 667 - 261 λ µs (λ in Å).
    The grids, slit-phase convention and transmission weighting follow the
    chopper_t0 calculation in the MAGIC team's Mantid reduction.
    """
    lo, hi = wavelength_limits(band)
    wavelength = np.arange(0.3, 3.0 + 0.0025, 0.005)
    wavelength = wavelength[(lo <= wavelength) & (wavelength <= hi)]
    lag = 667.0 - 261.0 * wavelength
    emitted = np.arange(2858)[None, :] + lag[:, None]
    transmitted = np.ones(emitted.shape, dtype=bool)

    for name in ('pulse_shape_chopper_1', 'pulse_shape_chopper_2'):
        disk = choppers[name]
        speed = abs(_stationary(disk['rotation_speed'], 'Hz', f'{name} speed'))
        if speed < 0.5:
            raise ValueError(f'{name} is parked. Supply an emission-time calibration.')
        rotations = speed * pattern.period.to(unit='s').value
        if abs(rotations - round(rotations)) >= 1e-8:
            raise ValueError(f'{name} does not repeat its phase every source pulse.')
        period = 1e6 / speed  # µs
        delay = _stationary(disk['delay'], 'us', f'{name} delay')
        # The source-relative distance is recorded along the incident beam path.
        distance = _stationary(
            disk['transformations']['distance'].value, 'm', 'distance'
        )
        arrival = emitted + distance * wavelength[:, None] * (1e6 / 3956.034)
        edges = disk['slit_edges'].to(unit='deg', dtype='float64').values.reshape(-1, 2)
        widths = edges[:, 1] - edges[:, 0]
        if np.any(~np.isfinite(edges)) or np.any((widths <= 0) | (widths > 360)):
            raise ValueError(f'{name} has invalid angular slit edges.')
        open_slit = np.zeros(emitted.shape, dtype=bool)
        for left, right in edges:
            centre = delay + (left + right) * 0.5 / 360.0 * period
            offset = (arrival - centre + period / 2) % period - period / 2
            open_slit |= np.abs(offset) <= 0.5 * (right - left) / 360.0 * period
        transmitted &= open_slit

    counts = transmitted.sum(axis=1)
    passing = counts > 0
    if passing.sum() < 2:
        raise ValueError(
            'Insufficient chopper transmission in the wavelength fit band.'
        )
    mean_time = (emitted * transmitted).sum(axis=1)[passing] / counts[passing]
    slope, intercept = np.polyfit(
        wavelength[passing], mean_time, deg=1, w=np.sqrt(counts[passing])
    )
    return EmissionTimeCalibration(
        intercept=sc.scalar(intercept, unit='us'),
        slope=sc.scalar(slope, unit='us/angstrom'),
    )


def wavelength_detector(
    raw: RawDetector[SampleRun],
    path: DetectorLtotal[SampleRun],
    pattern: SourcePulsePattern[SampleRun],
    split: FrameSplit,
    calibration: EmissionTimeCalibration,
) -> WavelengthDetector[SampleRun]:
    """Solve t = (m_n/h) L λ + intercept + slope λ after frame unwrapping."""
    period = pattern.period.to(unit='us')
    split = split.to(unit='us', dtype='float64')
    if not 0 <= split.value < period.value:
        raise ValueError('FrameSplit must be in [0, PulsePeriod).')
    intercept = calibration.intercept.to(unit='us', dtype='float64')
    if not np.isfinite(intercept.value) or not np.isfinite(calibration.slope.value):
        raise ValueError('Emission-time calibration coefficients must be finite.')
    corrected_tof = raw.bins.coords['event_time_offset'].to(
        unit='us', dtype='float64', copy=True
    )
    corrected_tof += sc.where(corrected_tof < split, period - intercept, -intercept)
    effective_path = path + (sc.constants.h / sc.constants.m_n * calibration.slope).to(
        unit=path.unit
    )
    valid_path = sc.isfinite(effective_path) & (
        effective_path > sc.scalar(0.0, unit=path.unit)
    )
    if not valid_path.all().value:
        raise ValueError('Emission-time correction requires a finite, positive path.')
    wavelength = wavelength_from_tof(tof=corrected_tof, Ltotal=effective_path)
    return WavelengthDetector[SampleRun](raw.bins.assign_coords(wavelength=wavelength))
