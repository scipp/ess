# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024 Scipp contributors (https://github.com/scipp)
"""
Default parameters, providers and utility functions for the Loki workflow.
"""

from typing import NewType

import sciline
import scipp as sc
import scippnexus as snx
from ess import sans
from ess.sans.parameters import typical_outputs

from ess.reduce import nexus
from ess.reduce.nexus.types import NeXusComponentLocationSpec
from ess.reduce.nexus.workflow import load_nexus_component
from ess.reduce.unwrap import SourceBounds, WavelengthLutMode
from ess.reduce.workflow import register_workflow

from ..sans.types import (
    DetectorBankSizes,
    DetectorPixelShape,
    DirectBeam,
    DirectBeamFilename,
    Incident,
    LookupTableRelativeErrorThreshold,
    NeXusComponent,
    NeXusMonitorName,
    NonBackgroundWavelengthRange,
    PixelShapePath,
    RunType,
    Transmission,
)
from .straw_calibration import apply_straw_calibration, load_straw_calibration

StrawCalibrationFilename = NewType('StrawCalibrationFilename', str | None)
"""File with the calibration of the positions along the straws, or None.

Written by :func:`ess.loki.straw_calibration.save_straw_calibration`.
"""

StrawCalibration = NewType('StrawCalibration', dict)
"""Polynomial coefficients of the straw calibration per detector bank.

Banks that are not in the dict are not calibrated and keep their nominal positions.
"""

UNCALIBRATED_STRAW_MASK = 'uncalibrated_straw'
"""Name of the mask of pixels in straws without calibration, in calibrated banks."""

DETECTOR_BANK_SIZES = {
    'loki_detector_0': {'layer': 4, 'tube': 56, 'straw': 7, 'pixel': -1},
    'loki_detector_1': {'layer': 4, 'tube': 16, 'straw': 7, 'pixel': -1},
    'loki_detector_2': {'layer': 4, 'tube': 12, 'straw': 7, 'pixel': -1},
    'loki_detector_3': {'layer': 4, 'tube': 16, 'straw': 7, 'pixel': -1},
    'loki_detector_4': {'layer': 4, 'tube': 12, 'straw': 7, 'pixel': -1},
    'loki_detector_5': {'layer': 4, 'tube': 28, 'straw': 7, 'pixel': -1},
    'loki_detector_6': {'layer': 4, 'tube': 32, 'straw': 7, 'pixel': -1},
    'loki_detector_7': {'layer': 4, 'tube': 20, 'straw': 7, 'pixel': -1},
    'loki_detector_8': {'layer': 4, 'tube': 32, 'straw': 7, 'pixel': -1},
}


def loki_default_parameters() -> dict:
    return {
        DetectorBankSizes: DETECTOR_BANK_SIZES,
        NeXusMonitorName[Incident]: 'beam_monitor_m1',
        NeXusMonitorName[Transmission]: 'beam_monitor_m3',
        PixelShapePath: 'pixel_shape',
        StrawCalibrationFilename: None,
        NonBackgroundWavelengthRange: None,
        # Used by analytical lookup tables, which treat the pulse as flat in time.
        # LoKI has no pulse-shaping choppers, so the window sets the mean and standard
        # deviation of the table wavelengths. A flat window mu +- sqrt(3) sigma has the
        # mean (mu = 1.76 ms) and standard deviation (sigma = 0.88 ms) of the emission
        # time of the McStas ESS source for 1-10 Angstrom.
        # This is not a cut: the two moments include the tail of the pulse, and
        # neutrons emitted outside the window get the table mean and standard
        # deviation like all others. Only at the tips of a frame, where no neutron
        # emitted within the window arrives, do they get no wavelength.
        SourceBounds: SourceBounds(
            time=(sc.scalar(0.24, unit='ms'), sc.scalar(3.29, unit='ms')),
            wavelength=(
                sc.scalar(0.001, unit='angstrom'),
                sc.scalar(15.0, unit='angstrom'),
            ),
        ),
        LookupTableRelativeErrorThreshold: {
            **{f'loki_detector_{i}': float('inf') for i in range(9)},
            # Monitors where renamed, beam_monitor_i is the old name
            # and beam_monitor_mi is the new.
            **{f'beam_monitor_{i}': float('inf') for i in range(5)},
            **{f'beam_monitor_m{i}': float('inf') for i in range(5)},
        },
    }


def detector_pixel_shape(
    detector: NeXusComponent[snx.NXdetector, RunType],
    pixel_shape_path: PixelShapePath,
) -> DetectorPixelShape[RunType]:
    return DetectorPixelShape[RunType](detector[pixel_shape_path])


def load_direct_beam(filename: DirectBeamFilename) -> DirectBeam:
    """Load direct beam from file."""
    return DirectBeam(sc.io.load_hdf5(filename))


def load_straw_calibration_file(
    filename: StrawCalibrationFilename, bank_sizes: DetectorBankSizes
) -> StrawCalibration:
    """Load the straw calibration, without a file no bank is calibrated."""
    if filename is None:
        return StrawCalibration({})
    return StrawCalibration(load_straw_calibration(filename, bank_sizes=bank_sizes))


def load_detector_with_straw_calibration(
    location: NeXusComponentLocationSpec[snx.NXdetector, RunType],
    calibration: StrawCalibration,
    bank_sizes: DetectorBankSizes,
) -> NeXusComponent[snx.NXdetector, RunType]:
    """Load a detector bank and replace its pixel offsets by the calibrated offsets.

    In a bank with calibration, the pixels of straws without calibration are masked
    with the mask :py:data:`UNCALIBRATED_STRAW_MASK`, which excludes them from the
    reduction: a straw without calibration is usually one whose calibration failed,
    and its nominal positions would bias the result.
    Banks without calibration are not masked and keep their nominal positions.

    This replaces, for detectors, the generic provider
    :func:`ess.reduce.nexus.workflow.load_nexus_component` and calls it to load the
    bank.
    The calibration is applied here and not when the pixel positions are computed,
    so that everything computed from the loaded bank uses the calibrated offsets.

    The calibration moves every pixel along the line through the first and the last
    pixel of its straw.
    It therefore does not depend on where the NeXus file places the origin of the
    pixel offsets or how it orients their axes, which differs between files
    (see :func:`ess.loki.straw_calibration.nominal_positions`).
    """
    detector = load_nexus_component(location, snx.NXdetector)
    bank = detector['nexus_component_name']
    if (coefficients := calibration.get(bank)) is not None:
        da = nexus.extract_signal_data_array(detector)
        offsets = snx.zip_pixel_offsets(da.coords).fold(
            'detector_number', sizes=bank_sizes[bank]
        )
        calibrated = apply_straw_calibration(offsets, coefficients)
        calibrated = calibrated.flatten(to='detector_number')
        for field in 'xyz':
            da.coords[f'{field}_pixel_offset'] = getattr(calibrated.fields, field)
        # The bank is folded into (layer, tube, straw, pixel) only later, so the mask
        # per straw is broadcast to all pixels and flattened like the data. The copy
        # makes the broadcast contiguous, which flatten requires.
        mask = coefficients.masks['uncalibrated'].broadcast(sizes=offsets.sizes)
        da.masks[UNCALIBRATED_STRAW_MASK] = mask.copy().flatten(to='detector_number')
    return NeXusComponent[snx.NXdetector, RunType](detector)


loki_providers = (detector_pixel_shape, load_direct_beam)


@register_workflow
def LokiWorkflow(
    wavelength_from: WavelengthLutMode = "analytical",
) -> sciline.Pipeline:
    """
    Workflow with default parameters for Loki.

    Parameters
    ----------
    wavelength_from:
        Mode for creating the wavelength lookup table. Possible values are
        'analytical', 'simulation', and 'file'. See
        https://scipp.github.io/ess/reduce/user-guide/unwrap/lut-building-methods.html

    Returns
    -------
    :
        Loki workflow as a sciline.Pipeline
    """
    workflow = sans.SansWorkflow(wavelength_from=wavelength_from)
    for provider in (
        *loki_providers,
        load_detector_with_straw_calibration,
        load_straw_calibration_file,
    ):
        workflow.insert(provider)
    for key, param in loki_default_parameters().items():
        workflow[key] = param
    workflow.typical_outputs = typical_outputs
    return workflow
