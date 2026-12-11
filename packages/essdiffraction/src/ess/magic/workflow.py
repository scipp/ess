# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

import sciline as sl
import scipp as sc
import scippnexus as snx

from ess.reduce.nexus import GenericNeXusWorkflow
from ess.reduce.nexus.types import (
    DetectorBankSizes,
    NeXusDetectorName,
    SampleRun,
    TransformationTimeFilter,
)
from ess.reduce.unwrap.to_wavelength import (
    detector_ltotal_from_straight_line_approximation,
)

from . import events
from .beamline import DETECTOR_BANK_SIZES
from .crystal import hkl_detector
from .momentum_transfer import laboratory_q, sample_q
from .regions import reflection_events
from .settings import SettingIndex, select_setting, setting_pulse_windows
from .wavelength import (
    AnalysisWavelengthBand,
    FrameSplit,
    fit_emission_time,
    wavelength_detector,
    wavelength_fit_band,
)

default_parameters = {
    DetectorBankSizes: DETECTOR_BANK_SIZES,
    NeXusDetectorName: 'magic_detector_a',
    SettingIndex: 0,
    TransformationTimeFilter[snx.NXdetector, SampleRun]: events.stationary_readback,
    FrameSplit: sc.scalar(22.0, unit='ms'),
    AnalysisWavelengthBand: sc.array(
        dims=['wavelength'], values=[0.65, 2.25], unit='angstrom'
    ),
}


def MagicWorkflow() -> sl.Pipeline:
    """Load MAGIC PSC154 events, compute coordinates and select reflection regions.

    Supply Filename[SampleRun]. SettingIndex defaults to zero and
    NeXusDetectorName defaults to bank A (`magic_detector_a`). HKL also
    requires UBMatrix[SampleRun]. ReflectionEvents additionally requires
    ReflectionRegions[SampleRun] and IntegrationSigmas.
    """
    workflow = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    for provider in (
        setting_pulse_windows,
        select_setting,
        events.time_interval,
        events.load_detector,
        events.load_setting_events,
        events.group_by_pixel,
        detector_ltotal_from_straight_line_approximation,
        wavelength_fit_band,
        fit_emission_time,
        wavelength_detector,
        laboratory_q,
        sample_q,
        hkl_detector,
        reflection_events,
    ):
        workflow.insert(provider)
    for key, value in default_parameters.items():
        workflow[key] = value
    return workflow
