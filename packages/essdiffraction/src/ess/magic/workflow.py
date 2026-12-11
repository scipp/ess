# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

import sciline as sl
import scippnexus as snx

from ess.reduce.nexus import GenericNeXusWorkflow
from ess.reduce.nexus.types import (
    DetectorBankSizes,
    NeXusDetectorName,
    SampleRun,
    TransformationTimeFilter,
)

from . import events
from .beamline import DETECTOR_BANK_SIZES
from .settings import SettingIndex, select_setting, setting_pulse_windows

default_parameters = {
    DetectorBankSizes: DETECTOR_BANK_SIZES,
    NeXusDetectorName: 'magic_detector_a',
    SettingIndex: 0,
    TransformationTimeFilter[snx.NXdetector, SampleRun]: events.stationary_readback,
}


def MagicWorkflow() -> sl.Pipeline:
    """Load RawDetector[SampleRun] for one stationary setting of a MAGIC NeXus run.

    Supply Filename[SampleRun]. SettingIndex defaults to zero and
    NeXusDetectorName defaults to bank A (`magic_detector_a`).
    """
    workflow = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    for provider in (
        setting_pulse_windows,
        select_setting,
        events.time_interval,
        events.load_detector,
        events.load_setting_events,
        events.group_by_pixel,
    ):
        workflow.insert(provider)
    for key, value in default_parameters.items():
        workflow[key] = value
    return workflow
