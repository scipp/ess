# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

import importlib.metadata

from .momentum_transfer import QLabDetector, QSampleDetector
from .settings import SettingIndex, SettingPulseWindows
from .wavelength import (
    AnalysisWavelengthBand,
    EmissionTimeCalibration,
    FrameSplit,
    WavelengthFitBand,
)
from .workflow import MagicWorkflow, default_parameters

try:
    __version__ = importlib.metadata.version("essdiffraction")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"

del importlib

__all__ = [
    'AnalysisWavelengthBand',
    'EmissionTimeCalibration',
    'FrameSplit',
    'MagicWorkflow',
    'QLabDetector',
    'QSampleDetector',
    'SettingIndex',
    'SettingPulseWindows',
    'WavelengthFitBand',
    '__version__',
    'default_parameters',
]
