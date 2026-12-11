# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

import importlib.metadata

from .crystal import HKLDetector, UBMatrix
from .momentum_transfer import QLabDetector, QSampleDetector
from .regions import IntegrationSigmas, ReflectionEvents, ReflectionRegions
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
    'HKLDetector',
    'IntegrationSigmas',
    'MagicWorkflow',
    'QLabDetector',
    'QSampleDetector',
    'ReflectionEvents',
    'ReflectionRegions',
    'SettingIndex',
    'SettingPulseWindows',
    'UBMatrix',
    'WavelengthFitBand',
    '__version__',
    'default_parameters',
]
