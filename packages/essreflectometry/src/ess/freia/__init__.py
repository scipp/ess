# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import importlib.metadata

from scippneutron import instrument_view

from ..reflectometry import supermirror
from . import (
    conversions,
    diagnostics,
    maskings,
    mcstas,
    normalization,
    orso,
    resolution,
    workflow,
)
from .mcstas import (
    FreiaMcStasMonitorHistogramWorkflow,
    FreiaMcStasMonitorIntegratedWorkflow,
    FreiaMcStasProtonChargeWorkflow,
    FreiaMcStasUnnormalizedWorkflow,
    FreiaMcStasWorkflow,
)
from .types import (
    AngularResolution,
    SampleSizeResolution,
    WavelengthResolution,
)
from .workflow import (
    FreiaMonitorHistogramWorkflow,
    FreiaMonitorIntegratedWorkflow,
    FreiaOffspecWorkflow,
    FreiaProtonChargeWorkflow,
    FreiaUnnormalizedWorkflow,
    FreiaWorkflow,
)

try:
    __version__ = importlib.metadata.version("essreflectometry")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "AngularResolution",
    "FreiaMcStasMonitorHistogramWorkflow",
    "FreiaMcStasMonitorIntegratedWorkflow",
    "FreiaMcStasProtonChargeWorkflow",
    "FreiaMcStasUnnormalizedWorkflow",
    "FreiaMcStasWorkflow",
    "FreiaMonitorHistogramWorkflow",
    "FreiaMonitorIntegratedWorkflow",
    "FreiaOffspecWorkflow",
    "FreiaProtonChargeWorkflow",
    "FreiaUnnormalizedWorkflow",
    "FreiaWorkflow",
    "SampleSizeResolution",
    "WavelengthResolution",
    "__version__",
    "conversions",
    "diagnostics",
    "instrument_view",
    "maskings",
    "mcstas",
    "normalization",
    "orso",
    "resolution",
    "supermirror",
    "workflow",
]
