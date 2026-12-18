# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import importlib.metadata

from scippneutron import instrument_view

from ..reflectometry import supermirror
from . import (
    conversions,
    diagnostics,
    load,
    maskings,
    normalization,
    orso,
    resolution,
    workflow,
)
from .mcstas import (
    EstiaMcStasMonitorHistogramWorkflow,
    EstiaMcStasMonitorIntegratedWorkflow,
    EstiaMcStasProtonChargeWorkflow,
    EstiaMcStasUnnormalizedWorkflow,
    EstiaMcStasWorkflow,
)
from .types import (
    AngularResolution,
    SampleSizeResolution,
    WavelengthResolution,
)
from .workflow import (
    EstiaMonitorHistogramWorkflow,
    EstiaMonitorIntegratedWorkflow,
    EstiaProtonChargeWorkflow,
    EstiaUnnormalizedWorkflow,
    EstiaWorkflow,
)

try:
    __version__ = importlib.metadata.version("essreflectometry")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "AngularResolution",
    "EstiaMcStasMonitorHistogramWorkflow",
    "EstiaMcStasMonitorIntegratedWorkflow",
    "EstiaMcStasProtonChargeWorkflow",
    "EstiaMcStasUnnormalizedWorkflow",
    "EstiaMcStasWorkflow",
    "EstiaMonitorHistogramWorkflow",
    "EstiaMonitorIntegratedWorkflow",
    "EstiaProtonChargeWorkflow",
    "EstiaUnnormalizedWorkflow",
    "EstiaWorkflow",
    "SampleSizeResolution",
    "WavelengthResolution",
    "__version__",
    "conversions",
    "diagnostics",
    "instrument_view",
    "load",
    "maskings",
    "normalization",
    "orso",
    "resolution",
    "supermirror",
    "workflow",
]
