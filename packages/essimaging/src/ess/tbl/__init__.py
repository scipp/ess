# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)

import importlib.metadata

from scippneutron import instrument_view

from ..imaging import orca
from . import beamline
from .beamline import nexus_name
from .workflow import (
    OrcaNormalizedImagesWorkflow,
    TblOrcaWorkflow,
    TblWorkflow,
    default_parameters,
)

try:
    __version__ = importlib.metadata.version("essimaging")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"

del importlib

__all__ = [
    "OrcaNormalizedImagesWorkflow",
    "TblOrcaWorkflow",
    "TblWorkflow",
    "__version__",
    "beamline",
    "default_parameters",
    "instrument_view",
    "nexus_name",
    "orca",
]
