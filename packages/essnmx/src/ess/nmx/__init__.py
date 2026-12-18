# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
# ruff: noqa: RUF100, E402, I

import importlib.metadata

from scippneutron import instrument_view

try:
    __version__ = importlib.metadata.version("essnmx")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"

del importlib

from .mcstas import NMXMcStasWorkflow
from .workflows import NMXWorkflow

__all__ = ["NMXMcStasWorkflow", "NMXWorkflow", "__version__", "instrument_view"]
