# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)

import importlib.metadata

try:
    __version__ = importlib.metadata.version("essreflectometry")
except importlib.metadata.PackageNotFoundError:
    __version__ = "0.0.0"


from . import conversions, load, maskings, normalization, types, workflow
from .workflow import OffspecWorkflow

del importlib

__all__ = (
    "OffspecWorkflow",
    "__version__",
    "conversions",
    "load",
    "maskings",
    "normalization",
    "types",
    "workflow",
)
