# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Instrument diagnostics for MAGIC."""

from ess.reduce.diagnostics import load_nexus

load_detectors = load_nexus.load_detectors
load_monitors = load_nexus.load_monitors

del load_nexus

__all__ = [
    'load_detectors',
    'load_monitors',
]
