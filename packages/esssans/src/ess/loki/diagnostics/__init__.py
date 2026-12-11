# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

from functools import partial

from ess.reduce.diagnostics.mask_editor import MaskEditor

from .bank_viewer import LokiBankViewer
from .instrument_view import InstrumentView, instrument_view
from .load_nexus import load_detectors, load_monitors

LokiMaskEditor = partial(MaskEditor, instrument="loki")

del MaskEditor

__all__ = [
    'InstrumentView',
    'LokiBankViewer',
    'LokiMaskEditor',
    'instrument_view',
    'load_detectors',
    'load_monitors',
]
