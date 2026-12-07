# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024 Scipp contributors (https://github.com/scipp)
"""NeXus utilities.

This module defines functions and domain types that can be used
to build Sciline pipelines for simple workflows.
If multiple different kinds of files (e.g., sample and background runs)
are needed, custom types and providers need to be defined to wrap
the basic ones here.

Providers / functions are available from here directly.
The submodule :mod:`types` defines all domain types.
"""

from . import types
from ._nexus_loader import (
    compute_component_position,
    compute_detector_position,
    extract_signal_data_array,
    group_event_data,
    load_component,
    load_data,
    load_from_path,
    load_multi_components,
    load_multi_data,
    open_component_group,
    open_nexus_file,
)
from ._source_pulses import (
    SourcePulseEstimate,
    SourcePulseEvidence,
    derive_source_pulse_pattern,
    merge_ticks_to_source_pulses,
)
from .workflow import GenericNeXusWorkflow, set_reference_opening_time

__all__ = [
    'GenericNeXusWorkflow',
    'SourcePulseEstimate',
    'SourcePulseEvidence',
    'compute_component_position',
    'compute_detector_position',
    'derive_source_pulse_pattern',
    'extract_signal_data_array',
    'group_event_data',
    'load_component',
    'load_data',
    'load_from_path',
    'load_multi_components',
    'load_multi_data',
    'merge_ticks_to_source_pulses',
    'open_component_group',
    'open_nexus_file',
    'set_reference_opening_time',
    'types',
]
