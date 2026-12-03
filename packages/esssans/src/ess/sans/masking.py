# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023 Scipp contributors (https://github.com/scipp)
"""
Masking functions for the loki workflow.
"""

from .types import (
    ComputedMasks,
    CorrectedDetector,
    Numerator,
    RunType,
    WavelengthDetector,
)


def get_computed_masks() -> ComputedMasks:
    """
    Notes
    -----
    This is mostly a hook provided for the convenience of other
    instruments (e.g. those of ISIS'), so that they can override it with
    actual computed results.
    """
    return ComputedMasks({})


def get_corrected_detector(
    data: WavelengthDetector[RunType],
    masks: ComputedMasks,
) -> CorrectedDetector[RunType, Numerator]:
    """Apply computed masks to the raw data."""
    return CorrectedDetector[RunType, Numerator](data.assign_masks(masks))


providers = (get_computed_masks, get_corrected_detector)
