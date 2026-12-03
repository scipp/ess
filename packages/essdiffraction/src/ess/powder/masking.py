# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024 Scipp contributors (https://github.com/scipp)
"""
Masking functions for the powder workflow.
"""

import scipp as sc

from .types import (
    MaskIdCoordLocations,
    RunType,
    TofMask,
    TwoThetaMask,
    WavelengthDetector,
    WavelengthMask,
)


def apply_masks(
    data: WavelengthDetector[RunType],
    tof_mask_func: TofMask,
    wavelength_mask_func: WavelengthMask,
    two_theta_mask_func: TwoThetaMask,
) -> sc.DataArray:
    """ """
    out = data.copy(deep=False)

    for dim, mask in {
        "tof": tof_mask_func,
        "wavelength": wavelength_mask_func,
        "two_theta": two_theta_mask_func,
    }.items():
        if mask is not None:
            if out.is_binned and (dim in out.bins.coords):
                out.bins.masks[dim] = mask(out.bins.coords[dim])
            else:
                coord = (
                    sc.midpoints(out.coords[dim])
                    if out.coords.is_edges(dim, dim)
                    else out.coords[dim]
                )
                out.masks[dim] = mask(coord)

    return out


def get_mask_id_coord_locs() -> MaskIdCoordLocations:
    # The powder workflow may pull the pixel masks from a different
    # source from the default ("detector_number"), so we splice in this
    # provider for `get_calibrated_detector()` to get the correct
    # source.
    return {"detector_number", "detector_id", "spectrum"}


providers = (get_mask_id_coord_locs,)
