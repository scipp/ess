# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Assign MAGIC events to fixed reflection regions in sample-frame Q."""

from dataclasses import dataclass
from functools import reduce
from operator import or_

import numpy as np
import sciline as sl
import scipp as sc
from scipy.spatial import cKDTree

from ess.reduce.nexus.types import RunType, SampleRun

from .crystal import HKLDetector


class ReflectionRegions(sl.Scope[RunType, sc.Dataset], sc.Dataset):
    """Peak centres and radial/transverse resolution widths in reciprocal length."""


@dataclass(frozen=True)
class IntegrationSigmas:
    """Effective radial and transverse semi-axes from Mantid's half-sigma grid."""

    radial: float
    transverse: float


class ReflectionEvents(sl.Scope[RunType, sc.Dataset], sc.Dataset):
    """Signal and background_collar event lists for each supplied reflection."""


# The MAGIC Mantid workflow bins a fixed box once for all choices of semi-axes.
_BINS = np.array([71, 61, 61])
_HALF_BOX = 6 * np.array([1.15, 2.0, 2.0])  # In radial and transverse sigmas.


def _validate_extent(extent: IntegrationSigmas) -> None:
    choices = np.arange(2.5, 6.5, 0.5)
    if extent.radial not in choices or extent.transverse not in choices:
        raise ValueError('Choose semi-axes from 2.5 to 6.0 in half-sigma steps.')


def _local_axes(centre: np.ndarray) -> np.ndarray:
    radial = centre / np.linalg.norm(centre)
    across = np.cross([0.0, 1.0, 0.0], radial)
    if np.linalg.norm(across) < 1e-6:
        across = np.array([1.0, 0.0, 0.0])
    across /= np.linalg.norm(across)
    return np.stack([radial, across, np.cross(radial, across)])


def _unmasked_events(data: sc.DataArray) -> sc.DataArray:
    pixels = data.bins.assign_coords(
        detector_number=sc.bins_like(data, data.coords['detector_number'])
    )
    # bins.concat applies masks along the pixel dimension.
    for name, mask in data.masks.items():
        if mask.ndim == 0:
            pixels.masks[name] = mask.broadcast(sizes=data.sizes)
    events = pixels.bins.concat().value
    if events.masks:
        masked = reduce(or_, events.masks.values()).broadcast(sizes=events.sizes)
        events = events[~masked]
    return events


def _bin_members(events: sc.DataArray, rows: list[np.ndarray], dim: str) -> sc.Variable:
    offsets = np.cumsum([0, *map(len, rows)], dtype='int64')
    indices = np.concatenate(rows) if rows else np.empty(0, dtype=int)
    return sc.bins(
        data=events[events.dim, indices],
        dim=events.dim,
        begin=sc.array(dims=[dim], values=offsets[:-1], unit=None),
    )


def reflection_events(
    data: HKLDetector[SampleRun],
    regions: ReflectionRegions[SampleRun],
    extent: IntegrationSigmas,
) -> ReflectionEvents[SampleRun]:
    """Classify unmasked events by the centre of their local Mantid grid voxel."""
    dim = regions.dim
    centre = regions.coords['Q_sample']
    if centre.sizes != regions.sizes or centre.dtype != sc.DType.vector3:
        raise ValueError('Each reflection needs one Q_sample vector centre.')
    centres = centre.to(unit='1/angstrom', copy=False).values
    if not np.isfinite(centres).all() or np.any(np.linalg.norm(centres, axis=1) == 0):
        raise ValueError('Each Q_sample centre must be finite and nonzero.')
    widths = []
    for name in ('sigma_radial', 'sigma_transverse'):
        column = regions[name]
        if any(mask.any().value for mask in column.masks.values()):
            raise ValueError(f'Reflection regions contain masked {name} values.')
        width = column.data.to(unit='1/angstrom', dtype='float64', copy=False)
        if width.sizes != regions.sizes or not np.all(
            np.isfinite(width.values) & (width.values > 0)
        ):
            raise ValueError(f'Each reflection needs a finite positive {name}.')
        widths.append(width.values)

    _validate_extent(extent)
    members: dict[str, list[np.ndarray]] = {'signal': [], 'background_collar': []}
    events = _unmasked_events(data)
    q = events.coords['Q_sample'].to(unit='1/angstrom', copy=False).values
    tree = cKDTree(q)
    step = 2 * _HALF_BOX / _BINS
    for centre_q, radial, transverse in zip(centres, *widths, strict=True):
        half = _HALF_BOX * (radial, transverse, transverse)
        candidates = tree.query_ball_point(
            centre_q, np.linalg.norm(half), return_sorted=True
        )
        rows = np.asarray(candidates, dtype=int)
        # Mantid's near-Y fallback can give a slightly skewed basis.
        local = (q[rows] - centre_q) @ np.linalg.inv(_local_axes(centre_q))
        # Work in units of sigma at each voxel centre. Both masks end inside the box.
        indices = [
            np.searchsorted(np.linspace(-h, h, n + 1), offsets, side='right') - 1
            for offsets, h, n in zip(local.T, half, _BINS, strict=True)
        ]
        u, v, w = (np.stack(indices, axis=1) - _BINS // 2).T * step[:, None]
        across = np.hypot(v, w)
        signal = (u / extent.radial) ** 2 + (across / extent.transverse) ** 2 <= 1
        collar = (
            (np.abs(u) <= extent.radial)
            & (across > extent.transverse)
            & (across <= 1.8 * extent.transverse)
        )
        members['signal'].append(rows[signal])
        members['background_collar'].append(rows[collar])

    return ReflectionEvents[SampleRun](
        sc.Dataset(
            {name: _bin_members(events, rows, dim) for name, rows in members.items()},
            coords={
                **{
                    name: coord for name, coord in data.coords.items() if not coord.ndim
                },
                **regions.coords,
                'sigma_radial': regions['sigma_radial'].data,
                'sigma_transverse': regions['sigma_transverse'].data,
                'radial_sigmas': sc.scalar(extent.radial),
                'transverse_sigmas': sc.scalar(extent.transverse),
            },
        )
    )
