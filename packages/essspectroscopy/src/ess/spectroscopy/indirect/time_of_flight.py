# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)

"""Utilities for computing real neutron time-of-flight for indirect geometry."""

from collections.abc import Iterable
from dataclasses import asdict

import sciline
import scipp as sc
import scippnexus as snx

from ess.reduce import unwrap as reduce_unwrap
from ess.reduce.unwrap.types import DetectorLtotal, WavelengthLutMode

from ..types import (
    DataAtSample,
    ErrorLimitedLookupTable,
    FrameUnwrapBackend,
    LookupTable,
    LookupTableRelativeErrorThreshold,
    MonitorCoordTransformGraph,
    MonitorLtotal,
    MonitorType,
    NeXusDetectorName,
    PrimarySpecCoordTransformGraph,
    PulseStrideOffset,
    RawDetector,
    RawMonitor,
    RunType,
    WavelengthDetector,
    WavelengthMonitor,
)


def TofWorkflow(
    *,
    run_types: Iterable[sciline.typing.Key],
    monitor_types: Iterable[sciline.typing.Key],
    wavelength_from: WavelengthLutMode = "analytical",
) -> sciline.Pipeline:
    workflow = reduce_unwrap.GenericUnwrapWorkflow(
        run_types=run_types,
        monitor_types=monitor_types,
        wavelength_from=wavelength_from,
    )
    for provider in providers:
        workflow.insert(provider)
    return workflow


def detector_ltotal_at_sample(
    primary_graph: PrimarySpecCoordTransformGraph[RunType],
) -> DetectorLtotal[RunType]:
    """Return L1, the flight path from the source to the sample.

    :func:`detector_wavelength_data` shifts the event times back to the sample
    (subtracting the secondary flight time), so the lookup table is evaluated at L1
    and not at the full path to the detector pixel.
    The full path cannot be used because the neutron speed changes at the sample.

    This depends on the beamline geometry only, not on event data,
    so that the lookup table derived from it does not change between chunks
    when streaming.
    """
    geometry = sc.DataArray(sc.scalar(0.0)).transform_coords(
        'L1', graph=primary_graph, keep_intermediate=False, keep_aliases=False
    )
    return DetectorLtotal[RunType](geometry.coords['L1'])


def detector_wavelength_data(
    sample_data: DataAtSample[RunType],
    lookup: ErrorLimitedLookupTable[RunType, snx.NXdetector],
    ltotal: DetectorLtotal[RunType],
    pulse_stride_offset: PulseStrideOffset,
    backend: FrameUnwrapBackend = FrameUnwrapBackend.default,
) -> WavelengthDetector[RunType]:
    """
    Convert the time-of-arrival data to wavelength data using a lookup table.

    The output data will have a wavelength coordinate.

    This is a wrapper around
    :func:`ess.reduce.unwrap.detector_wavelength_data`
    for indirect geometry spectrometers.
    The event times in ``sample_data`` are times at the sample,
    so ``ltotal`` must be L1, see :func:`detector_ltotal_at_sample`.
    """
    result = reduce_unwrap.to_wavelength.detector_wavelength_data(
        detector_data=RawDetector[RunType](sample_data),
        lookup=lookup,
        ltotal=ltotal,
        pulse_stride_offset=pulse_stride_offset,
        keep_event_time_offset=False,
        backend=backend,
    )
    # This is the incident wavelength at the sample.
    result.bins.coords['incident_wavelength'] = result.bins.coords.pop('wavelength')
    del result.bins.coords['event_time_zero']
    return result


def monitor_wavelength_data(
    monitor_data: RawMonitor[RunType, MonitorType],
    lookup: ErrorLimitedLookupTable[RunType, MonitorType],
    ltotal: MonitorLtotal[RunType, MonitorType],
    pulse_stride_offset: PulseStrideOffset,
    backend: FrameUnwrapBackend = FrameUnwrapBackend.default,
) -> WavelengthMonitor[RunType, MonitorType]:
    """
    Convert the time-of-arrival data to wavelength data using a lookup table.

    The output data will have a wavelength coordinate.

    This is a wrapper around
    :func:`ess.reduce.unwrap.monitor_wavelength_data`
    for indirect geometry spectrometers.
    """
    # Support old files that use 't' instead of 'frame_time'
    if 't' in monitor_data.dims:
        monitor_data = monitor_data.rename(t='frame_time')

    result = reduce_unwrap.to_wavelength.monitor_wavelength_data(
        monitor_data=monitor_data,
        lookup=lookup,
        ltotal=ltotal,
        pulse_stride_offset=pulse_stride_offset,
        keep_event_time_offset=False,
        backend=backend,
    )
    if result.is_binned:
        result.bins.coords['incident_wavelength'] = result.bins.coords.pop('wavelength')
    else:
        result = result.rename(wavelength='incident_wavelength')
    return result


def compute_monitor_ltotal(
    monitor_data: RawMonitor[RunType, MonitorType],
    coord_transform_graph: MonitorCoordTransformGraph,
) -> MonitorLtotal[RunType, MonitorType]:
    """Compute the path length from the source to the monitor."""
    return MonitorLtotal[RunType, MonitorType](
        monitor_data.transform_coords(
            'Ltotal',
            graph=coord_transform_graph,
            keep_intermediate=False,
            keep_aliases=False,
            rename_dims=False,
        ).coords['Ltotal']
    )


def mask_large_uncertainty_in_lut_detector(
    table: LookupTable[RunType, snx.NXdetector],
    error_threshold: LookupTableRelativeErrorThreshold,
) -> ErrorLimitedLookupTable[RunType, snx.NXdetector]:
    """
    Mask regions in the wavelength lookup table with large uncertainty using NaNs.

    The threshold is looked up under the key ``'detector'``.
    The same threshold is applied to all triplets.

    Parameters
    ----------
    table:
        Lookup table with wavelength as a function of distance and time-of-arrival.
    error_threshold:
        Threshold for the relative standard deviation (coefficient of variation) of the
        projected wavelength above which values are masked.

    See also
    --------
    essreduce.unwrap.mask_large_uncertainty_in_lut:
        The underlying implementation.
    """
    from ess.reduce.unwrap.to_wavelength import (
        mask_large_uncertainty_in_lut,
    )

    return ErrorLimitedLookupTable[RunType, snx.NXdetector](
        **asdict(
            mask_large_uncertainty_in_lut(
                table=table,
                error_threshold=error_threshold,
                component_name=NeXusDetectorName('detector'),
            )
        )
    )


providers = (
    compute_monitor_ltotal,
    detector_ltotal_at_sample,
    detector_wavelength_data,
    mask_large_uncertainty_in_lut_detector,
    monitor_wavelength_data,
)
"""Providers for wavelength calculation on indirect geometry spectrometers.

The providers here override the default providers of
:class:`ess.reduce.unwrap.GenericUnwrapWorkflow`
to customize the workflow for indirect geometry spectrometers.
"""
