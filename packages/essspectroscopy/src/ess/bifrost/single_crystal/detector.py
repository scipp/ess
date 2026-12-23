# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

"""Bragg peak monitor handling for BIFROST."""

import scipp as sc
import scippnexus as snx
from ess.spectroscopy.types import (
    DetectorPositionOffset,
    ElasticMonitor,
    EmptyDetector,
    NeXusComponent,
    NeXusData,
    NeXusTransformation,
    RawDetector,
    RunType,
)

from ..detector import _assign_detector_position, get_single_calibrated_detector_bifrost


def get_calibrated_bragg_peak_monitor(
    monitor: NeXusComponent[ElasticMonitor, RunType],
    *,
    transform: NeXusTransformation[ElasticMonitor, RunType],
) -> EmptyDetector[RunType]:
    """Extract the data array corresponding to the Bragg peak monitor's signal field.

    BIFROST's Bragg peak monitor is the elastic monitor, named ``elastic_monitor``
    in NeXus files (``cbm5`` in instrument documentation) and written as an
    ``NXmonitor``. It has no pixel offsets, so its position is the transformed origin
    as in :func:`ess.reduce.nexus.workflow.get_calibrated_monitor`, rather than the
    per-pixel computation used for detectors. The position is assigned with the
    BIFROST-specific broadcasting because the monitor is mounted on the detector tank
    and therefore moves with the instrument angle.

    Parameters
    ----------
    monitor:
        Loaded NeXus monitor.
    transform:
        Transformation that determines the monitor position.

    Returns
    -------
    :
        Monitor with geometry coordinates.
    """
    from ess.reduce.nexus import extract_signal_data_array

    da = extract_signal_data_array(monitor)
    unit = transform.value.unit
    position = transform.value * sc.vector([0.0, 0.0, 0.0], unit=unit)
    return EmptyDetector[RunType](_assign_detector_position(da, position))


def assemble_bragg_peak_monitor_data(
    monitor: EmptyDetector[RunType],
    data: NeXusData[ElasticMonitor, RunType],
) -> RawDetector[RunType]:
    """Combine the Bragg peak monitor's geometry with its event or histogram data.

    The monitor's EFU writes either events or, more often, histograms in frame time,
    one for each interval it accumulated (see :func:`histogram_as_events`).

    Assembled as a monitor, not as a detector: ``assemble_detector_data`` groups
    events by ``event_id`` onto a ``detector_number`` grid, and the Bragg peak
    monitor is a single pixel with nothing to group by. Its geometry is therefore
    assigned straight onto the events. The result is the same whether or not the
    events carry an ``event_id`` -- the event group in a file does, a stream may
    not -- because the coordinate is simply left untouched.

    Parameters
    ----------
    monitor:
        Monitor geometry from :func:`get_calibrated_bragg_peak_monitor`.
    data:
        Monitor event data, or histograms with dims ``(time, frame_time)``.

    Returns
    -------
    :
        Events with geometry coordinates.
    """
    from ess.reduce.nexus.workflow import assemble_monitor_data

    if not data.is_binned:
        data = histogram_as_events(data)
    if 'time' in monitor.dims:
        # The monitor is on the detector tank, so a moving tank moves it: its position
        # has a 'time' dimension. Give the events the same, as assemble_detector_data
        # does for the detectors, keeping event_time_zero as an event coord.
        data = data.copy(deep=False)
        data.bins.coords['event_time_zero'] = sc.bins_like(
            data, data.coords['event_time_zero']
        )
        data = (
            data.bins.concat()
            .bin(event_time_zero=monitor.coords['time'].rename(time='event_time_zero'))
            .rename_dims(event_time_zero='time')
        )
        data.coords['time'] = data.coords.pop('event_time_zero')

    return RawDetector[RunType](assemble_monitor_data(monitor, data))


def histogram_as_events(histogram: sc.DataArray) -> sc.DataArray:
    """Monitor histograms in frame time, as weighted events in the form of NXevent_data.

    Each histogram -- one row along ``time``, its counts in ``frame_time`` bins --
    becomes the events of one pulse at its ``time``: one event per bin, at the bin's
    centre, weighted by its counts. Everything downstream then treats it as event data:
    its ``time`` finds its sample and instrument angles, and the bin centres their
    wavelengths, to within the bin width.

    A histogram is assigned whole to the angles at its ``time``, so one accumulated
    while an angle changed is counted at one of them.

    Parameters
    ----------
    histogram:
        Counts with dims ``(time, frame_time)`` and bin-edges in ``frame_time``.

    Returns
    -------
    :
        Binned data with dim ``event_time_zero``, whose events carry
        ``event_time_offset``.
    """
    counts = histogram.transpose(['time', 'frame_time']).data.to(dtype='float64')
    if counts.variances is None:
        counts.variances = counts.values  # Poisson
    n_time, n_bins = counts.shape
    offsets = sc.midpoints(histogram.coords['frame_time'], dim='frame_time')
    events = sc.DataArray(
        counts.flatten(to='event'),
        coords={
            'event_time_offset': sc.broadcast(
                offsets, sizes={'time': n_time, 'frame_time': n_bins}
            )
            .copy()
            .flatten(to='event')
        },
    )
    begin = sc.arange('event_time_zero', 0, n_time * n_bins, n_bins, unit=None)
    return sc.DataArray(
        sc.bins(begin=begin, dim='event', data=events),
        coords={
            'event_time_zero': histogram.coords['time'].rename_dims(
                time='event_time_zero'
            )
        },
    )


def get_calibrated_bragg_peak_detector(
    detector: NeXusComponent[snx.NXdetector, RunType],
    *,
    transform: NeXusTransformation[snx.NXdetector, RunType],
    offset: DetectorPositionOffset[RunType],
) -> EmptyDetector[RunType]:
    """Extract the data array corresponding to a detector's signal field.

    Simulated data contains no Bragg peak monitor, so a bank ('triplet') of the
    regular inelastic detector stands in for it. Real data uses
    :func:`get_calibrated_bragg_peak_monitor` instead.

    Parameters
    ----------
    detector:
        Loaded NeXus detector.
    transform:
        Transformation that determines the detector position.
    offset:
        Offset to add to the detector position.

    Returns
    -------
    :
        Detector with geometry coordinates.
    """
    return get_single_calibrated_detector_bifrost(
        detector, transform=transform, offset=offset
    )


providers = (get_calibrated_bragg_peak_monitor, assemble_bragg_peak_monitor_data)
simulation_providers = (get_calibrated_bragg_peak_detector,)
