# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""
Time-of-flight workflow for unwrapping the time of arrival of the neutron at the
detector.
This workflow is used to convert raw detector data with event_time_zero and
event_time_offset coordinates to data with a time-of-flight coordinate.
"""

from collections.abc import Callable
from dataclasses import asdict
from os import environ

import numpy as np
import scipp as sc
import scippneutron as scn
import scippnexus as snx
from scippneutron._utils import elem_unit

from ..nexus.types import (
    Component,
    EmptyDetector,
    EmptyMonitor,
    GravityVector,
    MonitorType,
    NeutronSourcePosition,
    NeXusName,
    Position,
    RawDetector,
    RawMonitor,
    RunType,
)
from .resample import rebin_strictly_increasing
from .types import (
    DetectorLtotal,
    ErrorLimitedLookupTable,
    FrameUnwrapBackend,
    KeepEventTimeOffset,
    LookupTable,
    LookupTableRelativeErrorThreshold,
    MonitorLtotal,
    PulseStrideOffset,
    WavelengthDetector,
    WavelengthMonitor,
)

_INTERP_CHOICE_ENV_VAR = 'SCIPP_UNWRAP_BACKEND'


def _check_numba() -> tuple[bool, str]:
    global _NUMBA_BACKEND_IS_SAFE
    try:
        return _NUMBA_BACKEND_IS_SAFE
    except NameError:  # First call
        pass

    supported_layers = {'omp', 'tbb'}
    try:
        from numba import get_num_threads, threading_layer

        # Initialize the threading layer now so we can inspect the
        # selected backend and fall back before interpolation.
        get_num_threads()
        if (tl := threading_layer()) in supported_layers:
            _NUMBA_BACKEND_IS_SAFE = (True, '')
        else:
            _NUMBA_BACKEND_IS_SAFE = (
                False,
                f'numba.threading_layer()={tl!r} not supported; {supported_layers=!r}',
            )
    except (ImportError, ValueError) as e:
        _NUMBA_BACKEND_IS_SAFE = (
            False,
            f'error importing or initializing `numba`: {e!r}',
        )
    return _NUMBA_BACKEND_IS_SAFE


def _resolve_unwrap_backend(backend: FrameUnwrapBackend) -> FrameUnwrapBackend:
    if (
        backend == FrameUnwrapBackend.default and _INTERP_CHOICE_ENV_VAR in environ
    ):  # Resolve default by env value
        backend = FrameUnwrapBackend(environ[_INTERP_CHOICE_ENV_VAR].lower())
    # Resolve default by `numba` availability and config
    if backend == FrameUnwrapBackend.default:
        numba, _ = _check_numba()
        return FrameUnwrapBackend.numba if numba else FrameUnwrapBackend.scipy
    return backend


def _get_interpolator_class(backend: FrameUnwrapBackend) -> type:
    match _resolve_unwrap_backend(backend):
        case FrameUnwrapBackend.scipy:
            from .interpolator_scipy import Interpolator

            return Interpolator
        case FrameUnwrapBackend.numba:
            can_use_numba, reason = _check_numba()
            if not can_use_numba:
                raise RuntimeError(
                    "The 'numba' frame-unwrapping backend was requested, but "
                    "Numba is unavailable or did not select a thread-safe "
                    f"threading layer; details: {reason}",
                )

            from .interpolator_numba import Interpolator

            return Interpolator
        case FrameUnwrapBackend.default:
            raise AssertionError('default `FrameUnwrapBackend` resolution failed')
        case unexpected_backend:
            raise ValueError(f'{unexpected_backend=!r}')


class WavelengthInterpolator:
    def __init__(
        self,
        lookup: sc.DataArray,
        distance_unit: str,
        time_unit: str,
        wavelength_unit: str = 'angstrom',
        backend: FrameUnwrapBackend = FrameUnwrapBackend.default,
    ):
        """
        Interpolator object that converts event_time_offset and distances to
        wavelengths.

        Note that interpolating wavelength directly instead of time-of-flight can lead
        to higher interpolation errors. Considering

        .. math::

            \\lambda = \\frac{t - t_0(t, L)}{L}

        while

        .. math::

        t_{of} = t - t_0(t, L)

        and assuming :math:`t_0(t, L)` is an affine function, or slowly varying relative
        to grid density, linear interpolation in :math:`t` and :math:`L` will represent
        :math:`t_{tof}` exactly.

        But linear interpolation does not represent :math:`\\lambda` exactly even if
        :math:`t_0` is slowly varying or affine, so the interpolation error is probably
        larger when we interpolate :math:`\\lambda` rather than when we interpolate
        :math:`t_{of}`.

        For this reason, we internally convert to tof and then back to wavelength
        before returning the result.
        """
        self._distance_unit = distance_unit
        self._time_unit = time_unit
        self._wavelength_unit = wavelength_unit

        time_coord = (
            lookup.coords["event_time_offset"]
            .to(unit=self._time_unit, copy=False)
            .values
        )

        distances = lookup.coords["distance"].to(unit=distance_unit, copy=False)

        self._interpolator = _get_interpolator_class(backend)(
            time_edges=time_coord,
            distance_edges=distances.values,
            values=(
                lookup.data.to(unit=self._wavelength_unit, copy=False) * distances
            ).values,
        )

    def __call__(
        self,
        ltotal: sc.Variable,
        event_time_offset: sc.Variable,
        pulse_period: sc.Variable,
        pulse_index: sc.Variable | None = None,
    ) -> sc.Variable:
        if ltotal.unit != self._distance_unit:
            raise sc.UnitError(
                f"ltotal must have unit: {self._distance_unit}, "
                f"but got unit: {ltotal.unit}."
            )
        if event_time_offset.unit != self._time_unit:
            raise sc.UnitError(
                f"event_time_offset must have unit: {self._time_unit}, "
                f"but got unit: {event_time_offset.unit}."
            )
        out_dims = event_time_offset.dims
        ltotal = ltotal.values
        event_time_offset = event_time_offset.values

        out = self._interpolator(
            times=event_time_offset,
            distances=ltotal,
            pulse_index=pulse_index.values if pulse_index is not None else None,
            pulse_period=pulse_period.value,
        )
        out /= ltotal

        return sc.array(dims=out_dims, values=out, unit=self._wavelength_unit)


def _compute_wavelength_histogram(
    da: sc.DataArray,
    lookup: LookupTable,
    ltotal: sc.Variable,
    backend: FrameUnwrapBackend,
) -> sc.DataArray:
    # In NeXus, 'time_of_flight' is the canonical name in NXmonitor, but in some files,
    # it may be called 'tof' or 'frame_time'.
    possible_names = {"time_of_flight", "tof", "frame_time"}
    key = next(iter(set(da.coords.keys()) & possible_names))
    raw_eto = da.coords[key].to(dtype=float, copy=False)
    eto_unit = raw_eto.unit
    pulse_period = lookup.pulse_period.to(unit=eto_unit)

    # In histogram mode, because there is a wrap around at the end of the pulse, we
    # need to insert a bin edge at that exact location to avoid having the last bin
    # with one finite left edge and a NaN right edge (it becomes NaN as it would be
    # outside the range of the lookup table).
    new_bins = sc.sort(
        sc.concat([raw_eto, sc.scalar(0.0, unit=eto_unit), pulse_period], dim=key),
        key=key,
    )
    # Rebin only handles float64 coords, so we need to convert the coordinate
    # on-the-fly if necessary.
    rebinned = da.assign_coords(
        {key: da.coords[key].to(dtype='float64', copy=False)}
    ).rebin({key: new_bins})
    etos = rebinned.coords[key]

    # Create linear interpolator
    interp = WavelengthInterpolator(
        lookup.array,
        distance_unit=ltotal.unit,
        time_unit=eto_unit,
        backend=backend,
    )

    # Compute wavelengths of the bin edges using the interpolator
    wavs = interp(
        ltotal=ltotal.broadcast(sizes=etos.sizes),
        event_time_offset=etos,
        pulse_period=pulse_period,
    )

    return rebinned.assign_coords(wavelength=wavs).drop_coords(
        list({key} & possible_names)
    )


def _guess_pulse_stride_offset(
    pulse_index: sc.Variable,
    ltotal: sc.Variable,
    event_time_offset: sc.Variable,
    pulse_period: sc.Variable,
    pulse_stride: int,
    interp: WavelengthInterpolator,
) -> int:
    """
    Using the minimum ``event_time_zero`` to calculate a reference time when computing
    the wavelength for the neutron events makes the workflow depend on when the
    first event was recorded. There is no straightforward way to know if we started
    recording at the beginning of a frame, or half-way through a frame, without looking
    at the chopper logs. This can be manually corrected using the pulse_stride_offset
    parameter, but this makes automatic reduction of the data difficult.
    See https://github.com/scipp/essreduce/issues/184.

    Here, we perform a simple guess for the ``pulse_stride_offset`` if it is not
    provided.
    We choose a few random events, compute the wavelength for every possible value
    of pulse_stride_offset, and return the value that yields the least number of NaNs
    in the computed wavelength.

    Parameters
    ----------
    pulse_index:
        Pulse index for every event.
    ltotal:
        Total length of the flight path from the source to the detector for each event.
    event_time_offset:
        Time of arrival of the neutron at the detector for each event.
    pulse_period:
        Period of the source pulses, i.e., time between consecutive pulse starts.
    pulse_stride:
        Stride of used pulses.
    interp:
        Interpolator for the lookup table.
    """
    wavs = {}
    # Choose a few random events for which to compute the wavelength
    inds = np.random.choice(
        len(event_time_offset), min(5000, len(event_time_offset)), replace=False
    )
    pulse_index = sc.array(
        dims=pulse_index.dims,
        values=pulse_index.values[inds],
        unit=pulse_index.unit,
    )
    ltotal = sc.array(dims=ltotal.dims, values=ltotal.values[inds], unit=ltotal.unit)
    etos = sc.array(
        dims=event_time_offset.dims,
        values=event_time_offset.values[inds],
        unit=event_time_offset.unit,
    )
    for i in range(pulse_stride):
        pulse_inds = (pulse_index + i) % pulse_stride
        wavs[i] = interp(
            ltotal=ltotal,
            event_time_offset=etos,
            pulse_index=pulse_inds,
            pulse_period=pulse_period,
        )
    # Find the entry in the list with the least number of nan values
    return sorted(wavs, key=lambda x: sc.isnan(wavs[x]).sum())[0]


def _prepare_wavelength_interpolation_inputs(
    da: sc.DataArray,
    lookup: LookupTable,
    ltotal: sc.Variable,
    pulse_stride_offset: int | None,
    backend: FrameUnwrapBackend,
) -> dict:
    """
    Prepare the inputs required for the wavelength interpolation.
    This function is used when computing the wavelength for event data, and for
    computing the time-of-arrival for event data (as they both require guessing the
    pulse_stride_offset if not provided).

    Parameters
    ----------
    da:
        Data array with event data.
    lookup:
        Lookup table giving wavelength as a function of distance and time of arrival.
    ltotal:
        Total length of the flight path from the source to the detector.
    pulse_stride_offset:
        When pulse-skipping, the offset of the first pulse in the stride. This is
        typically zero but can be a small integer < pulse_stride.
        If None, a guess is made.
    backend:
        Backend used to interpolate the wavelength lookup table.
    """
    etos = da.bins.coords["event_time_offset"].to(dtype=float, copy=False)
    eto_unit = elem_unit(etos)

    # Create linear interpolator
    interp = WavelengthInterpolator(
        lookup.array,
        distance_unit=ltotal.unit,
        time_unit=eto_unit,
        backend=backend,
    )

    # Operate on events (broadcast distances to all events)
    ltotal = sc.bins_like(etos, ltotal).bins.constituents["data"]
    etos = etos.bins.constituents["data"]

    pulse_index = None
    pulse_period = lookup.pulse_period.to(unit=eto_unit)
    pulse_stride = lookup.pulse_stride

    if pulse_stride > 1:
        # Compute a pulse index for every event: it is the index of the pulse within a
        # frame period. The index ranges from zero to pulse_stride - 1.
        etz_unit = 'ns'
        etz = (
            da.bins.coords["event_time_zero"]
            .bins.constituents["data"]
            .to(unit=etz_unit, copy=False)
        )
        pulse_period_ns = pulse_period.to(unit=etz_unit, dtype=int)
        frame_period = pulse_period_ns * pulse_stride
        # Define a common reference time using epoch as a base, but making sure that it
        # is aligned with the pulse_period and the frame_period.
        # We need to use a global reference time instead of simply taking the minimum
        # event_time_zero because the events may arrive in chunks, and the first event
        # may not be the first event of the first pulse for all chunks. This would lead
        # to inconsistent pulse indices.
        epoch = sc.datetime(0, unit=etz_unit)
        diff_to_epoch = (etz.min() - epoch) % pulse_period_ns
        # Here we offset the reference by half a pulse period to avoid errors from
        # fluctuations in the event_time_zeros in the data. They are triggered by the
        # neutron source, and may not always be exactly separated by the pulse period.
        # While fluctuations will exist, they will be small, and offsetting the times
        # by half a pulse period is a simple enough fix.
        reference = epoch + diff_to_epoch - (pulse_period_ns // 2)
        # Use in-place operations to avoid large allocations
        pulse_index = etz - reference
        pulse_index %= frame_period
        pulse_index //= pulse_period_ns

        # Apply the pulse_stride_offset
        if pulse_stride_offset is None:
            pulse_stride_offset = _guess_pulse_stride_offset(
                pulse_index=pulse_index,
                ltotal=ltotal,
                event_time_offset=etos,
                pulse_period=pulse_period,
                pulse_stride=pulse_stride,
                interp=interp,
            )
        pulse_index += pulse_stride_offset
        pulse_index %= pulse_stride

    return {
        "eto": etos,
        "pulse_index": pulse_index,
        "pulse_period": pulse_period,
        "interp": interp,
        "ltotal": ltotal,
    }


def _compute_wavelength_events(
    da: sc.DataArray,
    lookup: LookupTable,
    ltotal: sc.Variable,
    pulse_stride_offset: int | None,
    backend: FrameUnwrapBackend,
    keep_event_time_offset: bool,
) -> sc.DataArray:
    inputs = _prepare_wavelength_interpolation_inputs(
        da=da,
        lookup=lookup,
        ltotal=ltotal,
        pulse_stride_offset=pulse_stride_offset,
        backend=backend,
    )

    # Compute wavelength for all neutrons using the interpolator
    wavs = inputs["interp"](
        ltotal=inputs["ltotal"],
        event_time_offset=inputs["eto"],
        pulse_index=inputs["pulse_index"],
        pulse_period=inputs["pulse_period"],
    )

    parts = da.bins.constituents
    parts["data"] = wavs
    out = da.bins.assign_coords(wavelength=sc.bins(**parts, validate_indices=False))
    if not keep_event_time_offset:
        out = out.bins.drop_coords("event_time_offset")

    # The result may still have an 'event_time_zero' dimension (in the case of an
    # event monitor where events were not grouped by pixel).
    if "event_time_zero" in out.dims:
        if ("event_time_zero" in out.coords) and (
            "event_time_zero" not in out.bins.coords
        ):
            out.bins.coords["event_time_zero"] = sc.bins_like(
                out, out.coords["event_time_zero"]
            )
        out = out.bins.concat("event_time_zero")
    return out


def detector_ltotal_from_straight_line_approximation(
    detector: EmptyDetector[RunType],
    source_position: NeutronSourcePosition[RunType],
    sample_position: Position[snx.NXsample, RunType],
    gravity: GravityVector,
) -> DetectorLtotal[RunType]:
    """Compute Ltotal for the detector pixels.

    This is a naive straight-line approximation to Ltotal based on basic component
    positions.
    It is the default :class:`DetectorLtotal` for elastic scattering, where the
    neutron speed is the same on both sides of the sample. Workflows for which the
    lookup table is evaluated at a different distance (e.g., indirect geometry
    spectrometers) must provide their own :class:`DetectorLtotal`.

    Parameters
    ----------
    detector:
        Data array with detector positions.
    source_position:
        Position of the neutron source.
    sample_position:
        Position of the sample.
    gravity:
        Gravity vector.
    """
    # TODO: scatter=True should not be hard-coded here
    graph = {
        **scn.conversion.graph.beamline.beamline(scatter=True),
        'source_position': lambda: source_position,
        'sample_position': lambda: sample_position,
        'gravity': lambda: gravity,
    }
    return DetectorLtotal[RunType](
        detector.transform_coords(
            "Ltotal", graph=graph, keep_intermediate=False
        ).coords["Ltotal"]
    )


def monitor_ltotal_from_straight_line_approximation(
    monitor_beamline: EmptyMonitor[RunType, MonitorType],
    source_position: NeutronSourcePosition[RunType],
) -> MonitorLtotal[RunType, MonitorType]:
    """
    Compute Ltotal for the monitor.
    This is a naive straight-line approximation to Ltotal based on basic component
    positions.

    Parameters
    ----------
    monitor_beamline:
        Beamline data for the monitor that contains the positions necessary to compute
        the straight-line approximation to Ltotal (source and monitor positions).
    """
    graph = {
        **scn.conversion.graph.beamline.beamline(scatter=False),
        'source_position': lambda: source_position,
    }
    return MonitorLtotal[RunType, MonitorType](
        monitor_beamline.transform_coords(
            "Ltotal", graph=graph, keep_intermediate=False
        ).coords["Ltotal"]
    )


def mask_large_uncertainty_in_lut(
    table: LookupTable[RunType, Component],
    error_threshold: LookupTableRelativeErrorThreshold,
    component_name: NeXusName[Component],
) -> ErrorLimitedLookupTable[RunType, Component]:
    """
    Mask regions in the lookup table with large uncertainty using NaNs.

    Parameters
    ----------
    table:
        Lookup table with time-of-flight as a function of distance and time-of-arrival.
    error_threshold:
        Threshold for the relative standard deviation (coefficient of variation) of the
        projected time-of-flight above which values are masked.
    component_name:
        Name of the component for which to apply the error threshold. This is used to
        get the correct error threshold from the dictionary of error thresholds.
    """
    da = table.array
    relative_error = sc.stddevs(da.data) / sc.values(da.data)
    mask = relative_error > sc.scalar(error_threshold[component_name])
    return ErrorLimitedLookupTable[RunType, Component](
        **{
            **asdict(table),
            "array": sc.where(mask, sc.scalar(np.nan, unit=da.unit), da),
        }
    )


def _compute_wavelength_data(
    da: sc.DataArray,
    lookup: ErrorLimitedLookupTable[RunType, Component],
    ltotal: sc.Variable,
    pulse_stride_offset: int,
    backend: FrameUnwrapBackend,
    keep_event_time_offset: bool,
) -> sc.DataArray:
    if not da.is_binned:
        data = _compute_wavelength_histogram(
            da=da, lookup=lookup, ltotal=ltotal, backend=backend
        )
        out = rebin_strictly_increasing(data, dim='wavelength')
    else:
        out = _compute_wavelength_events(
            da=da,
            lookup=lookup,
            ltotal=ltotal,
            pulse_stride_offset=pulse_stride_offset,
            backend=backend,
            keep_event_time_offset=keep_event_time_offset,
        )
    return out.assign_coords(Ltotal=ltotal)


def detector_wavelength_data(
    detector_data: RawDetector[RunType],
    lookup: ErrorLimitedLookupTable[RunType, snx.NXdetector],
    ltotal: DetectorLtotal[RunType],
    pulse_stride_offset: PulseStrideOffset,
    keep_event_time_offset: KeepEventTimeOffset,
    backend: FrameUnwrapBackend = FrameUnwrapBackend.default,
) -> WavelengthDetector[RunType]:
    """
    Convert the time-of-arrival (event_time_offset) data to wavelength data using a
    lookup table.
    The output data will have two new coordinates: wavelength and Ltotal.

    Parameters
    ----------
    da:
        Raw detector data loaded from a NeXus file, e.g., NXdetector containing
        NXevent_data.
    lookup:
        Lookup table giving wavelength as a function of distance and time of
        arrival.
    ltotal:
        Total length of the flight path from the source to the detector.
    pulse_stride_offset:
        When pulse-skipping, the offset of the first pulse in the stride. This is
        typically zero but can be a small integer < pulse_stride.
    keep_event_time_offset:
        Whether to keep the event_time_offset coordinate after converting to
        wavelength.
    backend:
        Backend used to interpolate the wavelength lookup table.
    """
    return WavelengthDetector[RunType](
        _compute_wavelength_data(
            da=detector_data,
            lookup=lookup,
            ltotal=ltotal,
            pulse_stride_offset=pulse_stride_offset,
            backend=backend,
            keep_event_time_offset=keep_event_time_offset,
        )
    )


def monitor_wavelength_data(
    monitor_data: RawMonitor[RunType, MonitorType],
    lookup: ErrorLimitedLookupTable[RunType, MonitorType],
    ltotal: MonitorLtotal[RunType, MonitorType],
    pulse_stride_offset: PulseStrideOffset,
    keep_event_time_offset: KeepEventTimeOffset,
    backend: FrameUnwrapBackend = FrameUnwrapBackend.default,
) -> WavelengthMonitor[RunType, MonitorType]:
    """
    Convert the time-of-arrival (event_time_offset) data to wavelength data using a
    lookup table.
    The output data will have two new coordinates: wavelength and Ltotal.

    Parameters
    ----------
    da:
        Raw monitor data loaded from a NeXus file, e.g., NXmonitor containing
        NXevent_data.
    lookup:
        Lookup table giving wavelength as a function of distance and time of
        arrival.
    ltotal:
        Total length of the flight path from the source to the monitor.
    pulse_stride_offset:
        When pulse-skipping, the offset of the first pulse in the stride. This is
        typically zero but can be a small integer < pulse_stride.
    keep_event_time_offset:
        Whether to keep the event_time_offset coordinate after converting to
        wavelength.
    backend:
        Backend used to interpolate the wavelength lookup table.
    """
    return WavelengthMonitor[RunType, MonitorType](
        _compute_wavelength_data(
            da=monitor_data,
            lookup=lookup,
            ltotal=ltotal,
            pulse_stride_offset=pulse_stride_offset,
            backend=backend,
            keep_event_time_offset=keep_event_time_offset,
        )
    )


def providers() -> tuple[Callable]:
    """
    Providers of the time-of-flight workflow.
    """
    return (
        detector_ltotal_from_straight_line_approximation,
        monitor_ltotal_from_straight_line_approximation,
        detector_wavelength_data,
        monitor_wavelength_data,
        mask_large_uncertainty_in_lut,
    )
