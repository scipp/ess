# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024 Scipp contributors (https://github.com/scipp)

"""Workflow and workflow components for interacting with NeXus files."""

import dataclasses
import warnings
from collections.abc import Iterable
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any, Never, TypeVar

import numpy as np
import sciline
import sciline.typing
import scipp as sc
import scippnexus as snx
from scipp.constants import g
from scipp.core import label_based_index_to_positional_index
from scippneutron.chopper import DiskChopper, extract_chopper_from_nexus
from scippneutron.metadata import RadiationProbe, SourceType

from . import _nexus_loader as nexus
from ._source_pulses import (
    derive_source_pulse_pattern,
    merge_ticks_to_source_pulses,
)
from .types import (
    COMPONENT_CONSTRAINTS,
    Beamline,
    ChopperTiming,
    Component,
    DetectorBankSizes,
    DetectorPixelPositions,
    DetectorPositionOffset,
    DiskChoppers,
    DynamicPosition,
    EmptyDetector,
    EmptyMonitor,
    Filename,
    GravityVector,
    LoadedNeXusData,
    Measurement,
    MonitorPositionOffset,
    MonitorType,
    NeutronSourcePosition,
    NeXusClass,
    NeXusComponent,
    NeXusComponentLocationSpec,
    NeXusData,
    NeXusDataLocationSpec,
    NeXusFileSpec,
    NeXusMultiComponent,
    NeXusMultiComponentLocationSpec,
    NeXusMultiData,
    NeXusMultiDataLocationSpec,
    NeXusMultiNames,
    NeXusMultiTransformation,
    NeXusMultiTransformationChain,
    NeXusName,
    NeXusTransformation,
    NeXusTransformationChain,
    Position,
    PreopenNeXusFile,
    ProtonCharge,
    RawChoppers,
    RawDetector,
    RawMonitor,
    RunType,
    Source,
    SourcePulsePattern,
    TimeInterval,
    TransformationOverrides,
    TransformationTimeFilter,
    UniqueComponent,
)

origin = sc.vector([0, 0, 0], unit="m")
"""The origin, used as default sample position."""
no_offset = sc.vector([0, 0, 0], unit="m")
"""Offset that does not change the position."""


def file_path_to_file_spec(
    filename: Filename[RunType], preopen: PreopenNeXusFile
) -> NeXusFileSpec[RunType]:
    return NeXusFileSpec[RunType](
        nexus.open_nexus_file(filename, definitions=definitions)
        if preopen
        else filename
    )


def no_monitor_position_offset() -> MonitorPositionOffset[RunType, MonitorType]:
    return MonitorPositionOffset[RunType, MonitorType](no_offset)


def no_detector_position_offset() -> DetectorPositionOffset[RunType]:
    return DetectorPositionOffset[RunType](no_offset)


def full_time_interval() -> TimeInterval[RunType]:
    """Select all neutron pulses in the data."""
    return TimeInterval[RunType](slice(None, None))


def gravity_vector_neg_y() -> GravityVector:
    """
    Gravity vector for default instrument coordinate system where y is up.
    """
    return GravityVector(sc.vector(value=[0, -1, 0]) * g)


def component_spec_by_name(
    filename: NeXusFileSpec[RunType], name: NeXusName[Component]
) -> NeXusComponentLocationSpec[Component, RunType]:
    """
    Create a location spec for a component group in a NeXus file.

    Parameters
    ----------
    filename:
        NeXus file to use for the location spec.
    name:
        Name of the component group.
    """
    return NeXusComponentLocationSpec[Component, RunType](
        filename=filename.value, component_name=name
    )


def multi_component_spec(
    filename: NeXusFileSpec[RunType],
    names: NeXusMultiNames[Component],
) -> NeXusMultiComponentLocationSpec[Component, RunType]:
    """Create a location spec for multiple components of a class in a NeXus file."""
    if not isinstance(names, NeXusMultiNames):
        # E.g., when the user sets {NeXusMultiNames[Component]: ['a', 'b']}
        names = NeXusMultiNames[Component](names)
    return NeXusMultiComponentLocationSpec[Component, RunType](
        filename=filename.value, location_names=tuple(names) if names.has_data else None
    )


def unique_component_spec(
    filename: NeXusFileSpec[RunType],
) -> NeXusComponentLocationSpec[UniqueComponent, RunType]:
    """
    Create a location spec for a unique component group in a NeXus file.

    Parameters
    ----------
    filename:
        NeXus file to use for the location spec.
    """
    return NeXusComponentLocationSpec[UniqueComponent, RunType](filename=filename.value)


def data_by_name(
    filename: NeXusFileSpec[RunType],
    name: NeXusName[Component],
    selection: TimeInterval[RunType],
) -> NeXusDataLocationSpec[Component, RunType]:
    """
    Create a location spec for monitor or detector data in a NeXus file.

    Parameters
    ----------
    filename:
        NeXus file to use for the location spec.
    name:
        Name of the monitor or detector group.
    selection:
        Time range (start and stop as a Python slice object).
    """
    return NeXusDataLocationSpec[Component, RunType](
        filename=filename.value, component_name=name, selection=selection.value
    )


def multi_data_spec(
    filename: NeXusFileSpec[RunType],
    names: NeXusMultiNames[Component],
) -> NeXusMultiDataLocationSpec[Component, RunType]:
    """Create a location spec for data of multiple class instances in a NeXus file."""
    if not isinstance(names, NeXusMultiNames):
        # E.g., when the user sets {NeXusMultiNames[Component]: ['a', 'b']}
        names = NeXusMultiNames[Component](names)
    return NeXusMultiDataLocationSpec[Component, RunType](
        filename=filename.value, location_names=tuple(names) if names.has_data else None
    )


def load_nexus_sample(
    location: NeXusComponentLocationSpec[snx.NXsample, RunType],
) -> NeXusComponent[snx.NXsample, RunType]:
    """
    Load a NeXus sample group from a file.

    If there is no sample group in the file, an empty group is returned. This should
    not happen, but handling it gracefully makes testing and working with
    pre-production files easier. There should be little harm in returning an empty
    group. Subsequent extract of the sample position will then default to the origin.

    Parameters
    ----------
    location:
        Location spec for the sample group.
    """
    try:
        dg = nexus.load_component(location, nx_class=snx.NXsample)
    except ValueError:
        dg = sc.DataGroup()
    if 'depends_on' not in dg:
        dg['depends_on'] = snx.TransformationChain(parent='', value='.')
    return NeXusComponent[snx.NXsample, RunType](dg)


def nx_class_for_monitor() -> NeXusClass[MonitorType]:
    return NeXusClass[MonitorType](snx.NXmonitor)


def nx_class_for_detector() -> NeXusClass[snx.NXdetector]:
    return NeXusClass[snx.NXdetector](snx.NXdetector)


def nx_class_for_moderator() -> NeXusClass[snx.NXmoderator]:
    return NeXusClass[snx.NXmoderator](snx.NXmoderator)


def nx_class_for_source() -> NeXusClass[snx.NXsource]:
    return NeXusClass[snx.NXsource](snx.NXsource)


def nx_class_for_sample() -> NeXusClass[snx.NXsample]:
    return NeXusClass[snx.NXsample](snx.NXsample)


def nx_class_for_disk_chopper() -> NeXusClass[snx.NXdisk_chopper]:
    return NeXusClass[snx.NXdisk_chopper](snx.NXdisk_chopper)


def nx_class_for_crystal() -> NeXusClass[snx.NXcrystal]:
    return NeXusClass[snx.NXcrystal](snx.NXcrystal)


def load_nexus_component(
    location: NeXusComponentLocationSpec[Component, RunType],
    nx_class: NeXusClass[Component],
) -> NeXusComponent[Component, RunType]:
    """
    Load a NeXus component group from a file.

    When loading a detector or monitor, event data is replaced by placeholders.

    As the event data can be large and is not needed at this stage, it is replaced by
    a placeholder. A placeholder is used to allow for returning a scipp.DataArray, which
    is what most downstream code will expect.
    Currently the placeholder is the detector number (for detectors) or a size-0 array
    (for monitors), but this may change in the future.

    The returned object is a scipp.DataGroup, as it may contain additional information
    about the detector that cannot be represented as a single scipp.DataArray. Most
    downstream code will only be interested in the contained scipp.DataArray so this
    needs to be extracted. However, other processing steps may require the additional
    information, so it is kept in the DataGroup.

    Parameters
    ----------
    location:
        Location spec for the source group.
    nx_class:
        NX_class to identify the component.
    """
    return NeXusComponent[Component, RunType](
        nexus.load_component(location, nx_class=nx_class, definitions=definitions)
    )


def load_multi_nexus_components(
    location: NeXusMultiComponentLocationSpec[Component, RunType],
    nx_class: NeXusClass[Component],
) -> NeXusMultiComponent[Component, RunType]:
    """
    Load all NeXus components of one class from one entry a file.

    This is equivalent to calling :func:`load_nexus_component` for every component.

    Parameters
    ----------
    location:
        Location spec for the source group.
    nx_class:
        NX_class to identify the components.
    """
    return NeXusMultiComponent[Component, RunType](
        nexus.load_multi_components(
            location, nx_class=nx_class, definitions=definitions
        )
    )


def load_nexus_data(
    location: NeXusDataLocationSpec[Component, RunType],
) -> LoadedNeXusData[Component, RunType]:
    """
    Load event or histogram data from a NeXus detector group.

    Parameters
    ----------
    location:
        Location spec for the detector group.
    """
    return LoadedNeXusData[Component, RunType](
        nexus.load_data(
            file_path=location.filename,
            entry_name=location.entry_name,
            selection=location.selection,
            component_name=location.component_name,
            definitions=definitions,
        )
    )


def merge_nexus_data_ticks_to_source_pulses(
    data: LoadedNeXusData[Component, RunType],
    pattern: SourcePulsePattern[RunType],
) -> NeXusData[Component, RunType]:
    """
    Merge the 14 Hz ticks of event data to source pulses.

    See :func:`ess.reduce.nexus.merge_ticks_to_source_pulses`.

    Histogram data and data of a source with a pulse on every tick are returned
    unchanged.

    Parameters
    ----------
    data:
        Event or histogram data as loaded from the file.
    pattern:
        Which 14 Hz ticks carry a source pulse.
    """
    if pattern.ticks_per_pulse == 1 or not data.is_binned:
        return NeXusData[Component, RunType](data)
    return NeXusData[Component, RunType](merge_ticks_to_source_pulses(data, pattern))


SOURCE_PULSE_LOG = 'ni_acq_start_event_counter'
"""NXlog in the NXsource of the timing PV ``TD-M:Ctrl-EVR-1:EvtNiAcqStCnt-I``.

It counts the beam pulses sent to the target, see
:func:`ess.reduce.nexus.derive_source_pulse_pattern`.
"""

SOURCE_PULSE_LOG_SPACINGS = 1000
"""Number of spacings of :data:`SOURCE_PULSE_LOG` read to derive the pattern.

The first ``SOURCE_PULSE_LOG_SPACINGS + 1`` entries of the log are read.
"""


def load_source_pulse_pattern(
    location: NeXusComponentLocationSpec[snx.NXsource, RunType],
) -> SourcePulsePattern[RunType]:
    """
    Derive the source pulse pattern from the accelerator timing log of the source.

    Reads only the timestamps of the first entries of :data:`SOURCE_PULSE_LOG`
    and derives the pattern with :func:`ess.reduce.nexus.derive_source_pulse_pattern`.
    Entries from before the ``start_time`` of the NXentry are ignored: the file
    writer stores the value cached from before the run, and its timestamp need not
    be that of a beam pulse.

    The result is a pattern with a source pulse on every tick if

    - the log is missing or has too few entries, e.g., in older files, or in files
      recorded without beam on target, or
    - the timestamps contradict any pattern. This also warns, since the source may
      have run at a reduced rate. Set :class:`SourcePulsePattern` explicitly then.

    Parameters
    ----------
    location:
        Location spec for the source group.
    """
    try:
        with nexus.open_component_group(location, nx_class=snx.NXsource) as source:
            times = source[SOURCE_PULSE_LOG]['time'][: SOURCE_PULSE_LOG_SPACINGS + 1]
            start_time = source.parent.parent.get('start_time')
            start_time = None if start_time is None else start_time[()]
    except (KeyError, ValueError):
        return SourcePulsePattern[RunType]()
    times_ns = times.to(unit='ns').values.astype(np.int64)
    if start_time is not None:
        times_ns = times_ns[times_ns >= _datetime_ns(start_time)]
    estimate = derive_source_pulse_pattern(times_ns)
    if estimate.evidence.is_contradictory:
        warnings.warn(
            f"The timestamps of the NXlog '{SOURCE_PULSE_LOG}' of the NXsource give "
            f"no clear source pulse pattern ({estimate.evidence}). Assuming a source "
            "pulse on every 14 Hz tick. If the source ran at a reduced rate, set "
            "SourcePulsePattern explicitly.",
            stacklevel=2,
        )
    return estimate.pattern


def _datetime_ns(iso: str) -> int:
    """Nanoseconds since the epoch of an ISO 8601 date and time, UTC if no zone."""
    time = datetime.fromisoformat(iso)
    if time.tzinfo is None:
        time = time.replace(tzinfo=UTC)
    utc = time.astimezone(UTC).replace(tzinfo=None)
    return int(np.datetime64(utc, 'ns').astype(np.int64))


def load_multi_nexus_data(
    location: NeXusMultiDataLocationSpec[Component, RunType],
    nx_class: NeXusClass[Component],
) -> NeXusMultiData[Component, RunType]:
    """Load data from multiple components of a given class."""
    return NeXusMultiData[Component, RunType](
        nexus.load_multi_data(
            file_path=location.filename,
            selection=location.selection,
            nx_class=nx_class,
            names=location.location_names,
            entry_name=location.entry_name,
            definitions=definitions,
        )
    )


def _check_overrides_in_chains(
    overrides: TransformationOverrides[Component, RunType],
    chains: Iterable[snx.TransformationChain],
) -> None:
    """Raise if an override does not apply to any of the chains, e.g., due to a typo."""
    available = {path for chain in chains for path in chain.transformations}
    if missing := overrides.keys() - available:
        raise KeyError(
            f"Transformation overrides {sorted(missing)} not found in any chain. "
            f"Available entries: {sorted(available)}"
        )


def _apply_overrides(
    chain: snx.TransformationChain,
    overrides: TransformationOverrides[Component, RunType],
) -> snx.TransformationChain:
    # The chain belongs to a component, which may be a cached node of the pipeline.
    chain = deepcopy(chain)
    for path, transformation in chain.transformations.items():
        if path in overrides:
            transformation.value = overrides[path]
    return chain


def get_transformation_chain(
    component: NeXusComponent[Component, RunType],
    overrides: TransformationOverrides[Component, RunType],
) -> NeXusTransformationChain[Component, RunType]:
    """
    Extract the transformation chain from a NeXus component group.

    Parameters
    ----------
    component:
        NeXus component group.
    overrides:
        Values to use in place of entries of the chain.
        Raises :class:`KeyError` if the chain does not contain one of the entries.
    """
    chain = component['depends_on']
    _check_overrides_in_chains(overrides, [chain])
    return NeXusTransformationChain[Component, RunType](
        _apply_overrides(chain, overrides)
    )


def get_multi_transformation_chain(
    components: NeXusMultiComponent[Component, RunType],
    overrides: TransformationOverrides[Component, RunType],
) -> NeXusMultiTransformationChain[Component, RunType]:
    """
    Extract the transformation chain from a NeXus component group.

    Parameters
    ----------
    components:
        Loaded NeXus components.
    overrides:
        Values to use in place of entries of the chains.
        Each entry only applies to the chains that contain it.
        Raises :class:`KeyError` if none of the chains contain one of the entries.
    """
    chains = components.apply(lambda component: component['depends_on'])
    _check_overrides_in_chains(overrides, chains.values())
    return NeXusMultiTransformationChain[Component, RunType](
        chains.apply(lambda chain: _apply_overrides(chain, overrides))
    )


def reject_time_dependent_transform(
    transform: sc.DataArray,
) -> Never:
    """Raise a value error to forbid time-dependent transformations by default."""
    raise ValueError(
        f"Transform is time-dependent: {transform}, but no filter is provided."
    )


def _extract_interval_from_time_dependent_log(
    log: sc.DataArray, interval: TimeInterval[RunType]
):
    """
    Extract a time interval from a time-dependent log.
    """
    start = interval.value.start
    stop = interval.value.stop
    if isinstance(start, sc.Variable) or isinstance(stop, sc.Variable):
        # NXlog entries are generally interpreted as the previous value being valid
        # until the next entry. We therefore need to select the previous value, and
        # any index after the last entry refers to the last entry, i.e., there is no
        # "end" time in the files. We add a dummy end so we can use Scipp's label-
        # based indexing for histogram data.
        time = log.coords['time']
        # Add 1000 days as a dummy end time. This is hopefully long enough to cover
        # all reasonable use cases.
        delta = sc.scalar(24_000, unit='hours', dtype='int64').to(unit=time.unit)
        time = sc.concat([time, time[-1] + delta], 'time')
        idx = label_based_index_to_positional_index(
            sizes=log.sizes, coord=time, index=interval.value
        )
        return log[idx]
    else:
        return log['time', interval.value]


def _apply_time_filter(
    transform: sc.DataArray,
    user_filter: TransformationTimeFilter[Component, RunType],
) -> sc.Variable | sc.DataArray:
    if transform.ndim == 0 or transform.sizes == {'time': 1}:
        return transform.data.squeeze()
    filtered = user_filter(transform)
    if isinstance(filtered, sc.DataArray) and (not filtered.dims):
        # If the filter returns a 0-dim DataArray, we can safely extract the value.
        # This is a common case when the filter selects a single time point.
        filtered = filtered.data
    return filtered


def to_transformation(
    chain: NeXusTransformationChain[Component, RunType],
    interval: TimeInterval[RunType],
    time_filter: TransformationTimeFilter[
        Component, RunType
    ] = reject_time_dependent_transform,
) -> NeXusTransformation[Component, RunType]:
    """
    Convert a transformation chain into a single transformation matrix.

    If one or more transformations in the chain are time-dependent, the time interval
    is used to select a specific time point. If the interval is not a single time point,
    ``time_filter`` is applied to the transformation. By default, this will raise an
    exception. Provide a different filter to customize how time-dependence is handled.

    Parameters
    ----------
    chain:
        Transformation chain.
    interval:
        Time interval to select from the transformation chain.
    time_filter:
        Callable to apply to time-dependent transformations.
        Defaults to raising a :class:`ValueError`.
    """

    chain = deepcopy(chain)
    for t in chain.transformations.values():
        if t.sizes == {} or not isinstance(t.value, sc.DataArray):
            continue
        t.value = _apply_time_filter(
            _extract_interval_from_time_dependent_log(t.value, interval), time_filter
        )

    return NeXusTransformation[Component, RunType].from_chain(chain)


def to_multi_transformation(
    chains: NeXusMultiTransformationChain[Component, RunType],
    interval: TimeInterval[RunType],
    time_filter: TransformationTimeFilter[
        Component, RunType
    ] = reject_time_dependent_transform,
) -> NeXusMultiTransformation[Component, RunType]:
    """Convert each transformation chain into a single transformation matrix.

    If one or more transformations in the chain are time-dependent, the time interval
    is used to select a specific time point. If the interval is not a single time point,
    ``time_filter`` is applied to the transformation. By default, this will raise an
    exception. Provide a different filter to customize how time-dependence is handled.

    Parameters
    ----------
    chains:
        Transformation chains.
    interval:
        Time interval to select from the transformation chain.
    time_filter:
        Callable to apply to time-dependent transformations.
        Defaults to raising a :class:`ValueError`.
    """
    return NeXusMultiTransformation[Component, RunType](
        chains.apply(lambda chain: to_transformation(chain, interval, time_filter))
    )


def compute_position(
    transformation: NeXusTransformation[Component, RunType],
) -> Position[Component, RunType]:
    """Compute the position of a component from a transformation matrix."""
    if isinstance(transformation.value, sc.DataArray):
        raise ValueError(
            "Attempted to compute a static position from a time-dependent "
            "transformation. Either provide a time interval parameter or "
            "time filter."
        )
    return Position[Component, RunType](transformation.value * origin)


def compute_dynamic_position(
    transformation: NeXusTransformation[Component, RunType],
) -> DynamicPosition[Component, RunType]:
    """Compute the position of a component from a transformation matrix."""
    return DynamicPosition[Component, RunType](transformation.value * origin)


def compute_neutron_source_position(
    transformation: NeXusTransformation[snx.NXmoderator, RunType],
) -> NeutronSourcePosition[RunType]:
    """Compute the neutron source position from the NXmoderator."""
    return compute_position(transformation)


def deny_source_position() -> Position[snx.NXsource, RunType]:
    """Refuse to provide a source position.

    This is a safety mechanism because it is easy to accidentally request
    Position[NXsource] and get correct looking, but possibly slightly incorrect data.
    """
    raise RuntimeError(
        "Denied access to Position[NXsource]\n"
        "The workflow requested Position[scippnexus.NXsource, ...] which is almost "
        "certainly an error. The source position in ESS NeXus files does not reliably "
        "represent the place that neutron originate from. Instead, NXsource describes "
        "neutron production (accelerator, target, etc.).\n\n"
        "Use NeutronSourcePosition[RunType] or equivalently "
        "Position[scippnexus.NXmoderator, RunType]. If this does not work for you, "
        "insert your provider to override the one that produced this error."
    )


def compute_detector_pixel_positions(
    detector: NeXusComponent[snx.NXdetector, RunType],
    *,
    transform: NeXusTransformation[snx.NXdetector, RunType],
    # Strictly speaking we could apply an offset by modifying the transformation chain,
    # using a more generic implementation. However, this may in general require
    # extending the chain and it is currently not clear if that is desirable. As far as
    # I am aware the offset is currently mainly used for handling files from other
    # facilities and it is not clear if it is needed for ESS data and should be kept at
    # all.
    offset: DetectorPositionOffset[RunType],
    bank_sizes: DetectorBankSizes,
) -> DetectorPixelPositions[RunType]:
    """
    Compute the positions of the detector pixels from ``transform`` and ``offset``.

    The positions have the logical detector shape, i.e., the same dims as
    :class:`EmptyDetector`.

    Parameters
    ----------
    detector:
        NeXus detector group.
    transform:
        Transformation matrix for the detector.
    offset:
        Offset to add to the detector position.
    bank_sizes:
        Dictionary of detector bank sizes.
    """
    da = nexus.extract_signal_data_array(detector)
    if (
        sizes := (bank_sizes or {}).get(detector.get('nexus_component_name'))
    ) is not None:
        da = da.fold(dim="detector_number", sizes=sizes)
    position = nexus.compute_detector_position(da, transform=transform, offset=offset)
    if isinstance(position, sc.DataArray):  # time-dependent transform
        raise ValueError(
            "Time-dependent positions are not supported by default. Either select a "
            "time interval or override `compute_detector_pixel_positions`."
        )
    return DetectorPixelPositions[RunType](position)


def get_calibrated_detector(
    detector: NeXusComponent[snx.NXdetector, RunType],
    *,
    positions: DetectorPixelPositions[RunType],
) -> EmptyDetector[RunType]:
    """
    Extract the data array corresponding to a detector's signal field.

    The data array is reshaped to the logical detector shape, i.e., the shape of
    ``positions``, by folding the data array along the detector_number dimension.

    Parameters
    ----------
    detector:
        NeXus detector group.
    positions:
        Pixel positions, assigned as the 'position' coordinate.
    """
    da = nexus.extract_signal_data_array(detector)
    if da.sizes != positions.sizes:
        da = da.fold(dim='detector_number', sizes=positions.sizes)
    return EmptyDetector[RunType](da.assign_coords(position=positions))


def assemble_detector_data(
    detector: EmptyDetector[RunType],
    neutron_data: NeXusData[snx.NXdetector, RunType],
) -> RawDetector[RunType]:
    """
    Assemble a detector data array with event data.

    Also adds variances to the event data if they are missing.

    Parameters
    ----------
    detector:
        Calibrated detector data array.
    neutron_data:
        Neutron data array (events or histogram).
    """
    detector_coords = dict(detector.coords)
    if neutron_data.is_binned:
        neutron_data = nexus.group_event_data(
            event_data=neutron_data, detector_number=detector.coords['detector_number']
        )
        if 'time' in detector.dims:
            # Give the neutron data a 'time' dimension matching the times in the
            # detector data. Preserve the `event_time_zero` event coord.
            # This is needed to add time-dependent detector coords and masks below.
            neutron_data = neutron_data.bin(
                event_time_zero=detector_coords['time'].rename(time='event_time_zero')
            ).rename_dims(event_time_zero='time')
            neutron_data.coords['time'] = neutron_data.coords.pop('event_time_zero')
    else:
        position = detector_coords.get('position')
        if position is not None and 'time' in position.dims:
            raise NotImplementedError(
                "Time-dependent positions are not yet supported for histogram data."
            )

    return RawDetector[RunType](
        _add_variances(neutron_data)
        .assign_coords(detector_coords)
        .assign_masks(detector.masks)
    )


def get_calibrated_monitor(
    monitor: NeXusComponent[MonitorType, RunType],
    transform: NeXusTransformation[MonitorType, RunType],
    offset: MonitorPositionOffset[RunType, MonitorType],
) -> EmptyMonitor[RunType, MonitorType]:
    """
    Extract the data array corresponding to a monitor's signal field.

    The returned data array includes coords pertaining directly to the
    signal values array, but not additional information about the monitor.

    Parameters
    ----------
    monitor:
        NeXus monitor group.
    transform:
        Transformation matrix for the monitor.
    offset:
        Offset to add to the monitor position.
    """
    transform_unit = transform.value.unit
    if transform_unit == sc.units.dimensionless:
        # No translation in the chain: an identity for depends_on='.' or a pure
        # rotation, so use the offset's unit. This cannot mask a translation with a
        # bad unit, since resolving the chain into `transform` already fails for that.
        transform_unit = offset.unit
    return EmptyMonitor[RunType, MonitorType](
        nexus.extract_signal_data_array(monitor).assign_coords(
            position=transform.value * sc.vector([0, 0, 0], unit=transform_unit)
            + offset.to(unit=transform_unit),
        )
    )


def assemble_monitor_data(
    monitor: EmptyMonitor[RunType, MonitorType],
    data: NeXusData[MonitorType, RunType],
) -> RawMonitor[RunType, MonitorType]:
    """
    Assemble a monitor data array with event data.

    Also adds variances to the event data if they are missing.

    Parameters
    ----------
    monitor:
        Calibrated monitor data array.
    data:
        Data array with neutron counts.
    """
    da = data.assign_coords(monitor.coords).assign_masks(monitor.masks)
    return RawMonitor[RunType, MonitorType](_add_variances(da))


def parse_raw_choppers(
    choppers: NeXusMultiComponent[snx.NXdisk_chopper, RunType],
    chains: NeXusMultiTransformationChain[snx.NXdisk_chopper, RunType],
) -> RawChoppers[RunType]:
    """Convert the NeXus representation of a chopper to ours.

    Parameters
    ----------
    choppers:
        Loaded NeXus chopper groups.
    chains:
        Transformation chains of the choppers, with
        :class:`ess.reduce.nexus.types.TransformationOverrides` applied.
        They replace the chains stored in ``choppers``.

    Returns
    -------
    :
        A nested data group containing the loaded choppers.
        The elements may be time-dependent arrays that first need to be processed
        before they can be passed to other functions as
        :class:`ess.reduce.nexus.types.DiskChoppers`.
    """
    return RawChoppers[RunType](
        sc.DataGroup(
            {
                name: extract_chopper_from_nexus(
                    nexus.compute_component_position(
                        sc.DataGroup({**chopper, 'depends_on': chains[name]})
                    )
                )
                for name, chopper in choppers.items()
            }
        )
    )


def _size_or_0(dg, key) -> int:
    return dg.get(key, np.array([])).size


def set_reference_opening_time(chopper: DiskChopper, time: sc.Variable) -> DiskChopper:
    """Return a copy of a chopper with the phase set from its reference opening.

    The reference opening is the first slit of the chopper.

    Parameters
    ----------
    chopper:
        Chopper with any phase.
    time:
        Time after the pulse at which the centre of the reference opening is
        at the beam.

    Returns
    -------
    :
        Chopper with a phase that reproduces ``time``, modulo the rotation period.
        The phase is an effective value, not the phase of the top-dead-center (TDC)
        signal: it also contains any lag of that signal and any offset between the
        chopper's angles (``slit_begin``, ``slit_end``, ``beam_position``) and the
        true angles relative to TDC.
    """
    rad = sc.scalar(1.0, unit='rad')
    centre = (chopper.slit_begin[0] + chopper.slit_end[0]) / 2
    # Solves DiskChopper.time_offset_angle_at_beam(angle=centre) == time for the phase.
    phase = (
        (chopper.angular_frequency * time.to(unit='s', dtype=float)).to(unit='rad')
        + centre.to(unit='rad', dtype=float)
        - chopper.beam_position.to(unit='rad', dtype=float)
    )
    return dataclasses.replace(chopper, phase=phase % (2 * sc.constants.pi * rad))


def _reference_opening_time(chopper: sc.DataGroup, name: str) -> sc.Variable:
    time = sc.scalar(0.0, unit='s')
    for field in ('pulse_delay', 'experiment_delay'):
        if _size_or_0(chopper, field) != 1:
            raise ValueError(
                f"Chopper '{name}' needs a single value for '{field}' to use "
                f"{ChopperTiming.reference_opening!r}, "
                f"got {_size_or_0(chopper, field)} values."
            )
        value = chopper[field]
        if isinstance(value, sc.DataArray):
            value = value.data
        time += value.squeeze().to(unit='s', dtype=float)
    return time


def to_disk_choppers(
    choppers: RawChoppers[RunType], timing: ChopperTiming
) -> DiskChoppers[RunType]:
    """
    Convert the raw choppers (DataGroup with chopper information) to the
    ``scippneutron.DiskChopper`` objects used for wavelength calculation.
    A chopper with an empty rotation speed log is dropped from the final chopper list.
    So is a chopper with empty phase and delay logs, if ``timing`` is
    :attr:`~ess.reduce.nexus.types.ChopperTiming.total_delay`.

    Parameters
    ----------
    choppers:
        Raw choppers loaded from the NeXus file, as a DataGroup.
    timing:
        Selects the fields that define the chopper phase.

    Raises
    ------
    ValueError
        If ``timing`` is :attr:`~ess.reduce.nexus.types.ChopperTiming.reference_opening`
        and a chopper with a rotation speed does not have exactly one value for
        each of ``pulse_delay`` and ``experiment_delay``.
    """
    disk_choppers = {}
    for key, ch in choppers.items():
        if (_size_or_0(ch, "rotation_speed_setpoint") == 0) and (
            _size_or_0(ch, "rotation_speed") == 0
        ):
            continue
        # If there is no beam_position, we set it to 0 by default.
        ch = {'beam_position': sc.scalar(0.0, unit='deg'), **ch}
        if timing == ChopperTiming.reference_opening:
            # The phase depends on frequency, slit edges, and beam position.
            # from_nexus parses those, so it runs first with a placeholder phase.
            disk_choppers[key] = set_reference_opening_time(
                DiskChopper.from_nexus({**ch, 'phase': sc.scalar(0.0, unit='rad')}),
                _reference_opening_time(ch, key),
            )
        elif (_size_or_0(ch, "phase") != 0) or (_size_or_0(ch, "delay") != 0):
            disk_choppers[key] = DiskChopper.from_nexus(ch)

    return DiskChoppers[RunType](disk_choppers)


def load_proton_charge(
    source_component: NeXusComponent[snx.NXsource, RunType],
    interval: TimeInterval[RunType],
) -> ProtonCharge[RunType]:
    """Load the time-dependent proton charge from a NeXus file.

    Parameters
    ----------
    source_component:
        The NXsource component from which to load the proton charge.
        The charge is loaded from the "pulse_charge" subgroup.
    interval:
        Time range to load.

    Returns
    -------
    :
        The proton charge as a data array.
    """
    da = source_component['pulse_charge']['value']
    out = _extract_interval_from_time_dependent_log(da, interval)
    return ProtonCharge[RunType](out)


def _drop(
    children: dict[str, snx.Field | snx.Group], classes: tuple[snx.NXobject, ...]
) -> dict[str, snx.Field | snx.Group]:
    return {
        name: child
        for name, child in children.items()
        if not (isinstance(child, snx.Group) and (child.nx_class in classes))
    }


class _EmptyField:
    """Empty field that can replace a missing detector_number in NXdetector."""

    def __init__(self, sizes: dict[str, int]):
        self.attrs = {}
        self.sizes = sizes.copy()
        self.dims = tuple(sizes.keys())
        self.shape = tuple(sizes.values())

    def __getitem__(self, key: Any) -> sc.Variable:
        return sc.zeros(dims=self.dims, shape=self.shape, unit=None, dtype='int32')


class _StrippedDetector(snx.NXdetector):
    """Detector definition without large geometry or event data for ScippNexus.

    Drops NXoff_geometry and NXevent_data groups, data is replaced by detector_number.
    """

    def __init__(
        self, attrs: dict[str, Any], children: dict[str, snx.Field | snx.Group]
    ):
        if 'detector_number' in children:
            data = children['detector_number']
        else:
            # We get the 'data' sizes before the NXdata is dropped
            if 'data' not in children:
                raise KeyError(
                    "StrippedDetector: Cannot determine shape of the detector. "
                    "No 'detector_number' was found, and the 'data' entry is missing."
                )
            if 'value' not in children['data']:
                raise KeyError(
                    "StrippedDetector: Cannot determine shape of the detector. "
                    "The 'data' entry has no 'value'."
                )
            # We drop any time-related dimension from the data sizes, as they are not
            # relevant for the detector geometry/shape.
            data = _EmptyField(
                sizes={
                    dim: size
                    for dim, size in children['data']['value'].sizes.items()
                    if dim not in ('time', 'frame_time')
                }
            )

        children = _drop(
            children, (snx.NXoff_geometry, snx.NXevent_data, snx.NXdata, snx.NXlog)
        )

        children['data'] = data

        super().__init__(attrs=attrs, children=children)


class _DummyField:
    """Dummy field that can replace snx.Field in NXmonitor."""

    def __init__(self, dim: str):
        self.attrs = {}
        self.sizes = {dim: 0}
        self.dims = (dim,)
        self.shape = (0,)

    def __getitem__(self, key: Any) -> sc.Variable:
        return sc.zeros(dims=self.dims, shape=self.shape, unit=None, dtype='int32')


class _StrippedMonitor(snx.NXmonitor):
    """Monitor definition without event data for ScippNexus.

    Drops NXevent_data and NXdata groups, data is replaced by a dummy field.
    """

    def __init__(
        self, attrs: dict[str, Any], children: dict[str, snx.Field | snx.Group]
    ):
        is_dense = snx.NXdata in (
            getattr(child, 'nx_class', None) for child in children
        )
        children = _drop(children, (snx.NXevent_data, snx.NXdata))
        children['data'] = _DummyField(dim='time' if is_dense else 'event_time_zero')
        super().__init__(attrs=attrs, children=children)


class _NXdataWithoutAuxSignals(snx.NXdata):
    """NXdata definition that drops auxiliary signals.

    This allows us to load, e.g., monitors as data arrays, ignoring the
    ``frame_total`` auxiliary signal. The frame total has different dimensions
    from the signal and ScippNeXus would fail because of that.
    """

    def __init__(
        self, attrs: dict[str, Any], children: dict[str, snx.Field | snx.Group]
    ) -> None:
        # When extending the list, consider instead detecting the signal directly
        # from `attrs (should be simple for ESS files, no legacy signal definition).
        # Then we can drop everything that is not the signal or a coord of the signal.
        children = {
            key: value
            for key, value in children.items()
            if key not in ('frame_total', 'reference_time')
        }
        # The attribute names the dropped children, ScippNeXus would look them up.
        attrs = {
            key: value for key, value in attrs.items() if key != 'auxiliary_signals'
        }
        super().__init__(attrs=attrs, children=children)


def _add_variances(da: sc.DataArray) -> sc.DataArray:
    out = da.copy(deep=False)
    if out.is_binned:
        content = out.bins.constituents['data']
        content.data = _assign_values_as_variances(content.data)
    elif out.variances is None:
        out.data = _assign_values_as_variances(out.data)
    return out


def _assign_values_as_variances(var: sc.Variable) -> sc.Variable:
    try:
        var.variances = var.values
    except sc.VariancesError:
        var = var.to(dtype=sc.DType.float64)
        var.variances = var.values
    return var


def load_beamline_metadata_from_nexus(
    file_spec: NeXusFileSpec[RunType],
) -> Beamline[RunType]:
    """Load beamline metadata from a sample NeXus file."""
    return nexus.load_metadata(file_spec.value, Beamline)


def load_measurement_metadata_from_nexus(
    file_spec: NeXusFileSpec[RunType],
) -> Measurement[RunType]:
    """Load measurement metadata from a sample NeXus file."""
    return nexus.load_metadata(file_spec.value, Measurement)


def load_source_metadata_from_nexus(
    source_component: NeXusComponent[snx.NXsource, RunType], beamline: Beamline[RunType]
) -> Source[RunType]:
    """Load source metadata from a NeXus file.

    Supplements the result with data from ``beamline`` if necessary.
    """
    name = source_component.get("name")
    if name is None:
        name = beamline.facility
    if not isinstance(name, str):
        warnings.warn("NeXus field 'name' of NXsource is not a string", stacklevel=2)
        name = str(name)

    source_type = SourceType(source_component['type'])
    probe = RadiationProbe(source_component['probe'])
    return Source[RunType](
        name=name,
        source_type=source_type,
        probe=probe,
    )


definitions = snx.base_definitions()
definitions["NXdetector"] = _StrippedDetector
definitions["NXmonitor"] = _StrippedMonitor
definitions['NXdata'] = _NXdataWithoutAuxSignals

_common_providers = (
    gravity_vector_neg_y,
    file_path_to_file_spec,
    full_time_interval,
    component_spec_by_name,
    unique_component_spec,  # after component_spec_by_name, partially overrides
    multi_component_spec,
    multi_data_spec,
    get_transformation_chain,
    get_multi_transformation_chain,
    to_transformation,
    to_multi_transformation,
    compute_position,
    compute_dynamic_position,
    compute_neutron_source_position,
    deny_source_position,
    load_nexus_data,
    load_source_pulse_pattern,
    merge_nexus_data_ticks_to_source_pulses,
    load_nexus_component,
    load_proton_charge,
    load_multi_nexus_components,
    load_multi_nexus_data,
    data_by_name,
    nx_class_for_crystal,
    nx_class_for_detector,
    nx_class_for_monitor,
    nx_class_for_moderator,
    nx_class_for_source,
    nx_class_for_sample,
    nx_class_for_disk_chopper,
)

_monitor_providers = (
    no_monitor_position_offset,
    get_calibrated_monitor,
    assemble_monitor_data,
)

_detector_providers = (
    no_detector_position_offset,
    load_nexus_sample,
    compute_detector_pixel_positions,
    get_calibrated_detector,
    assemble_detector_data,
)

_chopper_providers = (parse_raw_choppers, to_disk_choppers)

_metadata_providers = (
    load_beamline_metadata_from_nexus,
    load_measurement_metadata_from_nexus,
    load_source_metadata_from_nexus,
)


def LoadMonitorWorkflow(
    *,
    run_types: Iterable[sciline.typing.Key],
    monitor_types: Iterable[sciline.typing.Key],
) -> sciline.Pipeline:
    """Generic workflow for loading monitor data from a NeXus file."""
    wf = sciline.Pipeline(
        (*_common_providers, *_monitor_providers),
        params={
            PreopenNeXusFile: PreopenNeXusFile(False),
            TransformationTimeFilter: reject_time_dependent_transform,
            TransformationOverrides: {},
        },
        constraints=_gather_constraints(
            run_types=run_types, monitor_types=monitor_types
        ),
    )
    return wf


def LoadDetectorWorkflow(
    *, run_types: Iterable[sciline.typing.Key]
) -> sciline.Pipeline:
    """Generic workflow for loading detector data from a NeXus file."""
    wf = sciline.Pipeline(
        (*_common_providers, *_detector_providers),
        params={
            DetectorBankSizes: DetectorBankSizes({}),
            PreopenNeXusFile: PreopenNeXusFile(False),
            TransformationTimeFilter: reject_time_dependent_transform,
            TransformationOverrides: {},
        },
        constraints=_gather_constraints(run_types=run_types, monitor_types=[]),
    )
    return wf


def GenericNeXusWorkflow(
    *,
    run_types: Iterable[sciline.typing.Key],
    monitor_types: Iterable[sciline.typing.Key],
) -> sciline.Pipeline:
    """
    Generic workflow for loading detector and monitor data from a NeXus file.

    It is possible to limit which run types and monitor types
    are supported by the returned workflow.
    This is useful to reduce the size of the workflow and make it easier to inspect.
    Make sure to add *all* required run types and monitor types when using this feature.

    Attention
    ---------
    Filtering by run type and monitor type does not work with nested type vars.
    E.g., if you have a type like ``Outer[Inner[RunType]]``, this type and its
    provider will be removed.

    Parameters
    ----------
    run_types:
        List of run types to include in the workflow.
        Constrains the possible values of :class:`ess.reduce.nexus.types.RunType`.
    monitor_types:
        List of monitor types to include in the workflow.
        Constrains the possible values of :class:`ess.reduce.nexus.types.MonitorType`
        and :class:`ess.reduce.nexus.types.Component`.

    Returns
    -------
    :
        The workflow.
    """
    wf = sciline.Pipeline(
        (
            *_common_providers,
            *_monitor_providers,
            *_detector_providers,
            *_chopper_providers,
            *_metadata_providers,
        ),
        params={
            DetectorBankSizes: DetectorBankSizes({}),
            NeXusMultiNames: NeXusMultiNames(None),
            PreopenNeXusFile: PreopenNeXusFile(False),
            TransformationTimeFilter: reject_time_dependent_transform,
            TransformationOverrides: {},
            ChopperTiming: ChopperTiming.reference_opening,
        },
        constraints=_gather_constraints(
            run_types=run_types, monitor_types=monitor_types
        ),
    )

    return wf


def _gather_constraints(
    *,
    run_types: Iterable[sciline.typing.Key],
    monitor_types: Iterable[sciline.typing.Key],
) -> dict[TypeVar, Iterable[type]]:
    mon = tuple(iter(monitor_types))
    constraints = {
        RunType: run_types,
        MonitorType: mon,
        Component: (*COMPONENT_CONSTRAINTS, *mon),
    }
    return constraints
