"""Domain types for use with Sciline, parametrized by run- and monitor-type."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Generic, NewType, Self, TypeVar

import sciline
import scipp as sc
import scippnexus as snx
from scippneutron import metadata as scn_meta
from scippneutron.chopper import DiskChopper

FilePath = NewType('FilePath', Path)
"""Full path to a NeXus file on disk."""
NeXusFile = NewType('NeXusFile', BinaryIO)
"""An open NeXus file.

Can be any file handle for reading binary data.

Note that this cannot be used as a parameter in Sciline as there are no
concrete implementations of ``BinaryIO``.
The type alias is provided for callers of load functions outside of pipelines.
"""
NeXusGroup = NewType('NeXusGroup', snx.Group)
"""A ScippNexus group in an open file."""

NeXusEntryName = NewType('NeXusEntryName', str)
"""Name of an entry in a NeXus file."""
NeXusSourceName = NewType('NeXusSourceName', str)
"""Name of a source in a NeXus file."""

DetectorBankSizes = NewType("DetectorBankSizes", dict[str, dict[str, int | Any]])

GravityVector = NewType('GravityVector', sc.Variable)

PreopenNeXusFile = NewType('PreopenNeXusFile', bool)
"""Whether to preopen NeXus files before passing them to the rest of the workflow."""


# 1  TypeVars used to parametrize the generic parts of the workflow

# 1.1  Run types

AnyRun = NewType("AnyRun", int)
"""RunType that does not represent a specific measurement run.

This can be used in cases where it makes no sense to use an 'actual' run type
like ``SampleRun`` or ``BackgroundRun``.
"""

SampleRun = NewType('SampleRun', int)
"""Sample run."""

# The following are legacy types and will be removed in the future.
# Use the types defined in technique packages instead.
BackgroundRun = NewType('BackgroundRun', int)
"""Background run such as a run with only a solvent which the sample is placed in."""
EmptyBeamRun = NewType('EmptyBeamRun', int)
"""
Run with empty sample holder, sometimes called 'direct run'.

It is used for reading the data from the transmission monitor.
"""
VanadiumRun = NewType('VanadiumRun', int)
"""Vanadium run."""

ScatteringRunType = TypeVar(
    'ScatteringRunType',
    BackgroundRun,
    SampleRun,
    VanadiumRun,
)


class TransmissionRun(Generic[ScatteringRunType]):
    """
    Mapping between ScatteringRunType and transmission run.

    In the case where no transmission run is provided, the transmission run should be
    the same as the measurement (sample or background) run.
    """


RunType = TypeVar('RunType')
"""TypeVar for specifying what run some data belongs to.

This type must be constrained when used in a Sciline pipeline.
E.g., by passing ``run_types`` to :class:`ess.reduce.nexus.GenericNeXusWorkflow`.

ESSreduce provides the following but custom types can be used:

- :class:`BackgroundRun`
- :class:`EmptyBeamRun`
- :class:`SampleRun`
- :class:`TransmissionRun`
- :class:`VanadiumRun`
"""

# 1.2  Monitor types
MonitorType = TypeVar('MonitorType')
"""TypeVar for specifying what monitor some data belongs to.

This type must be constrained when used in a Sciline pipeline.
E.g., by passing ``monitor_types`` to :class:`ess.reduce.nexus.GenericNeXusWorkflow`.
"""

# The following are legacy types and will be removed in the future.
# Use the types defined in technique packages instead.
IncidentMonitor = NewType('IncidentMonitor', int)
"""Incident monitor"""
TransmissionMonitor = NewType('TransmissionMonitor', int)
"""Transmission monitor"""
CaveMonitor = NewType('CaveMonitor', int)
"""A monitor located in the instrument cave"""

# 1.3 Other component types
Component = TypeVar('Component')
"""A beamline component in a NeXus file."""
COMPONENT_CONSTRAINTS = (
    snx.NXcrystal,
    snx.NXdetector,
    snx.NXdisk_chopper,
    snx.NXmoderator,
    snx.NXsample,
    snx.NXsource,
)
"""Base constraints for the Component type variable.

This list will be supplemented with monitor types when creating a pipeline.
"""

UniqueComponent = TypeVar(
    'UniqueComponent', snx.NXsample, snx.NXsource, snx.NXmoderator
)
"""Components that can be identified by their type as there will only be one.

This applies for a given parent for these components, not the entire file.
E.g., NXsource appears in both `/entry/instrument` and `/entry` directly.
"""


class Beamline(scn_meta.Beamline, Generic[RunType]):
    """Beamline metadata."""


class Measurement(scn_meta.Measurement, Generic[RunType]):
    """measurement metadata."""


class Source(scn_meta.Source, Generic[RunType]):
    """Neutron source metadata."""


class NeXusName(sciline.Scope[Component, str], str):
    """Name of a component in a NeXus file."""


class NeXusMultiNames(sciline.Scope[Component, tuple[str, ...]], tuple[str, ...]):
    """Names of multiple components of the same class in a NeXus file."""

    def __new__(cls, x: Iterable[str] | None) -> Self:
        return tuple.__new__(cls, () if x is None else tuple(x))

    def __init__(self, x: Iterable[str] | None) -> None:
        self.has_data = x is not None


class NeXusClass(sciline.Scope[Component, type], type):
    """NX_class of a component in a NeXus file."""


NeXusDetectorName = NeXusName[snx.NXdetector]
"""Name of a detector (bank) in a NeXus file."""


class NeXusComponent(sciline.Scope[Component, RunType, sc.DataGroup], sc.DataGroup):
    """Raw data from a NeXus component."""


class NeXusMultiComponent(
    sciline.Scope[Component, RunType, sc.DataGroup], sc.DataGroup
):
    """Raw data from multiple NeXus components of one class."""


class LoadedNeXusData(sciline.Scope[Component, RunType, sc.DataArray], sc.DataArray):
    """
    Data array loaded from an NXevent_data or NXdata group.

    This must be contained in an NXmonitor or NXdetector group.
    Event data have ``event_time_zero`` as written to the file, see
    :class:`SourcePulsePattern`.
    """


class NeXusData(sciline.Scope[Component, RunType, sc.DataArray], sc.DataArray):
    """
    Event data in the NXevent_data layout, or histogram data from an NXdata group.

    For event data, ``event_time_zero`` marks source pulses, see
    :class:`SourcePulsePattern`. Workflows that obtain data from elsewhere than a
    file, e.g., from a live stream, provide this directly and are responsible for
    merging ticks to source pulses with
    :func:`ess.reduce.nexus.merge_ticks_to_source_pulses`.
    """


TICK_FREQUENCY = sc.scalar(14.0, unit='Hz')
"""Frequency of the ESS timing system ticks that ``event_time_zero`` marks."""


@dataclass(frozen=True, kw_only=True)
class SourcePulsePattern(Generic[RunType]):
    """Which ticks of the 14 Hz timing system carry a source pulse.

    At a reduced source rate of ``14 / ticks_per_pulse`` Hz, ``event_time_zero`` may
    still mark every 14 Hz tick. The ticks of event data are then merged to the source
    pulses with :func:`ess.reduce.nexus.merge_ticks_to_source_pulses` before the
    events are grouped by pixel. A pattern with ``ticks_per_pulse=1``, the default of
    the constructor, is a source pulse on every tick and leaves the data unchanged.

    The generic NeXus workflows read the pattern from the accelerator timing log in
    the file, see :func:`ess.reduce.nexus.workflow.load_source_pulse_pattern`.
    Setting it explicitly overrides the file, e.g.,
    ``workflow[SourcePulsePattern[SampleRun]] = SourcePulsePattern()``.
    Workflows whose data do not come from a NeXus file must set it.

    Histogram data are never changed. Their time axis is defined by the device
    that produced them.
    """

    ticks_per_pulse: int = 1
    """Number of 14 Hz ticks per source pulse, i.e., ``14 Hz / source rate``."""
    reference: sc.Variable | None = None
    """``event_time_zero`` of any one source pulse.

    Required if ``ticks_per_pulse > 1``.
    """

    def __post_init__(self) -> None:
        n = self.ticks_per_pulse
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError(f"ticks_per_pulse must be an integer, got {n!r}.")
        if n < 1:
            raise ValueError(f"ticks_per_pulse must be at least 1, got {n}.")
        if self.ticks_per_pulse > 1 and self.reference is None:
            raise ValueError("A reference is required if ticks_per_pulse > 1.")

    @property
    def period(self) -> sc.Variable:
        """Time between consecutive source pulses."""
        return self.ticks_per_pulse / TICK_FREQUENCY


class NeXusMultiData(sciline.Scope[Component, RunType, sc.DataGroup], sc.DataGroup):
    """Data group of data arrays loaded from a NXevent_data or NXdata groups."""


class Position(sciline.Scope[Component, RunType, sc.Variable], sc.Variable):
    """Position of a component that does not move, such as source or sample."""


@dataclass(init=False, repr=False, slots=True)
class DynamicPosition(Generic[Component, RunType]):
    """Position of a potentially moving component such as an analyzer or detector.

    The position can depend on time. In this case, a time coordinate is also stored.
    Use ``position`` to get the position if it is scalar, or ``positions``
    to get the position as a (potentially time-dependent) DataArray.
    """

    _position: sc.Variable
    _time: sc.Variable | None

    def __init__(self, pos: sc.DataArray | sc.Variable) -> None:
        if pos.ndim == 0:
            self._position = pos.data if isinstance(pos, sc.DataArray) else pos
            self._time = None
        else:
            if not isinstance(pos, sc.DataArray):
                raise sc.DimensionError(
                    "Position is not a scalar, so it must be a DataArray"
                )
            self._position = pos.data
            self._time = pos.coords['time']

    @property
    def is_dynamic(self) -> bool:
        return self._time is not None

    @property
    def position(self) -> sc.Variable:
        if self.is_dynamic:
            raise sc.DimensionError(
                "Position is time-dependent, use `positions` instead."
            )
        return self._position

    @property
    def positions(self) -> sc.DataArray:
        da = sc.DataArray(self._position)
        if self._time is not None:
            da.coords['time'] = self._time
        return da

    def __str__(self) -> str:
        if self.is_dynamic:
            time_str = f", time={self._time}"
        else:
            time_str = ""
        return f"Position(position={self._position}{time_str})"

    def __repr__(self) -> str:
        return f"Position(position={self._position}, time={self._time})"


class NeutronSourcePosition(sciline.Scope[RunType, sc.Variable], sc.Variable):
    """Position of the neutron source, usually derived from the NXmoderator."""


class DetectorPositionOffset(sciline.Scope[RunType, sc.Variable], sc.Variable):
    """Offset for the detector position, added to base position."""


class MonitorPositionOffset(
    sciline.Scope[RunType, MonitorType, sc.Variable], sc.Variable
):
    """Offset for the monitor position, added to base position."""


class EmptyDetector(sciline.Scope[RunType, sc.DataArray], sc.DataArray):
    """Detector without neutron data."""


class EmptyMonitor(sciline.Scope[RunType, MonitorType, sc.DataArray], sc.DataArray):
    """Monitor without neutron data."""


class RawDetector(sciline.Scope[RunType, sc.DataArray], sc.DataArray):
    """Calibrated detector merged with neutron event or histogram data."""


class RawMonitor(sciline.Scope[RunType, MonitorType, sc.DataArray], sc.DataArray):
    """Calibrated monitor merged with neutron event or histogram data."""


class ProtonCharge(sciline.Scope[RunType, sc.DataArray], sc.DataArray):
    """Time-dependent proton charge.

    The time resolution can vary between files and even within a file.
    """


class Filename(sciline.Scope[RunType, Path], Path): ...


@dataclass
class TimeInterval(Generic[RunType]):
    """Range of neutron pulses to load from NXevent_data or NXdata groups."""

    value: slice


class TransformationTimeFilter(Generic[Component, RunType]):
    """Filter for time-dependent transformations."""

    def __new__(cls, x: Any) -> Any:
        return x

    def __call__(self, transform: sc.DataArray) -> sc.Variable | sc.DataArray: ...


class TransformationOverrides(
    sciline.Scope[Component, RunType, dict[str, sc.Variable | sc.DataArray]],
    dict[str, sc.Variable | sc.DataArray],
):
    """Values replacing entries of the transformation chains of a component type.

    Maps the absolute NeXus path of a chain entry to the value to use for it, e.g.,
    ``{'/entry/instrument/detector_carriage/value': sc.scalar(1.5, unit='m')}``.

    Values are used as given. For a time-dependent value, pass a
    :class:`scipp.DataArray` with a ``time`` coordinate, like the NXlog it replaces.
    A :class:`scipp.Variable` with a ``time`` dimension has no timestamps and gives
    an array of positions without a ``time`` coordinate.

    Components load their own copies of shared chain entries, so a motor that moves
    several component types must be set once per type.

    A pipeline that maps over components of one type, e.g., detector banks, must map
    the overrides as well if the motor does not move all of those components.

    Overrides only reach providers that use :class:`NeXusTransformationChain` or
    :class:`NeXusMultiTransformationChain`, which includes chopper positions.
    Providers that read from a component or file directly keep using the stored
    value, e.g., for the BIFROST sample angle or the ESTIA detector rotation.
    """


@dataclass
class NeXusFileSpec(Generic[RunType]):
    value: FilePath | NeXusFile | NeXusGroup


@dataclass
class NeXusLocationSpec:
    """
    NeXus filename and optional parameters to identify (parts of) a component to load.
    """

    filename: FilePath | NeXusFile | NeXusGroup
    entry_name: NeXusEntryName | None = None
    component_name: str | None = None
    selection: snx.typing.ScippIndex | slice = ()


@dataclass
class NeXusComponentLocationSpec(NeXusLocationSpec, Generic[Component, RunType]):
    """
    NeXus filename and optional parameters to identify (parts of) a component to load.
    """


@dataclass
class NeXusDataLocationSpec(NeXusLocationSpec, Generic[Component, RunType]):
    """NeXus filename and parameters to identify (parts of) data to load."""


@dataclass
class NeXusMultiLocationSpec:
    """
    NeXus parameters to identify multiple locations of a class to load.

    If ``location_names is None`` corresponds to all locations of the class.
    """

    filename: FilePath | NeXusFile | NeXusGroup
    entry_name: NeXusEntryName | None = None
    selection: snx.typing.ScippIndex | slice = ()
    location_names: tuple[str, ...] | None = None


@dataclass
class NeXusMultiComponentLocationSpec(
    NeXusMultiLocationSpec, Generic[Component, RunType]
):
    """
    NeXus parameters to identify multiple components of a class to load.
    """


@dataclass
class NeXusMultiDataLocationSpec(NeXusMultiLocationSpec, Generic[Component, RunType]):
    """
    NeXus parameters to identify (parts of) multiple data instances of a class to load.
    """


class NeXusTransformationChain(
    sciline.Scope[Component, RunType, snx.TransformationChain],
    snx.TransformationChain,
): ...


class NeXusMultiTransformationChain(
    sciline.Scope[Component, RunType, sc.DataGroup[snx.TransformationChain]],
    sc.DataGroup[snx.TransformationChain],
): ...


@dataclass
class NeXusTransformation(Generic[Component, RunType]):
    """A NeXus transformation computed from a transformation chain.

    If the transformation is time-dependent, it is stored as a data array
    with a 'time' coordinate.
    Otherwise, the transformation is stored as a variable.
    """

    value: sc.Variable | sc.DataArray

    @staticmethod
    def from_chain(
        chain: NeXusTransformationChain[Component, RunType],
    ) -> 'NeXusTransformation[Component, RunType]':
        """Convert a transformation chain to a single transformation."""
        return NeXusTransformation(value=chain.compute())


@dataclass
class NeXusMultiTransformation(Generic[Component, RunType]):
    """Multiple NeXus transformations computed from transformation chains.

    If the transformations are time-dependent, they are stored as data arrays
    with a 'time' coordinate.
    Otherwise, the transformations are stored as variables.
    """

    value: sc.DataGroup[sc.Variable | sc.DataArray]

    @staticmethod
    def from_chains(
        chains: NeXusMultiTransformationChain[Component, RunType],
    ) -> 'NeXusMultiTransformation[Component, RunType]':
        """Convert transformation chains to single transformations."""
        return NeXusMultiTransformation(
            value=chains.apply(lambda chain: chain.compute())
        )


class RawChoppers(
    sciline.Scope[RunType, sc.DataGroup[sc.DataGroup[Any]]],
    sc.DataGroup[sc.DataGroup[Any]],
):
    """All choppers in a NeXus file."""


class DiskChoppers(
    sciline.Scope[RunType, dict[str, DiskChopper]], dict[str, DiskChopper]
):
    """All disk choppers parsed from a NeXus file."""
