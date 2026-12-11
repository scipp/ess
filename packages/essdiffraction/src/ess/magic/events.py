# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Load NeXus event pulses for one stationary MAGIC setting."""

import numpy as np
import scipp as sc
import scippnexus as snx

from ess.reduce.nexus import load_component, open_component_group
from ess.reduce.nexus.types import (
    EmptyDetector,
    LoadedNeXusData,
    NeXusComponent,
    NeXusComponentLocationSpec,
    NeXusData,
    NeXusDataLocationSpec,
    RawDetector,
    SampleRun,
    TimeInterval,
)
from ess.reduce.nexus.workflow import assemble_detector_data, definitions

from .settings import SelectedSetting, read_timestamps


class _TransformationLog(snx.NXlog):
    def index_child(self, child, sel):
        if child.name.endswith('/time') and 'transformation_type' in child.parent.attrs:
            return read_timestamps(child, select=sel)
        return super().index_child(child, sel)


def load_detector(
    location: NeXusComponentLocationSpec[snx.NXdetector, SampleRun],
) -> NeXusComponent[snx.NXdetector, SampleRun]:
    """Use the same clock for detector motion and setting selection."""
    return NeXusComponent[snx.NXdetector, SampleRun](
        load_component(
            location,
            nx_class=snx.NXdetector,
            definitions={**definitions, 'NXlog': _TransformationLog},
        )
    )


def time_interval(setting: SelectedSetting) -> TimeInterval[SampleRun]:
    return TimeInterval(slice(setting['start'].data, setting['stop'].data))


def stationary_readback(log: sc.DataArray) -> sc.Variable:
    """Repeated readbacks of one value describe the same detector pose."""
    if log.sizes['time'] == 0:
        raise ValueError('No detector readback covers the selected setting.')
    first = log.data['time', 0]
    if not (log.data == first).all().value:
        raise ValueError('Detector moves inside the selected setting.')
    return first


def load_setting_events(
    location: NeXusDataLocationSpec[snx.NXdetector, SampleRun],
    setting: SelectedSetting,
) -> LoadedNeXusData[snx.NXdetector, SampleRun]:
    """Read event payloads only for pulses in the selected half-open interval."""
    interval = location.selection
    if not isinstance(interval, slice) or interval.step is not None:
        raise ValueError('Expected a contiguous time slice for the selected setting.')
    lo, hi = interval.start, interval.stop
    if not isinstance(lo, sc.Variable) or not isinstance(hi, sc.Variable):
        raise ValueError('TimeInterval requires start and stop times.')
    if not setting['start'].data <= lo <= hi <= setting['stop'].data:
        raise ValueError('TimeInterval must lie within the selected setting.')
    with open_component_group(location, nx_class=snx.NXdetector) as detector:
        (group,) = detector[snx.NXevent_data].values()
        clock = read_timestamps(group['event_time_zero'])
        rows = np.flatnonzero(((clock >= lo) & (clock < hi)).values)
        # Keep late or out-of-order pulses without reading intervening events.
        blocks = []
        for run in np.split(rows, np.flatnonzero(np.diff(rows) != 1) + 1):
            span = slice(int(run[0]), int(run[-1]) + 1) if run.size else slice(0, 0)
            block = group['event_time_zero', span]
            block.coords['event_time_zero'] = clock['event_time_zero', span]
            blocks.append(block)
    return LoadedNeXusData[snx.NXdetector, SampleRun](
        blocks[0] if len(blocks) == 1 else sc.concat(blocks, 'event_time_zero')
    )


def group_by_pixel(
    detector: EmptyDetector[SampleRun],
    pulses: NeXusData[snx.NXdetector, SampleRun],
) -> RawDetector[SampleRun]:
    data = assemble_detector_data(detector, pulses)
    if data.bins.size().data.sum().value != pulses.bins.size().data.sum().value:
        raise ValueError('Some events have IDs outside the declared detector pixels.')
    return data
