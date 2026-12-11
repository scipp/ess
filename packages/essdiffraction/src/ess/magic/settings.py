# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Pulse windows for constant settings in a merged MAGIC step scan."""

from functools import cached_property
from typing import NewType

import numpy as np
import scipp as sc
import scippnexus as snx

from ess.reduce.nexus import open_component_group
from ess.reduce.nexus.types import (
    NeXusFileSpec,
    NeXusLocationSpec,
    SampleRun,
    SourcePulsePattern,
)

SettingPulseWindows = NewType('SettingPulseWindows', sc.Dataset)
"""Accepted pulse intervals [start, stop), with the motor state of each setting."""

# The merged-file Mantid reduction starts a new setting when any of these changes.
_SETTING_LOGS = {
    'bank_a_angle': 'detector_a_rotation/value',
    'bank_b_angle': 'detector_b_rotation/value',
    'sample_angle': 'sample_stick_rotation/value',
    'spin_flipper': 'spin_flipper/rf_power',
}


class _ClockField(snx.Field):
    @cached_property
    def attrs(self):
        attrs = dict(super().attrs)
        # ScippNexus expects a single time origin. Merged files may give it twice.
        if 'offset' in attrs and attrs.get('start') == attrs['offset']:
            del attrs['start']
        # Multiplying int64 epoch nanoseconds by 1.0 loses the low bits.
        if attrs.get('scaling_factor') == 1:
            del attrs['scaling_factor']
        return attrs


def read_timestamps(field: snx.Field, *, select=()) -> sc.Variable:
    """Decode pulse and motor clocks at a common nanosecond resolution."""
    clock = _ClockField(
        field.dataset, field.parent, field.sizes, field.dtype, field.errors
    )[select]
    if clock.dtype != sc.DType.datetime64:
        raise ValueError(f'Expected one unambiguous time origin for {field.name}.')
    return clock.to(unit='ns', copy=False)


def setting_pulse_windows(
    file: NeXusFileSpec[SampleRun], pattern: SourcePulsePattern[SampleRun]
) -> SettingPulseWindows:
    """Discover acquisition settings and apply the one-pulse transition exclusion."""
    if pattern.ticks_per_pulse != 1:
        raise ValueError(
            'MAGIC setting selection is validated only for a 14 Hz source.'
        )
    frame = np.timedelta64(round(pattern.period.to(unit='ns').value), 'ns')
    with open_component_group(
        NeXusLocationSpec(filename=file.value), nx_class=snx.NXinstrument
    ) as instrument:
        clocks = []
        for bank in instrument[snx.NXdetector].values():
            for events in bank[snx.NXevent_data].values():
                field = events['event_time_zero']
                if field.shape[0]:
                    clocks.append(read_timestamps(field).values)
        if not clocks:
            raise ValueError('Cannot identify scan settings without detector pulses.')
        begin = min(clock.min() for clock in clocks)
        end = max(clock.max() for clock in clocks) + frame

        logs = {}
        for name, path in _SETTING_LOGS.items():
            if path not in instrument:
                continue
            group = instrument[path]
            time_field = group['time']
            values = group['value'][()]
            if time_field.shape == (0,) and values.size == 0:
                continue
            times = read_timestamps(time_field)
            if times.size != values.size or not np.isfinite(values.values).all():
                raise ValueError(f'Invalid setting readbacks in {group.name}.')
            order = np.argsort(times.values, kind='stable')
            logs[name] = sc.DataArray(values, coords={'time': times})['time', order]

    # Sample the logs as step functions. The last readback at a timestamp wins.
    readbacks = [log.coords['time'].values for log in logs.values()]
    edges = [t[(t > begin) & (t < end)] for t in readbacks]
    starts = np.unique(np.concatenate(([begin], *edges)))
    tick = sc.datetimes(dims=['setting'], values=starts, unit='ns')
    coords = {
        name: sc.lookup(log, 'time', mode='previous', fill_value=log.data[0])[tick]
        for name, log in logs.items()
    }
    changes = [
        np.flatnonzero(v.values[1:] != v.values[:-1]) + 1 for v in coords.values()
    ]
    keep = np.unique(np.concatenate(([0], *changes)))
    coords = {name: v['setting', keep] for name, v in coords.items()}
    starts = starts[keep]
    # Mark angle coverage after grouping to preserve the scan boundaries and
    # their one-pulse transition cuts when the first readback arrives late.
    if (stick := logs.get('sample_angle')) is not None:
        uncovered = starts < stick.coords['time'].values[0]
        if uncovered.any():
            angle = coords['sample_angle'].to(dtype='float64', copy=False)
            angle.values[uncovered] = np.nan
            coords['sample_angle'] = angle
    stops = np.append(starts[1:], end)
    half = frame // 2
    accepted = starts - half
    accepted[1:] += frame  # Omit the first pulse after each setting change.

    def clock(values: np.ndarray) -> sc.Variable:
        return sc.datetimes(dims=['setting'], values=values, unit='ns')

    return SettingPulseWindows(
        sc.Dataset(
            {
                'start': clock(accepted),
                'stop': clock(np.maximum(stops - half, accepted)),
            },
            coords={
                **coords,
                'setting_start': clock(starts),
                'setting_stop': clock(stops),
            },
        )
    )


SettingIndex = NewType('SettingIndex', int)
"""Zero-based setting in acquisition order."""

SelectedSetting = NewType('SelectedSetting', sc.Dataset)
"""Scalar row containing the pulse interval and motor values for one setting."""


def select_setting(
    windows: SettingPulseWindows, index: SettingIndex
) -> SelectedSetting:
    if not 0 <= index < windows.sizes['setting']:
        raise IndexError(f'SettingIndex {index} is outside this scan.')
    return SelectedSetting(windows['setting', index])
