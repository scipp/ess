# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)

import numpy as np
import scipp as sc
import scipp.testing
from ess.bifrost.single_crystal.detector import (
    assemble_bragg_peak_monitor_data,
    histogram_as_events,
)


def _histogram() -> sc.DataArray:
    return sc.DataArray(
        sc.array(
            dims=['time', 'frame_time'], values=[[1, 2, 3], [4, 5, 6]], unit='counts'
        ),
        coords={
            'time': sc.datetimes(dims=['time'], values=[10, 20], unit='s'),
            'frame_time': sc.array(dims=['frame_time'], values=[0, 2, 4, 6], unit='ns'),
        },
    )


def test_histogram_as_events_puts_counts_at_bin_centres_of_each_pulse() -> None:
    events = histogram_as_events(_histogram())
    assert events.dims == ('event_time_zero',)
    sc.testing.assert_identical(
        events.coords['event_time_zero'],
        sc.datetimes(dims=['event_time_zero'], values=[10, 20], unit='s'),
    )
    second = events['event_time_zero', 1].value
    np.testing.assert_array_equal(second.values, [4, 5, 6])
    np.testing.assert_array_equal(second.variances, [4, 5, 6])
    np.testing.assert_array_equal(second.coords['event_time_offset'].values, [1, 3, 5])


def test_monitor_on_moving_tank_gets_its_time_dependent_position() -> None:
    monitor = sc.DataArray(
        sc.zeros(sizes={'time': 2}),
        coords={
            'time': sc.datetimes(dims=['time'], values=[0, 15, 100], unit='s'),
            'position': sc.vectors(
                dims=['time'], values=[[1, 0, 0], [0, 0, 1]], unit='m'
            ),
        },
    )
    raw = assemble_bragg_peak_monitor_data(monitor, _histogram())
    np.testing.assert_array_equal(raw.bins.sum().values, [6, 15])
    sc.testing.assert_identical(raw.coords['position'], monitor.coords['position'])
