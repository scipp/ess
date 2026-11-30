# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import numpy as np
import pytest
import scipp as sc
from scipp.testing import assert_identical

from ess.reduce.nexus import rebin_to_source_pulses

TICK_NS = 1e9 / 14
REFERENCE = sc.datetime('2026-03-01T12:00:00', unit='ns')


def tick_times(ticks, jitter_ns=None) -> np.ndarray:
    """ETZ in ns since the epoch of ``ticks`` tick periods after ``REFERENCE``."""
    offset = np.round(np.asarray(ticks) * TICK_NS).astype(np.int64)
    if jitter_ns is not None:
        offset += jitter_ns
    return REFERENCE.value.astype(np.int64) + offset


def make_events(
    etz_ns, sizes, *, eto_dtype='int32', rng=None, event_id=True
) -> sc.DataArray:
    """Events in the NXevent_data layout, ``sizes[i]`` events in tick ``i``."""
    rng = rng or np.random.default_rng(1)
    sizes = np.asarray(sizes)
    total = int(sizes.sum())
    eto = rng.integers(0, int(TICK_NS), size=total)
    content = sc.DataArray(
        sc.ones(dims=['event'], shape=[total], unit='counts'),
        coords={
            'event_time_offset': sc.array(
                dims=['event'], values=eto, unit='ns', dtype=eto_dtype
            )
        },
    )
    if event_id:
        content.coords['event_id'] = sc.arange('event', total, unit=None)
    begin = sc.array(
        dims=['event_time_zero'], values=np.cumsum(sizes) - sizes, unit=None
    )
    return sc.DataArray(
        sc.bins(begin=begin, dim='event', data=content),
        coords={
            'event_time_zero': sc.array(
                dims=['event_time_zero'], values=etz_ns, unit='ns', dtype='datetime64'
            )
        },
    )


def absolute_times(da: sc.DataArray) -> np.ndarray:
    """``etz + eto`` in ns of all events, ordered by event_id."""
    etz = sc.bins_like(da, da.coords['event_time_zero'])
    flat = da.bins.assign_coords(etz=etz).bins.concat().value
    flat = sc.sort(flat, 'event_id')
    eto = flat.coords['event_time_offset'].to(unit='ns', dtype='int64').values
    return flat.coords['etz'].values.view(np.int64) + eto


def bin_sizes(da: sc.DataArray) -> list[int]:
    return list(da.bins.size().values)


def test_rebin_known_events() -> None:
    etz = tick_times(range(5))
    events = make_events(etz, sizes=[1, 2, 0, 1, 3])
    eto = events.bins.constituents['data'].coords['event_time_offset'].values.copy()

    result = rebin_to_source_pulses(events, stride=2, reference=REFERENCE)

    assert_identical(
        result.coords['event_time_zero'],
        sc.array(
            dims=['event_time_zero'], values=etz[::2], unit='ns', dtype='datetime64'
        ),
    )
    assert bin_sizes(result) == [3, 1, 3]
    # Events in ticks 1 and 3 are shifted by one tick, relative to ticks 0 and 2.
    shift1 = etz[1] - etz[0]
    shift3 = etz[3] - etz[2]
    expected = eto + np.array([0, shift1, shift1, shift3, 0, 0, 0])
    result_eto = result.bins.constituents['data'].coords['event_time_offset']
    assert result_eto.dtype == sc.DType.int32
    assert result_eto.unit == 'ns'
    np.testing.assert_array_equal(result_eto.values, expected)


@pytest.mark.parametrize('stride', [2, 3, 7, 14])
def test_rebin_preserves_absolute_event_time(stride: int) -> None:
    rng = np.random.default_rng(stride)
    ntick = 5 * stride + 3
    events = make_events(
        tick_times(range(ntick)), sizes=rng.integers(0, 5, ntick), rng=rng
    )

    result = rebin_to_source_pulses(events, stride=stride, reference=REFERENCE)

    np.testing.assert_array_equal(absolute_times(result), absolute_times(events))


@pytest.mark.parametrize('stride', [2, 14])
def test_rebin_merges_stride_ticks_per_bin(stride: int) -> None:
    ntick = 4 * stride
    events = make_events(tick_times(range(ntick)), sizes=np.full(ntick, 2))

    result = rebin_to_source_pulses(events, stride=stride, reference=REFERENCE)

    assert bin_sizes(result) == [2 * stride] * 4
    assert_identical(
        result.coords['event_time_zero'],
        events.coords['event_time_zero'][::stride],
    )
    eto = result.bins.constituents['data'].coords['event_time_offset']
    period_ns = stride * TICK_NS
    assert eto.max().value > period_ns - TICK_NS
    assert eto.max().value < period_ns


def test_rebin_with_stride_1_returns_input() -> None:
    events = make_events(tick_times(range(4)), sizes=[1, 2, 3, 4])
    assert rebin_to_source_pulses(events, stride=1, reference=REFERENCE) is events


def test_rebin_does_not_modify_input_and_shares_other_event_data() -> None:
    events = make_events(tick_times(range(4)), sizes=[1, 2, 3, 4])
    original = events.copy()

    result = rebin_to_source_pulses(events, stride=2, reference=REFERENCE)

    assert_identical(events, original)
    assert np.shares_memory(
        result.bins.constituents['data'].coords['event_id'].values,
        events.bins.constituents['data'].coords['event_id'].values,
    )


def test_rebin_tolerates_jitter_up_to_almost_half_a_tick() -> None:
    rng = np.random.default_rng(7)
    ntick = 40
    jitter = rng.uniform(-0.49, 0.49, ntick) * TICK_NS
    jitter[:2] = [-0.49 * TICK_NS, 0.49 * TICK_NS]
    sizes = rng.integers(1, 4, ntick)
    events = make_events(tick_times(range(ntick), jitter.astype(np.int64)), sizes)

    result = rebin_to_source_pulses(events, stride=4, reference=REFERENCE)

    assert bin_sizes(result) == list(sizes.reshape(-1, 4).sum(axis=1))
    assert_identical(
        result.coords['event_time_zero'], events.coords['event_time_zero'][::4]
    )
    np.testing.assert_array_equal(absolute_times(result), absolute_times(events))


@pytest.mark.parametrize(
    'reference',
    [
        REFERENCE - sc.scalar(7 * 3600, unit='s').to(unit='ns'),
        REFERENCE + sc.scalar(5 * 3600, unit='s').to(unit='ns'),
        REFERENCE + sc.scalar(30 * 365 * 24 * 3600, unit='s').to(unit='ns'),
        sc.epoch(unit='ns'),
    ],
    ids=['7h before', '5h after', '30y after', 'epoch'],
)
def test_rebin_with_reference_far_away(reference: sc.Variable) -> None:
    # Ticks of an integer divider of the timing clock: whole seconds are
    # multiples of 14 ticks, so the source pulses stay aligned with REFERENCE.
    events = make_events(tick_times(range(28)), sizes=np.ones(28, dtype=int))

    result = rebin_to_source_pulses(events, stride=7, reference=reference)
    expected = rebin_to_source_pulses(events, stride=7, reference=REFERENCE)

    assert_identical(result, expected)


def test_rebin_reference_in_other_unit() -> None:
    events = make_events(tick_times(range(6)), sizes=np.ones(6, dtype=int))

    result = rebin_to_source_pulses(events, stride=2, reference=REFERENCE.to(unit='s'))

    assert_identical(
        result, rebin_to_source_pulses(events, stride=2, reference=REFERENCE)
    )


def test_rebin_data_starting_mid_pulse_gives_bin_before_data() -> None:
    events = make_events(tick_times(range(2, 9)), sizes=np.ones(7, dtype=int))

    result = rebin_to_source_pulses(events, stride=3, reference=REFERENCE)

    assert bin_sizes(result) == [1, 3, 3]
    assert_identical(
        result.coords['event_time_zero'],
        sc.array(
            dims=['event_time_zero'],
            values=tick_times([0, 3, 6]),
            unit='ns',
            dtype='datetime64',
        ),
    )
    assert result.coords['event_time_zero'][0] < events.coords['event_time_zero'][0]
    np.testing.assert_array_equal(absolute_times(result), absolute_times(events))


def test_rebin_with_empty_bins() -> None:
    sizes = [0, 0, 3, 0, 0, 0, 0, 2]
    events = make_events(tick_times(range(8)), sizes=sizes)

    result = rebin_to_source_pulses(events, stride=2, reference=REFERENCE)

    assert bin_sizes(result) == [0, 3, 0, 2]
    np.testing.assert_array_equal(absolute_times(result), absolute_times(events))


def test_rebin_without_ticks_returns_input() -> None:
    events = make_events(tick_times([]), sizes=[])
    assert rebin_to_source_pulses(events, stride=2, reference=REFERENCE) is events


def test_rebin_monitor_layout_without_event_id() -> None:
    events = make_events(tick_times(range(4)), sizes=[1, 2, 3, 4], event_id=False)

    result = rebin_to_source_pulses(events, stride=2, reference=REFERENCE)

    assert bin_sizes(result) == [3, 7]
    assert set(result.bins.coords) == {'event_time_offset'}


def test_rebin_float_event_time_offset_in_ms() -> None:
    events = make_events(tick_times(range(4)), sizes=[1, 1, 1, 1], eto_dtype='int64')
    expected = rebin_to_source_pulses(events, stride=2, reference=REFERENCE)
    constituents = events.bins.constituents
    eto = constituents['data'].coords['event_time_offset']
    constituents['data'] = constituents['data'].assign_coords(
        event_time_offset=eto.to(unit='ms', dtype='float64')
    )
    events = sc.DataArray(sc.bins(**constituents), coords=events.coords)

    result = rebin_to_source_pulses(events, stride=2, reference=REFERENCE)

    result_eto = result.bins.constituents['data'].coords['event_time_offset']
    assert result_eto.unit == 'ms'
    assert result_eto.dtype == sc.DType.float64
    assert sc.allclose(
        result_eto.to(unit='ns'),
        expected.bins.constituents['data']
        .coords['event_time_offset']
        .to(dtype='float64'),
    )


def test_rebin_non_contiguous_bins() -> None:
    events = make_events(tick_times(range(6)), sizes=[1, 2, 3, 1, 2, 3])
    expected = rebin_to_source_pulses(events, stride=3, reference=REFERENCE)
    # Same bins, but the ticks are in reverse order in the event buffer.
    ticks = [events['event_time_zero', i].value for i in range(6)]
    sizes = np.array([t.sizes['event'] for t in ticks])
    end = np.cumsum(sizes[::-1])[::-1]
    reverse = sc.DataArray(
        sc.bins(
            begin=sc.array(dims=['event_time_zero'], values=end - sizes, unit=None),
            end=sc.array(dims=['event_time_zero'], values=end, unit=None),
            dim='event',
            data=sc.concat(ticks[::-1], 'event'),
        ),
        coords=events.coords,
    )
    assert_identical(reverse.bins.size(), events.bins.size())

    result = rebin_to_source_pulses(reverse, stride=3, reference=REFERENCE)

    assert bin_sizes(result) == bin_sizes(expected)
    assert_identical(
        result.coords['event_time_zero'], expected.coords['event_time_zero']
    )
    np.testing.assert_array_equal(absolute_times(result), absolute_times(events))


def test_rebin_unsorted_ticks_are_merged_only_when_adjacent() -> None:
    events = make_events(tick_times([0, 2, 1, 3]), sizes=[1, 1, 1, 1])

    result = rebin_to_source_pulses(events, stride=2, reference=REFERENCE)

    assert_identical(
        result.coords['event_time_zero'],
        sc.array(
            dims=['event_time_zero'],
            values=tick_times([0, 2, 0, 2]),
            unit='ns',
            dtype='datetime64',
        ),
    )
    np.testing.assert_array_equal(absolute_times(result), absolute_times(events))


def test_rebin_keeps_unrelated_coords_and_merges_masks() -> None:
    events = make_events(tick_times(range(6)), sizes=np.ones(6, dtype=int))
    events.coords['position'] = sc.vector([1.0, 2.0, 3.0], unit='m')
    events.masks['scalar'] = sc.scalar(False)
    events.masks['bad'] = sc.array(
        dims=['event_time_zero'], values=[False, False, False, True, False, False]
    )

    result = rebin_to_source_pulses(events, stride=2, reference=REFERENCE)

    assert_identical(result.coords['position'], events.coords['position'])
    assert_identical(result.masks['scalar'], events.masks['scalar'])
    assert_identical(
        result.masks['bad'],
        sc.array(dims=['event_time_zero'], values=[False, True, False]),
    )


def test_rebin_raises_if_coord_along_event_time_zero_cannot_be_merged() -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    events.coords['charge'] = sc.arange('event_time_zero', 4.0)
    with pytest.raises(ValueError, match='charge'):
        rebin_to_source_pulses(events, stride=2, reference=REFERENCE)


def test_rebin_raises_if_event_time_offset_overflows() -> None:
    events = make_events(tick_times(range(60)), sizes=np.ones(60, dtype=int))
    with pytest.raises(ValueError, match='does not fit'):
        rebin_to_source_pulses(events, stride=60, reference=REFERENCE)


def test_rebin_int64_event_time_offset_does_not_overflow_for_large_stride() -> None:
    events = make_events(
        tick_times(range(60)), sizes=np.ones(60, dtype=int), eto_dtype='int64'
    )
    result = rebin_to_source_pulses(events, stride=60, reference=REFERENCE)
    np.testing.assert_array_equal(absolute_times(result), absolute_times(events))


@pytest.mark.parametrize('stride', [0, -1])
def test_rebin_raises_if_stride_below_1(stride: int) -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    with pytest.raises(ValueError, match='stride'):
        rebin_to_source_pulses(events, stride=stride, reference=REFERENCE)


@pytest.mark.parametrize('stride', [2.0, True])
def test_rebin_raises_if_stride_not_integer(stride) -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    with pytest.raises(TypeError, match='stride'):
        rebin_to_source_pulses(events, stride=stride, reference=REFERENCE)


@pytest.mark.parametrize(
    'reference',
    [
        sc.scalar(0, unit='ns'),
        sc.datetimes(dims=['x'], values=[0], unit='ns'),
        np.datetime64('2026-03-01T12:00:00', 'ns'),
    ],
)
def test_rebin_raises_if_reference_not_datetime_scalar(reference) -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    with pytest.raises(ValueError, match='reference'):
        rebin_to_source_pulses(events, stride=2, reference=reference)


def test_rebin_raises_without_event_time_zero_coord() -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    events = events.drop_coords('event_time_zero')
    with pytest.raises(ValueError, match="Missing coordinate 'event_time_zero'"):
        rebin_to_source_pulses(events, stride=2, reference=REFERENCE)


def test_rebin_raises_if_event_time_zero_not_datetime() -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    events.coords['event_time_zero'] = sc.arange('event_time_zero', 4, unit='ns')
    with pytest.raises(ValueError, match='datetime64'):
        rebin_to_source_pulses(events, stride=2, reference=REFERENCE)


def test_rebin_raises_without_event_time_offset() -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    events = events.bins.drop_coords('event_time_offset')
    with pytest.raises(ValueError, match='event_time_offset'):
        rebin_to_source_pulses(events, stride=2, reference=REFERENCE)


def test_rebin_raises_for_events_grouped_by_pixel() -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    grouped = events.bins.concat().value.group('event_id')
    with pytest.raises(ValueError, match='NXevent_data layout'):
        rebin_to_source_pulses(grouped, stride=2, reference=REFERENCE)
