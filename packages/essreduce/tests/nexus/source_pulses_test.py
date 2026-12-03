# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import numpy as np
import pytest
import scipp as sc
from scipp.testing import assert_identical

from ess.reduce.nexus import (
    SourcePulseEvidence,
    derive_source_pulse_pattern,
    merge_ticks_to_source_pulses,
)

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


def test_merge_known_events() -> None:
    etz = tick_times(range(5))
    events = make_events(etz, sizes=[1, 2, 0, 1, 3])
    eto = events.bins.constituents['data'].coords['event_time_offset'].values.copy()

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=2, reference=REFERENCE
    )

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


@pytest.mark.parametrize('ticks_per_pulse', [2, 3, 7, 14])
def test_merge_preserves_absolute_event_time(ticks_per_pulse: int) -> None:
    rng = np.random.default_rng(ticks_per_pulse)
    ntick = 5 * ticks_per_pulse + 3
    events = make_events(
        tick_times(range(ntick)), sizes=rng.integers(0, 5, ntick), rng=rng
    )

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=ticks_per_pulse, reference=REFERENCE
    )

    np.testing.assert_array_equal(absolute_times(result), absolute_times(events))


@pytest.mark.parametrize('ticks_per_pulse', [2, 14])
def test_merge_merges_ticks_of_one_pulse_into_one_bin(ticks_per_pulse: int) -> None:
    ntick = 4 * ticks_per_pulse
    events = make_events(tick_times(range(ntick)), sizes=np.full(ntick, 2))

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=ticks_per_pulse, reference=REFERENCE
    )

    assert bin_sizes(result) == [2 * ticks_per_pulse] * 4
    assert_identical(
        result.coords['event_time_zero'],
        events.coords['event_time_zero'][::ticks_per_pulse],
    )
    eto = result.bins.constituents['data'].coords['event_time_offset']
    period_ns = ticks_per_pulse * TICK_NS
    assert eto.max().value > period_ns - TICK_NS
    assert eto.max().value < period_ns


def test_merge_with_one_tick_per_pulse_returns_input() -> None:
    events = make_events(tick_times(range(4)), sizes=[1, 2, 3, 4])
    assert (
        merge_ticks_to_source_pulses(events, ticks_per_pulse=1, reference=REFERENCE)
        is events
    )


def test_merge_does_not_modify_input_and_shares_other_event_data() -> None:
    events = make_events(tick_times(range(4)), sizes=[1, 2, 3, 4])
    original = events.copy()

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=2, reference=REFERENCE
    )

    assert_identical(events, original)
    assert np.shares_memory(
        result.bins.constituents['data'].coords['event_id'].values,
        events.bins.constituents['data'].coords['event_id'].values,
    )


def test_merge_tolerates_jitter_up_to_almost_half_a_tick() -> None:
    rng = np.random.default_rng(7)
    ntick = 40
    jitter = rng.uniform(-0.49, 0.49, ntick) * TICK_NS
    jitter[:2] = [-0.49 * TICK_NS, 0.49 * TICK_NS]
    sizes = rng.integers(1, 4, ntick)
    events = make_events(tick_times(range(ntick), jitter.astype(np.int64)), sizes)

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=4, reference=REFERENCE
    )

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
def test_merge_with_reference_far_away(reference: sc.Variable) -> None:
    # Ticks of an integer divider of the timing clock: whole seconds are
    # multiples of 14 ticks, so the source pulses stay aligned with REFERENCE.
    events = make_events(tick_times(range(28)), sizes=np.ones(28, dtype=int))

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=7, reference=reference
    )
    expected = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=7, reference=REFERENCE
    )

    assert_identical(result, expected)


def test_merge_reference_in_other_unit() -> None:
    events = make_events(tick_times(range(6)), sizes=np.ones(6, dtype=int))

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=2, reference=REFERENCE.to(unit='s')
    )

    assert_identical(
        result,
        merge_ticks_to_source_pulses(events, ticks_per_pulse=2, reference=REFERENCE),
    )


def test_merge_data_starting_mid_pulse_gives_bin_before_data() -> None:
    events = make_events(tick_times(range(2, 9)), sizes=np.ones(7, dtype=int))

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=3, reference=REFERENCE
    )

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


def test_merge_with_empty_bins() -> None:
    sizes = [0, 0, 3, 0, 0, 0, 0, 2]
    events = make_events(tick_times(range(8)), sizes=sizes)

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=2, reference=REFERENCE
    )

    assert bin_sizes(result) == [0, 3, 0, 2]
    np.testing.assert_array_equal(absolute_times(result), absolute_times(events))


def test_merge_without_ticks_returns_input() -> None:
    events = make_events(tick_times([]), sizes=[])
    assert (
        merge_ticks_to_source_pulses(events, ticks_per_pulse=2, reference=REFERENCE)
        is events
    )


def test_merge_monitor_layout_without_event_id() -> None:
    events = make_events(tick_times(range(4)), sizes=[1, 2, 3, 4], event_id=False)

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=2, reference=REFERENCE
    )

    assert bin_sizes(result) == [3, 7]
    assert set(result.bins.coords) == {'event_time_offset'}


def test_merge_float_event_time_offset_in_ms() -> None:
    events = make_events(tick_times(range(4)), sizes=[1, 1, 1, 1], eto_dtype='int64')
    expected = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=2, reference=REFERENCE
    )
    constituents = events.bins.constituents
    eto = constituents['data'].coords['event_time_offset']
    constituents['data'] = constituents['data'].assign_coords(
        event_time_offset=eto.to(unit='ms', dtype='float64')
    )
    events = sc.DataArray(sc.bins(**constituents), coords=events.coords)

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=2, reference=REFERENCE
    )

    result_eto = result.bins.constituents['data'].coords['event_time_offset']
    assert result_eto.unit == 'ms'
    assert result_eto.dtype == sc.DType.float64
    assert sc.allclose(
        result_eto.to(unit='ns'),
        expected.bins.constituents['data']
        .coords['event_time_offset']
        .to(dtype='float64'),
    )


def test_merge_non_contiguous_bins() -> None:
    events = make_events(tick_times(range(6)), sizes=[1, 2, 3, 1, 2, 3])
    expected = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=3, reference=REFERENCE
    )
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

    result = merge_ticks_to_source_pulses(
        reverse, ticks_per_pulse=3, reference=REFERENCE
    )

    assert bin_sizes(result) == bin_sizes(expected)
    assert_identical(
        result.coords['event_time_zero'], expected.coords['event_time_zero']
    )
    np.testing.assert_array_equal(absolute_times(result), absolute_times(events))


def test_merge_unsorted_ticks_are_merged_only_when_adjacent() -> None:
    events = make_events(tick_times([0, 2, 1, 3]), sizes=[1, 1, 1, 1])

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=2, reference=REFERENCE
    )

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


def test_merge_keeps_unrelated_coords_and_merges_masks() -> None:
    events = make_events(tick_times(range(6)), sizes=np.ones(6, dtype=int))
    events.coords['position'] = sc.vector([1.0, 2.0, 3.0], unit='m')
    events.masks['scalar'] = sc.scalar(False)
    events.masks['bad'] = sc.array(
        dims=['event_time_zero'], values=[False, False, False, True, False, False]
    )

    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=2, reference=REFERENCE
    )

    assert_identical(result.coords['position'], events.coords['position'])
    assert_identical(result.masks['scalar'], events.masks['scalar'])
    assert_identical(
        result.masks['bad'],
        sc.array(dims=['event_time_zero'], values=[False, True, False]),
    )


def test_merge_raises_if_coord_along_event_time_zero_cannot_be_merged() -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    events.coords['charge'] = sc.arange('event_time_zero', 4.0)
    with pytest.raises(ValueError, match='charge'):
        merge_ticks_to_source_pulses(events, ticks_per_pulse=2, reference=REFERENCE)


def test_merge_raises_if_event_time_offset_overflows() -> None:
    events = make_events(tick_times(range(60)), sizes=np.ones(60, dtype=int))
    with pytest.raises(ValueError, match='does not fit'):
        merge_ticks_to_source_pulses(events, ticks_per_pulse=60, reference=REFERENCE)


def test_merge_int64_event_time_offset_does_not_overflow_for_many_ticks_per_pulse() -> (
    None
):
    events = make_events(
        tick_times(range(60)), sizes=np.ones(60, dtype=int), eto_dtype='int64'
    )
    result = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=60, reference=REFERENCE
    )
    np.testing.assert_array_equal(absolute_times(result), absolute_times(events))


@pytest.mark.parametrize('ticks_per_pulse', [0, -1])
def test_merge_raises_if_ticks_per_pulse_below_1(ticks_per_pulse: int) -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    with pytest.raises(ValueError, match='ticks_per_pulse'):
        merge_ticks_to_source_pulses(
            events, ticks_per_pulse=ticks_per_pulse, reference=REFERENCE
        )


@pytest.mark.parametrize('ticks_per_pulse', [2.0, True])
def test_merge_raises_if_ticks_per_pulse_not_integer(ticks_per_pulse) -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    with pytest.raises(TypeError, match='ticks_per_pulse'):
        merge_ticks_to_source_pulses(
            events, ticks_per_pulse=ticks_per_pulse, reference=REFERENCE
        )


@pytest.mark.parametrize(
    'reference',
    [
        sc.scalar(0, unit='ns'),
        sc.datetimes(dims=['x'], values=[0], unit='ns'),
        np.datetime64('2026-03-01T12:00:00', 'ns'),
    ],
)
def test_merge_raises_if_reference_not_datetime_scalar(reference) -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    with pytest.raises(ValueError, match='reference'):
        merge_ticks_to_source_pulses(events, ticks_per_pulse=2, reference=reference)


def test_merge_raises_without_event_time_zero_coord() -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    events = events.drop_coords('event_time_zero')
    with pytest.raises(ValueError, match="Missing coordinate 'event_time_zero'"):
        merge_ticks_to_source_pulses(events, ticks_per_pulse=2, reference=REFERENCE)


def test_merge_raises_if_event_time_zero_not_datetime() -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    events.coords['event_time_zero'] = sc.arange('event_time_zero', 4, unit='ns')
    with pytest.raises(ValueError, match='datetime64'):
        merge_ticks_to_source_pulses(events, ticks_per_pulse=2, reference=REFERENCE)


def test_merge_raises_without_event_time_offset() -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    events = events.bins.drop_coords('event_time_offset')
    with pytest.raises(ValueError, match='event_time_offset'):
        merge_ticks_to_source_pulses(events, ticks_per_pulse=2, reference=REFERENCE)


def test_merge_raises_for_events_grouped_by_pixel() -> None:
    events = make_events(tick_times(range(4)), sizes=np.ones(4, dtype=int))
    grouped = events.bins.concat().value.group('event_id')
    with pytest.raises(ValueError, match='NXevent_data layout'):
        merge_ticks_to_source_pulses(grouped, ticks_per_pulse=2, reference=REFERENCE)


def pv_times(ticks, jitter_ns=None) -> np.ndarray:
    """Timestamps of the timing PV, 11 ns after the ETZ of the ``ticks``."""
    return tick_times(ticks, jitter_ns) + 11


@pytest.mark.parametrize(('rate', 'ticks_per_pulse'), [(1, 14), (7, 2), (14, 1)])
def test_derive_ticks_per_pulse_of_regular_source(
    rate: int, ticks_per_pulse: int
) -> None:
    times = pv_times(np.arange(12) * ticks_per_pulse)
    estimate = derive_source_pulse_pattern(times)
    assert estimate.evidence == SourcePulseEvidence.CONSISTENT
    assert estimate.pattern.ticks_per_pulse == ticks_per_pulse
    assert sc.allclose(estimate.pattern.period, sc.scalar(1 / rate, unit='s'))


def test_derive_reference_is_newest_timestamp() -> None:
    times = pv_times(np.arange(12) * 14)
    pattern = derive_source_pulse_pattern(times).pattern
    assert_identical(pattern.reference, sc.datetime(int(times[-1]), unit='ns'))


def test_derive_one_tick_per_pulse_has_no_reference() -> None:
    pattern = derive_source_pulse_pattern(pv_times(range(12))).pattern
    assert pattern.ticks_per_pulse == 1
    assert pattern.reference is None


def test_derive_ignores_missed_pulses() -> None:
    spacings = np.tile([14, 28, 14, 70, 14], 2)
    times = pv_times(np.cumsum([0, *spacings]))
    estimate = derive_source_pulse_pattern(times)
    assert estimate.evidence == SourcePulseEvidence.CONSISTENT
    assert estimate.pattern.ticks_per_pulse == 14


@pytest.mark.parametrize(
    ('n_single', 'evidence', 'ticks_per_pulse'),
    [
        (51, SourcePulseEvidence.CONSISTENT, 14),
        (50, SourcePulseEvidence.NO_MAJORITY, 1),
    ],
)
def test_derive_at_1Hz_needs_majority_of_spacings_without_missed_pulse(
    n_single: int, evidence: SourcePulseEvidence, ticks_per_pulse: int
) -> None:
    # 100 spacings, ``n_single`` of them a single pulse period (14 ticks) and the
    # others one or two missed pulses. With too many missed pulses, the pattern
    # cannot be told from irregular pulses.
    missed = np.tile([28, 42], 50)[: 100 - n_single]
    spacings = np.concatenate([np.full(n_single, 14), missed])
    estimate = derive_source_pulse_pattern(pv_times(np.cumsum([0, *spacings])))
    assert estimate.evidence == evidence
    assert estimate.pattern.ticks_per_pulse == ticks_per_pulse


def test_derive_ignores_missed_pulses_at_14Hz() -> None:
    estimate = derive_source_pulse_pattern(
        pv_times(np.cumsum([0, *np.tile([1, 1, 2, 1], 3)]))
    )
    assert estimate.evidence == SourcePulseEvidence.CONSISTENT
    assert estimate.pattern.ticks_per_pulse == 1


def test_derive_tolerates_jitter_of_a_few_ms() -> None:
    jitter = np.tile([0, 3, -3, 2, -2, 3], 2) * 1_000_000
    times = pv_times(np.arange(12) * 2, jitter_ns=jitter)
    estimate = derive_source_pulse_pattern(times)
    assert estimate.evidence == SourcePulseEvidence.CONSISTENT
    assert estimate.pattern.ticks_per_pulse == 2


def test_derive_falls_back_to_one_tick_per_pulse_if_a_spacing_is_off_grid() -> None:
    times = pv_times(np.arange(12) * 14)
    times[3] += int(TICK_NS / 3)
    estimate = derive_source_pulse_pattern(times)
    assert estimate.evidence == SourcePulseEvidence.OFF_GRID
    assert estimate.evidence.is_contradictory
    assert estimate.pattern.ticks_per_pulse == 1


@pytest.mark.parametrize(
    'ticks',
    [
        [0, 14, 14, *range(28, 28 + 14 * 9, 14)],
        [0, 14, 28, 21, *range(35, 35 + 14 * 8, 14)],
    ],
)
def test_derive_falls_back_to_one_tick_per_pulse_if_a_spacing_is_shorter_than_a_tick(
    ticks: list[int],
) -> None:
    estimate = derive_source_pulse_pattern(pv_times(ticks))
    assert estimate.evidence == SourcePulseEvidence.OFF_GRID
    assert estimate.pattern.ticks_per_pulse == 1


def test_derive_uses_all_timestamps() -> None:
    times = pv_times(np.arange(12) * 14)
    times[0] -= int(TICK_NS / 2)
    estimate = derive_source_pulse_pattern(times)
    assert estimate.evidence == SourcePulseEvidence.OFF_GRID


def test_derive_falls_back_to_one_tick_per_pulse_without_majority_of_single_ticks() -> (
    None
):
    estimate = derive_source_pulse_pattern(
        pv_times(np.cumsum([0, *np.tile([2, 3], 5)]))
    )
    assert estimate.evidence == SourcePulseEvidence.NO_MAJORITY
    assert estimate.evidence.is_contradictory
    assert estimate.pattern.ticks_per_pulse == 1


@pytest.mark.parametrize(
    'spacings', [[2, 3, 2, 3], [4, 6, 10], [14, 28, 42], [2310, 1890, 3024]]
)
def test_derive_falls_back_without_majority_of_spacings_equal_to_common_divisor(
    spacings: list[int],
) -> None:
    # E.g., a few isolated pulses, whose spacings share an arbitrary divisor.
    spacings = np.tile(spacings, 12 // len(spacings) + 1)
    estimate = derive_source_pulse_pattern(pv_times(np.cumsum([0, *spacings])))
    assert estimate.evidence == SourcePulseEvidence.NO_MAJORITY
    assert estimate.pattern.ticks_per_pulse == 1


@pytest.mark.parametrize('count', [0, 1, 9, 10])
def test_derive_falls_back_to_one_tick_per_pulse_with_too_few_spacings(
    count: int,
) -> None:
    estimate = derive_source_pulse_pattern(pv_times(np.arange(count) * 14))
    assert estimate.evidence == SourcePulseEvidence.INSUFFICIENT
    assert not estimate.evidence.is_contradictory
    assert estimate.pattern.ticks_per_pulse == 1


def test_derive_with_custom_min_spacings() -> None:
    times = pv_times([0, 14])
    assert derive_source_pulse_pattern(times).pattern.ticks_per_pulse == 1
    assert (
        derive_source_pulse_pattern(times, min_spacings=1).pattern.ticks_per_pulse == 14
    )
    estimate = derive_source_pulse_pattern(
        pv_times(np.arange(12) * 14), min_spacings=12
    )
    assert estimate.evidence == SourcePulseEvidence.INSUFFICIENT


def test_derive_raises_if_min_spacings_below_1() -> None:
    with pytest.raises(ValueError, match='min_spacings'):
        derive_source_pulse_pattern(pv_times([0, 14]), min_spacings=0)


def test_derive_with_leading_cached_entry_long_before_the_run() -> None:
    # The file writer records the value cached from before the run, here from a
    # pulse of the same pattern three hours earlier.
    three_hours = 3 * 3600 * 14
    times = pv_times([-three_hours, *(np.arange(12) * 14)])
    estimate = derive_source_pulse_pattern(times)
    assert estimate.evidence == SourcePulseEvidence.CONSISTENT
    assert estimate.pattern.ticks_per_pulse == 14
    assert_identical(estimate.pattern.reference, sc.datetime(int(times[-1]), unit='ns'))


@pytest.mark.parametrize('offset', [5, 2, 7])
def test_derive_with_leading_cached_entry_off_the_pattern_falls_back(
    offset: int,
) -> None:
    # The beam restarted on other ticks after the cached entry. The common divisor
    # of all spacings is then gcd(offset, 14), which is above one for offset 2 or 7.
    times = pv_times([-3 * 3600 * 14 - offset, *(np.arange(12) * 14)])
    estimate = derive_source_pulse_pattern(times)
    assert estimate.evidence == SourcePulseEvidence.NO_MAJORITY
    assert estimate.pattern.ticks_per_pulse == 1


def test_derived_pattern_merges_ticks_to_source_pulses() -> None:
    pattern = derive_source_pulse_pattern(pv_times(np.arange(12) * 2)).pattern
    events = make_events(tick_times(range(24)), sizes=np.ones(24, dtype=int))
    merged = merge_ticks_to_source_pulses(
        events, ticks_per_pulse=pattern.ticks_per_pulse, reference=pattern.reference
    )
    assert bin_sizes(merged) == [2] * 12
    assert np.array_equal(
        merged.coords['event_time_zero'].values.view(np.int64),
        tick_times(np.arange(12) * 2),
    )
