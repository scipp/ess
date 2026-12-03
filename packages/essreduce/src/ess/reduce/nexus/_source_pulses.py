# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Source pulses at a reduced source rate, while ETZ marks every 14 Hz timing tick.

Derive which ticks carry a source pulse, and rewrite event data recorded on the
ticks to the real source pulses.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import scipp as sc

from .types import SourcePulsePattern

GRID_TOLERANCE = 0.25
"""Largest distance of a timestamp spacing from a whole number of ticks, in ticks."""

# The tick period is 1e9 / 14 ns. It is not an integer number of nanoseconds, so
# conversions between ticks and ns use the exact numerator and denominator. This
# keeps tick numbers exact even if the reference lies far from the data. Whole
# seconds are split off first so that the products cannot overflow int64.
_NS_PER_S = 1_000_000_000
_TICKS_PER_S = 14


def _round_div(num: np.ndarray, den: int) -> np.ndarray:
    """``num / den`` rounded to the nearest integer, in exact integer arithmetic."""
    return (2 * num + den) // (2 * den)


def _ticks_to_ns(ticks: np.ndarray) -> np.ndarray:
    """Duration of ``ticks`` tick periods, rounded to the nearest nanosecond."""
    seconds, rest = np.divmod(ticks, _TICKS_PER_S)
    return seconds * _NS_PER_S + _round_div(rest * _NS_PER_S, _TICKS_PER_S)


def _ns_to_ticks(ns: np.ndarray) -> np.ndarray:
    """Number of tick periods in ``ns``, rounded to the nearest integer."""
    seconds, rest = np.divmod(ns, _NS_PER_S)
    return seconds * _TICKS_PER_S + _round_div(rest * _TICKS_PER_S, _NS_PER_S)


class SourcePulseEvidence(StrEnum):
    """How :func:`derive_source_pulse_pattern` arrived at its pattern."""

    INSUFFICIENT = 'insufficient'
    """Too few timestamps to tell. One tick per pulse."""
    CONSISTENT = 'consistent'
    """The spacings agree on a number of ticks per pulse."""
    OFF_GRID = 'off_grid'
    """A spacing is not a whole number of ticks, or shorter than one tick.
    One tick per pulse."""
    NO_MAJORITY = 'no_majority'
    """Fewer than half of the spacings equal the common divisor of all spacings, so
    the spacings do not show a regular source. One tick per pulse."""

    @property
    def is_contradictory(self) -> bool:
        """Whether the timestamps contradict any pattern."""
        return self in (SourcePulseEvidence.OFF_GRID, SourcePulseEvidence.NO_MAJORITY)


@dataclass(frozen=True)
class SourcePulseEstimate:
    """Result of :func:`derive_source_pulse_pattern`."""

    pattern: SourcePulsePattern
    evidence: SourcePulseEvidence


def derive_source_pulse_pattern(
    times_ns: Sequence[int] | np.ndarray, *, min_spacings: int = 10
) -> SourcePulseEstimate:
    """Derive the source pulse pattern from timestamps of beam pulses.

    The timestamps are those of the updates of the accelerator timing PV
    ``TD-M:Ctrl-EVR-1:EvtNiAcqStCnt-I``, which counts the beam pulses sent to the
    target. Each update carries the ETZ of its pulse plus 11 ns, so the spacings of
    the updates are multiples of the source period.

    Wrongly merging ticks is worse than not merging them, so the rules fall back to
    one tick per pulse whenever the evidence is insufficient or unclear:

    - With fewer than ``min_spacings`` spacings, there is one tick per pulse.
    - A spacing farther than :data:`GRID_TOLERANCE` from a whole number of ticks,
      or shorter than one tick, contradicts any pattern: one tick per pulse.
    - The ticks per pulse are the largest number that all spacings are whole
      multiples of (their greatest common divisor in ticks). A missed pulse, e.g.,
      after a trip, is a multiple of the ticks per pulse and does not change it.
    - More than half of the spacings must equal the ticks per pulse. Otherwise the
      spacings are unclear: one tick per pulse. A few irregular pulses, e.g.,
      single shots, have spacings with an arbitrary common divisor, and would
      otherwise give an arbitrary number of ticks per pulse.
    - The reference is the newest timestamp.

    All timestamps count, so callers choose the window, e.g., the first entries of
    a log in a file, or the newest updates of a live stream.

    Parameters
    ----------
    times_ns:
        Timestamps in ns since the epoch, oldest first.
    min_spacings:
        Minimum number of spacings, i.e., one less than the number of timestamps.
        With few spacings, missed pulses can by chance make all spacings multiples
        of twice the ticks per pulse, which would merge pairs of real pulses.

    Returns
    -------
    :
        The pattern, and how it was arrived at.
    """
    if min_spacings < 1:
        raise ValueError(f"min_spacings must be at least 1, got {min_spacings}.")
    times = np.asarray(times_ns, dtype=np.int64)
    if len(times) < min_spacings + 1:
        return SourcePulseEstimate(
            SourcePulsePattern(), SourcePulseEvidence.INSUFFICIENT
        )
    spacings = np.diff(times)
    ticks = _ns_to_ticks(spacings)
    residual = spacings * _TICKS_PER_S / _NS_PER_S - ticks  # in ticks
    if np.any(ticks < 1) or np.any(np.abs(residual) > GRID_TOLERANCE):
        return SourcePulseEstimate(SourcePulsePattern(), SourcePulseEvidence.OFF_GRID)
    ticks_per_pulse = int(np.gcd.reduce(ticks))
    if 2 * np.count_nonzero(ticks == ticks_per_pulse) <= len(ticks):
        return SourcePulseEstimate(
            SourcePulsePattern(), SourcePulseEvidence.NO_MAJORITY
        )
    if ticks_per_pulse == 1:
        return SourcePulseEstimate(SourcePulsePattern(), SourcePulseEvidence.CONSISTENT)
    reference = sc.datetime(int(times[-1]), unit='ns')
    return SourcePulseEstimate(
        SourcePulsePattern(ticks_per_pulse=ticks_per_pulse, reference=reference),
        SourcePulseEvidence.CONSISTENT,
    )


def merge_ticks_to_source_pulses(
    events: sc.DataArray, *, ticks_per_pulse: int, reference: sc.Variable
) -> sc.DataArray:
    """Merge the 14 Hz ticks of event data into bins of the real source pulses.

    At a reduced source rate of ``14 / ticks_per_pulse`` Hz, ``event_time_zero``
    (ETZ) may still mark every tick of the 14 Hz timing system, with
    ``event_time_offset`` (ETO) wrapping at 1/14 s, even though only every
    ``ticks_per_pulse``-th tick carries a source pulse. This function rewrites the
    data such that ETZ marks the source pulses and ETO runs up to
    ``ticks_per_pulse / 14`` s, as if the data had been recorded at the real source
    rate.

    Each tick is assigned to a source pulse with

    .. code-block:: python

        T = 1 / 14 s
        n = round((etz - reference) / T)  # tick number relative to reference
        k = n % ticks_per_pulse           # ticks since the source pulse
        pulse = n // ticks_per_pulse

    Rounding tolerates ETZ jitter of up to half a tick period. Adjacent bins
    (ticks) of the same pulse are merged into one bin. The ETZ of the merged bin
    is the ETZ of its first tick minus ``k * T`` of that tick, rounded to the
    nanosecond. If the first tick is the source pulse itself (``k == 0``), this
    is its ETZ unchanged. Otherwise, as for data that start between two source
    pulses, the bin's ETZ precedes the data. The ETO of each event is shifted by
    the difference between the ETZ of its tick and the ETZ of its new bin, so
    ``etz + eto`` is preserved exactly for every event. The only exception is an
    integer ETO in a unit coarser than ns, where the shift is rounded to that unit.

    Parameters
    ----------
    events:
        Event data in the NXevent_data layout: binned along a single dimension
        ``'event_time_zero'``, with a dense datetime coordinate
        ``'event_time_zero'`` and an event coordinate ``'event_time_offset'``.
        This is the layout of :func:`ess.reduce.nexus.load_data` for an
        NXevent_data group, for detectors as well as event-mode monitors.
    ticks_per_pulse:
        Number of 14 Hz ticks per source pulse, i.e., ``14 Hz / source rate``.
        ``ticks_per_pulse == 1`` is a 14 Hz source and returns ``events`` unchanged.
    reference:
        ETZ of any one source pulse, as a datetime scalar. It may lie far before
        or after the data.

    Returns
    -------
    :
        Data binned along ``'event_time_zero'`` by source pulse, with ETZ in ns.
        The events share their buffers with the input, apart from the new
        ``'event_time_offset'``, which keeps the dtype and unit of the input.
        Coordinates and masks that do not depend on ``'event_time_zero'`` are
        kept as they are. A mask along ``'event_time_zero'`` masks a merged bin if
        it masks any of its ticks. Other coordinates along ``'event_time_zero'``
        cannot be merged and raise an error.

        Bins are merged only if they are adjacent. If the input contains ticks of
        one pulse that are not adjacent, e.g., when ETZ is not sorted, the output
        has several bins with the same ETZ. If the bins of the input are not
        contiguous in the event buffer, the events are copied into a contiguous
        buffer first.

    Raises
    ------
    TypeError
        If ``ticks_per_pulse`` is not an integer.
    ValueError
        If ``ticks_per_pulse < 1``, if ``reference`` is not a datetime scalar, if
        ``events`` does not have the NXevent_data layout, or if the shifted
        integer ETO does not fit into its dtype.
    """
    if isinstance(ticks_per_pulse, bool) or not isinstance(
        ticks_per_pulse, int | np.integer
    ):
        raise TypeError(f"ticks_per_pulse must be an integer, got {ticks_per_pulse!r}.")
    if ticks_per_pulse < 1:
        raise ValueError(f"ticks_per_pulse must be at least 1, got {ticks_per_pulse}.")
    if (
        not isinstance(reference, sc.Variable)
        or reference.dtype != sc.DType.datetime64
        or reference.ndim != 0
    ):
        raise ValueError(
            f"reference must be a datetime64 scalar variable, got {reference!r}."
        )
    _validate_layout(events)
    if ticks_per_pulse == 1 or events.sizes['event_time_zero'] == 0:
        return events

    if not _is_contiguous(events):
        events = events.copy()
    etz = (
        events.coords['event_time_zero'].to(unit='ns', copy=False).values.view(np.int64)
    )
    tick = _ns_to_ticks(etz - reference.to(unit='ns').value.astype(np.int64))
    pulse = tick // ticks_per_pulse
    starts_pulse = np.r_[True, pulse[1:] != pulse[:-1]]
    bin_of_tick = np.cumsum(starts_pulse) - 1
    first = np.flatnonzero(starts_pulse)  # first tick of each merged bin
    last = np.r_[first[1:] - 1, len(etz) - 1]  # last tick of each merged bin
    new_etz = etz[first] - _ticks_to_ns(tick[first] % ticks_per_pulse)

    constituents = events.bins.constituents
    begin = constituents['begin'].values
    end = constituents['end'].values
    buffer = constituents['data']
    # Bins are contiguous, so the shift of each tick fills the range of its events.
    shift = np.zeros(buffer.sizes[constituents['dim']], dtype=np.int64)
    tick_shift = etz - new_etz[bin_of_tick]
    shift[begin[0] : end[-1]] = np.repeat(tick_shift, end - begin)
    buffer = buffer.assign_coords(
        event_time_offset=_shift_event_time_offset(
            buffer.coords['event_time_offset'], shift
        )
    )

    return sc.DataArray(
        sc.bins(
            begin=sc.array(dims=['event_time_zero'], values=begin[first], unit=None),
            end=sc.array(dims=['event_time_zero'], values=end[last], unit=None),
            dim=constituents['dim'],
            data=buffer,
        ),
        coords={
            **{
                k: c
                for k, c in events.coords.items()
                if 'event_time_zero' not in c.dims
            },
            'event_time_zero': sc.array(
                dims=['event_time_zero'], values=new_etz, unit='ns', dtype='datetime64'
            ),
        },
        masks={
            k: m
            if 'event_time_zero' not in m.dims
            else sc.array(
                dims=['event_time_zero'], values=np.logical_or.reduceat(m.values, first)
            )
            for k, m in events.masks.items()
        },
    )


def _validate_layout(events: sc.DataArray) -> None:
    if events.bins is None or events.dims != ('event_time_zero',):
        raise ValueError(
            "Expected event data binned along the single dimension "
            f"'event_time_zero' (NXevent_data layout), got dims {events.dims} "
            f"({'binned' if events.bins is not None else 'dense'})."
        )
    etz = events.coords.get('event_time_zero')
    if etz is None:
        raise ValueError("Missing coordinate 'event_time_zero'.")
    if etz.dtype != sc.DType.datetime64 or etz.dims != ('event_time_zero',):
        raise ValueError(
            "Coordinate 'event_time_zero' must be a datetime64 array along "
            "'event_time_zero' "
            f"(not bin edges), got {etz!r}."
        )
    if 'event_time_offset' not in events.bins.coords:
        raise ValueError("Missing event coordinate 'event_time_offset'.")
    others = [
        k
        for k, c in events.coords.items()
        if k != 'event_time_zero' and 'event_time_zero' in c.dims
    ]
    if others:
        raise ValueError(
            f"Cannot merge coordinates {others} along 'event_time_zero'. "
            "Drop them before merging ticks to source pulses."
        )


def _is_contiguous(events: sc.DataArray) -> bool:
    constituents = events.bins.constituents
    begin = constituents['begin'].values
    end = constituents['end'].values
    return bool(np.all(begin[1:] == end[:-1]))


def _shift_event_time_offset(eto: sc.Variable, shift_ns: np.ndarray) -> sc.Variable:
    """Add ``shift_ns`` to ``eto``, keeping the dtype and unit of ``eto``.

    The shift is converted to the unit of ``eto``. For an integer dtype this
    rounds the shift if the unit is coarser than ns.
    """
    shift = sc.array(dims=eto.dims, values=shift_ns, unit='ns')
    if eto.dtype in (sc.DType.float32, sc.DType.float64):
        return eto + shift.to(unit=eto.unit, dtype=eto.dtype)
    shifted = eto.to(dtype='int64') + shift.to(unit=eto.unit, dtype='int64')
    info = np.iinfo(eto.values.dtype)
    if shifted.size > 0 and (
        shifted.max().value > info.max or shifted.min().value < info.min
    ):
        raise ValueError(
            f"Shifted event_time_offset does not fit into {eto.dtype}: range "
            f"[{shifted.min().value}, {shifted.max().value}] {eto.unit}."
        )
    return shifted.to(dtype=eto.dtype)
