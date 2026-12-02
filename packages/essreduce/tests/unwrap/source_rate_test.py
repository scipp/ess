# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Wavelength from events of a reduced-rate source, labelled on every 14 Hz tick."""

from dataclasses import replace
from typing import NewType

import numpy as np
import pytest
import scipp as sc
import scippnexus as snx

from ess.reduce import unwrap
from ess.reduce.nexus.types import (
    EmptyDetector,
    EmptyMonitor,
    LoadedNeXusData,
    NeutronSourcePosition,
    NeXusData,
    NeXusDetectorName,
    NeXusName,
    SampleRun,
    SourcePulsePattern,
)
from ess.reduce.unwrap import GenericUnwrapWorkflow, fakes

tof = pytest.importorskip("tof")

Monitor0 = NewType("Monitor0", int)

FIRST_TICK = sc.datetime('2026-03-01T12:00:00', unit='ns')
TICK_NS = 1e9 / 14


def simulate(
    choppers: dict, rate: float, npulses: int, distance: float
) -> tuple[np.ndarray, np.ndarray]:
    """Time of arrival in ns since the first pulse, and true wavelength in Å."""
    tof_choppers = []
    for name, ch in choppers.items():
        chopper = tof.Chopper.from_diskchopper(ch, name=name)
        chopper.distance = sc.norm(ch.axle_position)
        tof_choppers.append(chopper)
    model = tof.Model(
        source=tof.Source(
            facility='ess',
            neutrons=200_000,
            pulses=npulses,
            frequency=sc.scalar(rate, unit='Hz'),
            seed=1,
        ),
        choppers=tof_choppers,
        detectors=[tof.Detector(distance=sc.scalar(distance, unit='m'), name='d')],
    )
    events = model.run().detectors['d'].data.flatten(to='event')
    events = events[~events.masks['blocked_by_others']]
    return (
        events.coords['toa'].to(unit='ns').values,
        events.coords['wavelength'].to(unit='angstrom').values,
    )


def label_on_every_tick(toa_ns: np.ndarray, wavelength: np.ndarray) -> sc.DataArray:
    """NXevent_data with ETZ on every 14 Hz tick and eto wrapping at 1/14 s."""
    tick = np.floor(toa_ns / TICK_NS).astype(np.int64)
    order = np.argsort(tick, kind='stable')
    tick, toa_ns, wavelength = tick[order], toa_ns[order], wavelength[order]
    tick_ns = np.round(np.arange(tick.max() + 1) * TICK_NS).astype(np.int64)
    sizes = np.bincount(tick)
    content = sc.DataArray(
        sc.ones(dims=['event'], shape=[tick.size], unit='counts', dtype='float32'),
        coords={
            'event_time_offset': sc.array(
                dims=['event'], values=toa_ns - tick_ns[tick], unit='ns', dtype='int32'
            ),
            'event_id': sc.ones(dims=['event'], shape=[tick.size], dtype='int32'),
            'true_wavelength': sc.array(
                dims=['event'], values=wavelength, unit='angstrom'
            ),
        },
    )
    content.coords['event_id'].unit = None
    return sc.DataArray(
        sc.bins(
            begin=sc.array(
                dims=['event_time_zero'], values=np.cumsum(sizes) - sizes, unit=None
            ),
            dim='event',
            data=content,
        ),
        coords={
            'event_time_zero': FIRST_TICK
            + sc.array(dims=['event_time_zero'], values=tick_ns, unit='ns')
        },
    )


def make_workflow(
    events: sc.DataArray,
    *,
    choppers: dict,
    distance: float,
    pattern: SourcePulsePattern,
    wavelength_from: str = 'analytical',
):
    wf = GenericUnwrapWorkflow(
        run_types=[SampleRun], monitor_types=[Monitor0], wavelength_from=wavelength_from
    )
    wf[SourcePulsePattern[SampleRun]] = pattern
    wf[unwrap.DiskChoppers[SampleRun]] = choppers
    wf[NeutronSourcePosition[SampleRun]] = fakes.source_position()
    wf[unwrap.LookupTableRelativeErrorThreshold] = {
        'detector': np.inf,
        'monitor': np.inf,
    }
    if wavelength_from == 'simulation':
        wf[unwrap.NumberOfSimulatedNeutrons] = 200_000
        wf[unwrap.SimulationSeed] = 2

    ltotal = sc.scalar(distance, unit='m')
    detector_number = sc.array(dims=['detector_number'], values=[1], unit=None)
    wf[NeXusDetectorName] = 'detector'
    wf[LoadedNeXusData[snx.NXdetector, SampleRun]] = events
    wf[EmptyDetector[SampleRun]] = sc.DataArray(
        sc.zeros(sizes=detector_number.sizes, unit='counts'),
        coords={'detector_number': detector_number},
    )
    wf[unwrap.DetectorLtotal[SampleRun]] = ltotal
    wf[NeXusName[Monitor0]] = 'monitor'
    wf[LoadedNeXusData[Monitor0, SampleRun]] = events.bins.drop_coords('event_id')
    wf[EmptyMonitor[SampleRun, Monitor0]] = sc.DataArray(sc.scalar(0.0))
    wf[unwrap.MonitorLtotal[SampleRun, Monitor0]] = ltotal
    return wf


def compute_wavelength(wf, detector_or_monitor: str) -> sc.DataArray:
    if detector_or_monitor == 'detector':
        da = wf.compute(unwrap.WavelengthDetector[SampleRun])
    else:
        da = wf.compute(unwrap.WavelengthMonitor[SampleRun, Monitor0])
    return da.bins.concat().value


def assert_wavelengths_recovered(events: sc.DataArray, median_rtol: float) -> None:
    wavelength = events.coords['wavelength'].values
    truth = events.coords['true_wavelength'].values
    valid = ~np.isnan(wavelength)
    error = np.abs(wavelength[valid] - truth[valid])
    assert valid.mean() > 0.99
    assert (error > 1.0).mean() < 0.001
    assert np.median(error / truth[valid]) < median_rtol


@pytest.mark.parametrize('detector_or_monitor', ['detector', 'monitor'])
@pytest.mark.parametrize(
    ('rate', 'distance'), [(1.0, 60.0), (7.0, 30.0)], ids=['1Hz', '7Hz']
)
def test_reduced_source_rate_without_choppers(
    rate: float, distance: float, detector_or_monitor: str
) -> None:
    ticks_per_pulse = round(14 / rate)
    events = label_on_every_tick(*simulate({}, rate, npulses=2, distance=distance))
    assert events.bins.coords['event_time_offset'].max().value < TICK_NS
    # Any source pulse can serve as reference, also one hours before the data.
    reference = FIRST_TICK - sc.scalar(3 * 3600, unit='s').to(unit='ns')
    wf = make_workflow(
        events,
        choppers={},
        distance=distance,
        pattern=SourcePulsePattern(
            ticks_per_pulse=ticks_per_pulse, reference=reference
        ),
    )

    assert sc.allclose(
        wf.compute(unwrap.PulsePeriod[SampleRun]).to(unit='s'),
        sc.scalar(1 / rate, unit='s'),
    )
    assert wf.compute(unwrap.PulseStride[SampleRun]) == 1
    merged = wf.compute(NeXusData[snx.NXdetector, SampleRun])
    assert merged.bins.coords['event_time_offset'].max().value > TICK_NS
    assert_wavelengths_recovered(
        compute_wavelength(wf, detector_or_monitor), median_rtol=0.06
    )


@pytest.mark.parametrize('phase_shift', [0.0, 180.0])
@pytest.mark.parametrize('wavelength_from', ['analytical', 'simulation'])
def test_reduced_source_rate_composes_with_pulse_skipping_choppers(
    wavelength_from: str, phase_shift: float
) -> None:
    # A 7 Hz source with choppers at 7 Hz and 3.5 Hz, which transmit every other
    # source pulse. With the phase shift, the second pulse of each frame passes.
    choppers = {
        name: replace(ch, frequency=ch.frequency / 2)
        for name, ch in fakes.pulse_skipping_choppers().items()
    }
    skipping = choppers['pulse_skipping']
    choppers['pulse_skipping'] = replace(
        skipping, phase=skipping.phase + sc.scalar(phase_shift, unit='deg')
    )
    events = label_on_every_tick(
        *simulate(choppers, rate=7.0, npulses=6, distance=60.0)
    )
    wf = make_workflow(
        events,
        choppers=choppers,
        distance=60.0,
        pattern=SourcePulsePattern(ticks_per_pulse=2, reference=FIRST_TICK),
        wavelength_from=wavelength_from,
    )

    assert sc.allclose(
        wf.compute(unwrap.PulsePeriod[SampleRun]).to(unit='s'),
        sc.scalar(1 / 7, unit='s'),
    )
    assert wf.compute(unwrap.PulseStride[SampleRun]) == 2
    assert_wavelengths_recovered(compute_wavelength(wf, 'detector'), median_rtol=0.02)
