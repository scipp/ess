# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import dataclasses
from typing import NewType

import numpy as np
import pytest
import scipp as sc
import scippnexus as snx
from scippneutron.chopper import DiskChopper

from ess.reduce import unwrap
from ess.reduce.nexus.types import AnyRun, NeutronSourcePosition
from ess.reduce.unwrap import (
    GenericUnwrapWorkflow,
    LookupTableWorkflow,
    LtotalRange,
    SourceBounds,
)
from ess.reduce.unwrap.lut import _polygon_intersections, chopper_distance_along_beam

sl = pytest.importorskip("sciline")

Monitor0 = NewType("Monitor0", int)


def _make_workflow(wavelength_from: str = "analytical") -> sl.Pipeline:
    wf = GenericUnwrapWorkflow(
        run_types=[AnyRun],
        monitor_types=[Monitor0],
        wavelength_from=wavelength_from,
    )
    wf[unwrap.PulsePeriod[AnyRun]] = 1.0 / sc.scalar(14.0, unit="Hz")
    return wf


@pytest.mark.parametrize("detector_or_monitor", ["detector", "monitor"])
@pytest.mark.parametrize("wavelength_from", ["analytical", "simulation"])
def test_lut_workflow_computes_table(detector_or_monitor, wavelength_from):
    wf = _make_workflow(wavelength_from)
    wf[unwrap.DiskChoppers[AnyRun]] = {}
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    wf[unwrap.PulseStride[AnyRun]] = 1

    if wavelength_from == "simulation":
        wf[unwrap.NumberOfSimulatedNeutrons] = 100_000
        wf[unwrap.SimulationSeed] = 60

    lmin, lmax = sc.scalar(25.0, unit='m'), sc.scalar(35.0, unit='m')
    dres = sc.scalar(0.1, unit='m')
    tres = sc.scalar(333.0, unit='us')

    Comp = snx.NXdetector if detector_or_monitor == "detector" else Monitor0

    wf[unwrap.LtotalRange[AnyRun, Comp]] = lmin, lmax
    wf[unwrap.DistanceResolution] = dres
    wf[unwrap.TimeResolution] = tres

    table = wf.compute(unwrap.LookupTable[AnyRun, Comp])

    assert table.array.coords['distance'].min() < lmin
    assert table.array.coords['distance'].max() > lmax
    assert table.array.coords['event_time_offset'].max() == sc.scalar(
        1 / 14, unit='s'
    ).to(unit=table.array.coords['event_time_offset'].unit)
    assert sc.isclose(table.distance_resolution, dres)
    # Note that the time resolution is not exactly preserved since we want the table to
    # span exactly the frame period.
    assert sc.isclose(table.time_resolution, tres, rtol=sc.scalar(0.01))


@pytest.mark.parametrize("detector_or_monitor", ["detector", "monitor"])
@pytest.mark.parametrize("wavelength_from", ["analytical", "simulation"])
def test_lut_workflow_pulse_skipping(detector_or_monitor, wavelength_from):
    wf = _make_workflow(wavelength_from)
    wf[unwrap.DiskChoppers[AnyRun]] = {}
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    if wavelength_from == "simulation":
        wf[unwrap.NumberOfSimulatedNeutrons] = 100_000
        wf[unwrap.SimulationSeed] = 62
    wf[unwrap.PulseStride[AnyRun]] = 2

    lmin, lmax = sc.scalar(55.0, unit='m'), sc.scalar(65.0, unit='m')
    dres = sc.scalar(0.1, unit='m')
    tres = sc.scalar(250.0, unit='us')

    Comp = snx.NXdetector if detector_or_monitor == "detector" else Monitor0

    wf[unwrap.LtotalRange[AnyRun, Comp]] = lmin, lmax
    wf[unwrap.DistanceResolution] = dres
    wf[unwrap.TimeResolution] = tres

    table = wf.compute(unwrap.LookupTable[AnyRun, Comp])

    assert table.array.coords['event_time_offset'].max() == 2 * sc.scalar(
        1 / 14, unit='s'
    ).to(unit=table.array.coords['event_time_offset'].unit)


@pytest.mark.parametrize("wavelength_from", ["analytical", "simulation"])
def test_lut_workflow_non_exact_distance_range(wavelength_from):
    wf = _make_workflow(wavelength_from)
    wf[unwrap.DiskChoppers[AnyRun]] = {}
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    if wavelength_from == "simulation":
        wf[unwrap.NumberOfSimulatedNeutrons] = 100_000
        wf[unwrap.SimulationSeed] = 63
    wf[unwrap.PulseStride[AnyRun]] = 1

    lmin, lmax = sc.scalar(25.0, unit='m'), sc.scalar(35.0, unit='m')
    dres = sc.scalar(0.33, unit='m')
    tres = sc.scalar(250.0, unit='us')

    wf[unwrap.LtotalRange[AnyRun, snx.NXdetector]] = lmin, lmax
    wf[unwrap.DistanceResolution] = dres
    wf[unwrap.TimeResolution] = tres

    table = wf.compute(unwrap.LookupTable[AnyRun, snx.NXdetector])

    assert table.array.coords['distance'].min() < lmin
    assert table.array.coords['distance'].max() > lmax
    assert sc.isclose(table.distance_resolution, dres)


def _make_choppers():
    return {
        'wfm1': DiskChopper(
            axle_position=sc.vector([0, 0, 6.85], unit='m'),
            frequency=sc.scalar(-56, unit='Hz'),
            beam_position=sc.scalar(0, unit='deg'),
            phase=sc.scalar(-93.244, unit='deg'),
            slit_begin=sc.array(dims=["cutout"], values=[-1.9419, 49.5756], unit='deg'),
            slit_end=sc.array(dims=["cutout"], values=[1.9419, 55.7157], unit='deg'),
            slit_height=None,
            radius=None,
        ),
        'WFMC_2': DiskChopper(
            axle_position=sc.vector([0, 0, 7.15], unit='m'),
            frequency=sc.scalar(-56, unit='Hz'),
            beam_position=sc.scalar(0, unit='deg'),
            phase=sc.scalar(-97.128, unit='deg'),
            slit_begin=sc.array(dims=["cutout"], values=[-1.9419, 51.8318], unit='deg'),
            slit_end=sc.array(dims=["cutout"], values=[1.9419, 57.9719], unit='deg'),
            slit_height=None,
            radius=None,
        ),
        'FOC_1': DiskChopper(
            axle_position=sc.vector([0, 0, 8.4], unit='m'),
            frequency=sc.scalar(-42, unit='Hz'),
            beam_position=sc.scalar(0, unit='deg'),
            phase=sc.scalar(-81.3033, unit='deg'),
            slit_begin=sc.array(dims=["cutout"], values=[-5.1362, 42.5536], unit='deg'),
            slit_end=sc.array(dims=["cutout"], values=[5.1362, 54.2095], unit='deg'),
            slit_height=None,
            radius=None,
        ),
        'FOC_2': DiskChopper(
            axle_position=sc.vector([0, 0, 12.2], unit='m'),
            frequency=sc.scalar(-42, unit='Hz'),
            beam_position=sc.scalar(0, unit='deg'),
            phase=sc.scalar(-107.013, unit='deg'),
            slit_begin=sc.array(
                dims=["cutout"], values=[-16.3227, 53.7401], unit='deg'
            ),
            slit_end=sc.array(dims=["cutout"], values=[16.3227, 86.8303], unit='deg'),
            slit_height=None,
            radius=None,
        ),
        'FOC_5': DiskChopper(
            axle_position=sc.vector([0, 0, 33], unit='m'),
            frequency=sc.scalar(-14, unit='Hz'),
            beam_position=sc.scalar(0, unit='deg'),
            phase=sc.scalar(-82.581, unit='deg'),
            slit_begin=sc.array(
                dims=["cutout"], values=[-25.8514, 38.3239], unit='deg'
            ),
            slit_end=sc.array(dims=["cutout"], values=[25.8514, 88.4621], unit='deg'),
            slit_height=None,
            radius=None,
        ),
    }


def _single_slit_chopper(axle_position: sc.Variable) -> DiskChopper:
    return DiskChopper(
        frequency=sc.scalar(-14.0, unit='Hz'),
        beam_position=sc.scalar(0.0, unit='deg'),
        phase=sc.scalar(0.0, unit='deg'),
        axle_position=axle_position,
        slit_begin=sc.array(dims=['cutout'], values=[0.0], unit='deg'),
        slit_end=sc.array(dims=['cutout'], values=[10.0], unit='deg'),
        slit_height=sc.scalar(10.0, unit='cm'),
        radius=sc.scalar(30.0, unit='cm'),
    )


def test_chopper_distance_along_beam_projects_offset_axle_onto_beam():
    source = sc.vector([0, 0, 0], unit='m')
    # Axle sits 3 m above the beam and 10 m downstream of the source.
    axle = sc.vector([0, 3, 10], unit='m')
    distance = chopper_distance_along_beam(axle, source)
    assert sc.isclose(distance, sc.scalar(10.0, unit='m'))
    # The straight-line distance to the offset axle would overestimate this.
    assert sc.norm(axle - source) > sc.scalar(10.0, unit='m')


def test_chopper_cascade_orders_offset_axle_by_beam_projection():
    # Two closely-spaced choppers; the upstream one's axle is offset far enough
    # from the beam that ``norm(axle - source)`` (6.185 m) exceeds the downstream
    # chopper's distance (6.155 m). Ordering must follow the beam-projected
    # distance, otherwise the upstream chopper is wrongly applied last (or, for a
    # narrow distance range, never at all).
    wf = _make_workflow("analytical")
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    wf[unwrap.PulseStride[AnyRun]] = 1
    wf[unwrap.DiskChoppers[AnyRun]] = {
        'near': _single_slit_chopper(sc.vector([0, 0.7, 6.145], unit='m')),
        'far': _single_slit_chopper(sc.vector([0, 0, 6.155], unit='m')),
    }

    frames = wf.compute(unwrap.ChopperFrameSequence[AnyRun])

    distances = sorted(f.distance.to(unit='m').value for f in frames)
    assert distances == pytest.approx([0.0, 6.145, 6.155])


@pytest.mark.parametrize("detector_or_monitor", ["detector", "monitor"])
@pytest.mark.parametrize("wavelength_from", ["analytical", "simulation"])
def test_lut_workflow_computes_table_with_choppers(
    detector_or_monitor, wavelength_from
):
    wf = _make_workflow(wavelength_from)
    wf[unwrap.DiskChoppers[AnyRun]] = _make_choppers()
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    if wavelength_from == "simulation":
        wf[unwrap.NumberOfSimulatedNeutrons] = 100_000
        wf[unwrap.SimulationSeed] = 64
    wf[unwrap.PulseStride[AnyRun]] = 1

    Comp = snx.NXdetector if detector_or_monitor == "detector" else Monitor0

    wf[unwrap.LtotalRange[AnyRun, Comp]] = (
        sc.scalar(35.0, unit='m'),
        sc.scalar(65.0, unit='m'),
    )
    wf[unwrap.DistanceResolution] = sc.scalar(0.1, unit='m')
    wf[unwrap.TimeResolution] = sc.scalar(250.0, unit='us')

    table = wf.compute(unwrap.LookupTable[AnyRun, Comp])

    # At low distance, the rays are more focussed
    low_dist = table.array['distance', 2]
    eto = low_dist.coords['event_time_offset'][sc.isfinite(low_dist.data)]
    assert eto.min() > sc.scalar(1.0e4, unit="us").to(unit=eto.unit)
    assert eto.min() < sc.scalar(1.5e4, unit="us").to(unit=eto.unit)
    assert eto.max() > sc.scalar(3.3e4, unit="us").to(unit=eto.unit)
    assert eto.max() < sc.scalar(3.8e4, unit="us").to(unit=eto.unit)

    # At high distance, the rays are more spread out
    high_dist = table.array['distance', -3]
    eto = high_dist.coords['event_time_offset'][sc.isfinite(high_dist.data)]
    assert eto.min() > sc.scalar(1.7e4, unit="us").to(unit=eto.unit)
    assert eto.min() < sc.scalar(2.2e4, unit="us").to(unit=eto.unit)
    assert eto.max() > sc.scalar(6.4e4, unit="us").to(unit=eto.unit)
    assert eto.max() < sc.scalar(6.9e4, unit="us").to(unit=eto.unit)


@pytest.mark.parametrize("wavelength_from", ["analytical", "simulation"])
def test_lut_workflow_computes_table_with_choppers_full_beamline_range(wavelength_from):
    wf = _make_workflow(wavelength_from)
    wf[unwrap.DiskChoppers[AnyRun]] = _make_choppers()
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    if wavelength_from == "simulation":
        wf[unwrap.NumberOfSimulatedNeutrons] = 100_000
        wf[unwrap.SimulationSeed] = 64
    wf[unwrap.PulseStride[AnyRun]] = 1

    wf[unwrap.LtotalRange[AnyRun, snx.NXdetector]] = (
        sc.scalar(5.0, unit='m'),
        sc.scalar(65.0, unit='m'),
    )
    wf[unwrap.DistanceResolution] = sc.scalar(0.1, unit='m')
    wf[unwrap.TimeResolution] = sc.scalar(250.0, unit='us')

    table = wf.compute(unwrap.LookupTable[AnyRun, snx.NXdetector])

    # Close to source: early times and large spread
    da = table.array['distance', 2]
    eto = da.coords['event_time_offset'][sc.isfinite(da.data)]
    assert eto.min() >= sc.scalar(0.0, unit="us").to(unit=eto.unit)
    assert eto.min() < sc.scalar(1.0e3, unit="us").to(unit=eto.unit)
    assert eto.max() > sc.scalar(2.0e4, unit="us").to(unit=eto.unit)
    assert eto.max() < sc.scalar(3.0e4, unit="us").to(unit=eto.unit)

    # Just after WFM choppers, very small range
    da = table.array['distance', 27]
    eto = da.coords['event_time_offset'][sc.isfinite(da.data)]
    assert eto.min() > sc.scalar(4.0e3, unit="us").to(unit=eto.unit)
    assert eto.min() < sc.scalar(5.0e3, unit="us").to(unit=eto.unit)
    assert eto.max() > sc.scalar(7.0e3, unit="us").to(unit=eto.unit)
    assert eto.max() < sc.scalar(8.0e3, unit="us").to(unit=eto.unit)

    # Before last chopper
    da = table.array['distance', 272]
    eto = da.coords['event_time_offset'][sc.isfinite(da.data)]
    assert eto.min() > sc.scalar(9.0e3, unit="us").to(unit=eto.unit)
    assert eto.min() < sc.scalar(1.2e4, unit="us").to(unit=eto.unit)
    assert eto.max() > sc.scalar(3.1e4, unit="us").to(unit=eto.unit)
    assert eto.max() < sc.scalar(3.5e4, unit="us").to(unit=eto.unit)

    # At the top of the table
    da = table.array['distance', -3]
    eto = da.coords['event_time_offset'][sc.isfinite(da.data)]
    assert eto.min() > sc.scalar(1.7e4, unit="us").to(unit=eto.unit)
    assert eto.min() < sc.scalar(2.2e4, unit="us").to(unit=eto.unit)
    assert eto.max() > sc.scalar(6.4e4, unit="us").to(unit=eto.unit)
    assert eto.max() < sc.scalar(6.9e4, unit="us").to(unit=eto.unit)


@pytest.mark.parametrize("wavelength_from", ["analytical", "simulation"])
def test_lut_workflow_raises_for_distance_before_source(wavelength_from):
    wf = _make_workflow(wavelength_from)
    wf[unwrap.DiskChoppers[AnyRun]] = {}
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 10], unit='m')
    if wavelength_from == "simulation":
        wf[unwrap.NumberOfSimulatedNeutrons] = 100_000
        wf[unwrap.SimulationSeed] = 65
    wf[unwrap.PulseStride[AnyRun]] = 1

    # Setting the starting point at zero will make a table that would cover a range
    # from -0.2m to 65.0m
    wf[unwrap.LtotalRange[AnyRun, snx.NXdetector]] = (
        sc.scalar(0.0, unit='m'),
        sc.scalar(65.0, unit='m'),
    )
    wf[unwrap.DistanceResolution] = sc.scalar(0.1, unit='m')
    wf[unwrap.TimeResolution] = sc.scalar(250.0, unit='us')

    with pytest.raises(ValueError, match="Building the lookup table failed"):
        _ = wf.compute(unwrap.LookupTable[AnyRun, snx.NXdetector])


@pytest.mark.parametrize("detector_or_monitor", ["detector", "monitor"])
@pytest.mark.parametrize("wavelength_from", ["analytical", "simulation"])
def test_lut_workflow_computes_table_using_alias(detector_or_monitor, wavelength_from):
    # LookupTableWorkflow is an old (deprecated) alias for GenericUnwrapWorkflow
    wf = LookupTableWorkflow(
        use_simulation=(wavelength_from == "simulation"), monitor_types=[Monitor0]
    )
    wf[unwrap.PulsePeriod[AnyRun]] = 1.0 / sc.scalar(14.0, unit="Hz")
    wf[unwrap.DiskChoppers[AnyRun]] = {}
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    wf[unwrap.PulseStride[AnyRun]] = 1

    if wavelength_from == "simulation":
        wf[unwrap.NumberOfSimulatedNeutrons] = 100_000
        wf[unwrap.SimulationSeed] = 60

    lmin, lmax = sc.scalar(25.0, unit='m'), sc.scalar(35.0, unit='m')
    dres = sc.scalar(0.1, unit='m')
    tres = sc.scalar(333.0, unit='us')

    Comp = snx.NXdetector if detector_or_monitor == "detector" else Monitor0

    wf[unwrap.LtotalRange[AnyRun, Comp]] = lmin, lmax
    wf[unwrap.DistanceResolution] = dres
    wf[unwrap.TimeResolution] = tres

    table = wf.compute(unwrap.LookupTable[AnyRun, Comp])

    assert table.array.coords['distance'].min() < lmin
    assert table.array.coords['distance'].max() > lmax
    assert table.array.coords['event_time_offset'].max() == sc.scalar(
        1 / 14, unit='s'
    ).to(unit=table.array.coords['event_time_offset'].unit)
    assert sc.isclose(table.distance_resolution, dres)
    # Note that the time resolution is not exactly preserved since we want the table to
    # span exactly the frame period.
    assert sc.isclose(table.time_resolution, tres, rtol=sc.scalar(0.01))


def test_lut_workflow_guesses_pulse_stride():
    wf = _make_workflow()
    choppers = _make_choppers()
    wf[unwrap.DiskChoppers[AnyRun]] = choppers

    for i in range(1, 4):
        choppers["pulse-skipping"] = DiskChopper(
            axle_position=sc.vector([0, 0, 20], unit='m'),
            frequency=sc.scalar(-14 / i, unit='Hz'),
            beam_position=sc.scalar(0, unit='deg'),
            phase=sc.scalar(-10, unit='deg'),
            slit_begin=sc.array(dims=["cutout"], values=[0.0], unit='deg'),
            slit_end=sc.array(dims=["cutout"], values=[120.0], unit='deg'),
            slit_height=None,
            radius=None,
        )
        wf[unwrap.DiskChoppers[AnyRun]] = choppers

        assert wf.compute(unwrap.PulseStride[AnyRun]) == i


def test_lut_workflow_pulse_stride_guess_ignores_choppers_out_of_sync_with_source():
    wf = _make_workflow()
    choppers = _make_choppers()
    # 7 Hz requires a pulse stride of 2. 5 Hz is out of sync with the 14 Hz source,
    # and would give a stride of round(14 / 5) = 3, at which the 7 Hz chopper would
    # also be out of sync with the frame.
    choppers['FOC_1'] = dataclasses.replace(
        choppers['FOC_1'], frequency=sc.scalar(-7.0, unit='Hz')
    )
    choppers['FOC_2'] = dataclasses.replace(
        choppers['FOC_2'], frequency=sc.scalar(5.0, unit='Hz')
    )
    wf[unwrap.DiskChoppers[AnyRun]] = choppers

    assert wf.compute(unwrap.PulseStride[AnyRun]) == 2
    processed = wf.compute(unwrap.FrameCompatibleDiskChoppers[AnyRun])
    closed = [key for key, chopper in processed.items() if chopper.slit_begin.size == 0]
    assert closed == ['FOC_2']


@pytest.mark.parametrize("wavelength_from", ["analytical", "simulation"])
def test_lut_does_not_raise_if_no_neutrons_make_it_through(wavelength_from):
    wf = _make_workflow(wavelength_from)
    # Add a very slowly rotating chopper that will block all neutrons.
    wf[unwrap.DiskChoppers[AnyRun]] = {
        'chopper1': DiskChopper(
            axle_position=sc.vector([0, 0, -15.0], unit='m'),
            frequency=sc.scalar(0.1, unit='Hz'),
            beam_position=sc.scalar(0.0, unit='deg'),
            phase=sc.scalar(0.0, unit='rad'),
            slit_begin=sc.array(dims=['cutout'], values=[0.0], unit='deg'),
            slit_end=sc.array(dims=['cutout'], values=[90.0], unit='deg'),
            slit_height=None,
            radius=sc.scalar(0.35, unit='m'),
        )
    }
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, -25.0], unit='m')
    # Need to force the pulse stride so that it doesn't get set to a large value due to
    # the slow chopper.
    wf[unwrap.PulseStride[AnyRun]] = 1
    wf[unwrap.LtotalRange[AnyRun, snx.NXdetector]] = (
        sc.scalar(15.0, unit='m'),
        sc.scalar(30.0, unit='m'),
    )
    wf[unwrap.DistanceResolution] = sc.scalar(0.1, unit='m')
    wf[unwrap.TimeResolution] = sc.scalar(250.0, unit='us')

    if wavelength_from == "simulation":
        wf[unwrap.NumberOfSimulatedNeutrons] = 200_000
        wf[unwrap.SimulationSeed] = 66

    table = wf.compute(unwrap.LookupTable[AnyRun, snx.NXdetector])

    # Chopper is 10m from the source, LUT starts at 15m, so no neutrons should make it
    # through. The table should be full of NaNs but should not raise an error.
    assert sc.all(sc.isnan(table.array.data))


def test_analytical_lut_does_not_raise_with_degenerate_polygon():
    wf = _make_workflow("analytical")
    # This chopper is open slightly before t=0 and closes exactly at t=0. Only
    # unphysical wavelengths of 0 (infinite speed) could go through. A degenerate
    # polygon (all vertices are 0) is created from the chopper cascade, and we need to
    # ensure that this does not cause the LUT computation to fail. It should just drop
    # this polygon and return NaNs for the corresponding wavelengths.
    wf[unwrap.DiskChoppers[AnyRun]] = {
        'chopper1': DiskChopper(
            axle_position=sc.vector([0, 0, -15.0], unit='m'),
            frequency=sc.scalar(14.0, unit='Hz'),
            beam_position=sc.scalar(0.0, unit='deg'),
            phase=sc.scalar(0.0, unit='rad'),
            slit_begin=sc.array(dims=['cutout'], values=[0.0], unit='deg'),
            slit_end=sc.array(dims=['cutout'], values=[90.0], unit='deg'),
            slit_height=None,
            radius=sc.scalar(0.35, unit='m'),
        )
    }
    wf[SourceBounds] = SourceBounds(
        time=(sc.scalar(0.0, unit='ms'), sc.scalar(5.0, unit='ms')),
        wavelength=(
            sc.scalar(0.0, unit='angstrom'),  #  Min wavelength to 0
            sc.scalar(15.0, unit='angstrom'),
        ),
    )
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, -25.0], unit='m')
    wf[unwrap.PulseStride[AnyRun]] = 1
    wf[unwrap.LtotalRange[AnyRun, snx.NXdetector]] = (
        sc.scalar(15.0, unit='m'),
        sc.scalar(30.0, unit='m'),
    )
    wf[unwrap.DistanceResolution] = sc.scalar(0.1, unit='m')
    wf[unwrap.TimeResolution] = sc.scalar(250.0, unit='us')

    table = wf.compute(unwrap.LookupTable[AnyRun, snx.NXdetector])

    # Chopper is 10m from the source, LUT starts at 15m, so no neutrons should make it
    # through. The table should be full of NaNs but should not raise an error.
    assert sc.all(sc.isnan(table.array.data))


def test_analytical_lut_stores_mean_and_stddev_of_flat_source_pulse():
    # Without choppers, neutrons arriving at (distance, toa) were emitted uniformly in
    # [0, pulse_length], so their wavelength is uniform over a range of width
    # (h/m) * pulse_length / distance.
    pulse_length = sc.scalar(3.0, unit='ms')
    wf = _make_workflow("analytical")
    wf[unwrap.DiskChoppers[AnyRun]] = {}
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    wf[SourceBounds] = SourceBounds(
        time=(sc.scalar(0.0, unit='ms'), pulse_length),
        wavelength=(sc.scalar(1.0, unit='angstrom'), sc.scalar(5.0, unit='angstrom')),
    )
    wf[unwrap.LtotalRange[AnyRun, snx.NXdetector]] = (
        sc.scalar(19.0, unit='m'),
        sc.scalar(21.0, unit='m'),
    )
    table = wf.compute(unwrap.LookupTable[AnyRun, snx.NXdetector]).array

    row = table['distance', np.argmin(np.abs(table.coords['distance'].values - 20.0))]
    toa = row.coords['event_time_offset'].to(unit='ms')
    # Arrival times reached by neutrons from the whole pulse, for 1 to 5 Angstrom
    in_range = (toa > sc.scalar(10.0, unit='ms')) & (toa < sc.scalar(20.0, unit='ms'))
    row, toa = row[in_range], toa[in_range]
    distance = row.coords['distance']
    h_over_m = sc.constants.h / sc.constants.m_n
    expected_mean = (h_over_m * (toa - 0.5 * pulse_length) / distance).to(
        unit='angstrom'
    )
    expected_stddev = (h_over_m * pulse_length / distance).to(
        unit='angstrom'
    ) / np.sqrt(12.0)

    assert sc.allclose(sc.values(row.data), expected_mean, rtol=sc.scalar(1e-6))
    assert sc.allclose(
        sc.stddevs(row.data),
        sc.broadcast(expected_stddev, sizes=row.sizes),
        rtol=sc.scalar(1e-6),
    )


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_polygon_intersections_handles_uncovered_columns_without_warning():
    # Vertical lines that miss the polygon yield an all-NaN column. Reducing it
    # must produce NaN (no neutrons at that time) without emitting numpy's
    # "All-NaN slice encountered" RuntimeWarning: the suppression that warning
    # would otherwise require is process-global and not thread-safe, so it races
    # when the workflow runs under a multi-threaded scheduler. The marker turns
    # any leaked RuntimeWarning into a test failure.
    triangle = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0]])
    x = np.array([-0.5, 1.0, 2.5])  # outside, inside, outside

    center, spread = _polygon_intersections([triangle], x)

    # Columns 0 and 2 miss the polygon (all-NaN); column 1 is covered.
    np.testing.assert_array_equal(np.isnan(center), [True, False, True])
    np.testing.assert_array_equal(np.isnan(spread), [True, False, True])


def test_choppers_rotate_enough_times_to_catch_slow_neutrons():
    choppers = {
        "chopper1": DiskChopper(
            axle_position=sc.vector([0, 0, 28.4], unit='m'),
            frequency=sc.scalar(-14, unit='Hz'),
            beam_position=sc.scalar(0, unit='deg'),
            phase=sc.scalar(-112.3, unit='deg'),
            slit_begin=sc.array(dims=["cutout"], values=[-38.5], unit='deg'),
            slit_end=sc.array(dims=["cutout"], values=[38.5], unit='deg'),
            slit_height=None,
            radius=None,
        ),
        "chopper2a": DiskChopper(
            axle_position=sc.vector([0, 0, 50.9774], unit='m'),
            frequency=sc.scalar(-14, unit='Hz'),
            beam_position=sc.scalar(0, unit='deg'),
            phase=sc.scalar(194.1, unit='deg'),
            slit_begin=sc.array(dims=["cutout"], values=[-70.0], unit='deg'),
            slit_end=sc.array(dims=["cutout"], values=[70.0], unit='deg'),
            slit_height=None,
            radius=None,
        ),
        "chopper2b": DiskChopper(
            axle_position=sc.vector([0, 0, 51.0024], unit='m'),
            frequency=sc.scalar(-14, unit='Hz'),
            beam_position=sc.scalar(0, unit='deg'),
            phase=sc.scalar(168.0, unit='deg'),
            slit_begin=sc.array(dims=["cutout"], values=[-70.0], unit='deg'),
            slit_end=sc.array(dims=["cutout"], values=[70.0], unit='deg'),
            slit_height=None,
            radius=None,
        ),
    }
    wf = _make_workflow("analytical")
    wf[unwrap.DiskChoppers[AnyRun]] = choppers
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')

    frames = wf.compute(unwrap.ChopperFrameSequence[AnyRun])

    # In this configuration (based on the NMX instrument), the last frame should have
    # two subframes: a main subframe containing short wavelengths 1-5 Å and a secondary
    # subframe containing longer wavelengths 12-15 Å.
    last_frame = frames[-1]
    assert len(last_frame.subframes) == 2
    main_subframe = last_frame.subframes[0]
    secondary_subframe = last_frame.subframes[1]

    # Check the wavelength ranges for the subframes
    assert main_subframe.wavelength.min() > sc.scalar(1, unit='angstrom')
    assert main_subframe.wavelength.max() < sc.scalar(5, unit='angstrom')

    assert secondary_subframe.wavelength.min() > sc.scalar(12, unit='angstrom')
    assert secondary_subframe.wavelength.max() < sc.scalar(15, unit='angstrom')


def test_choppers_rotate_enough_times_with_slow_neutrons_to_pollute_lut():
    choppers = {
        "chopper1": DiskChopper(
            axle_position=sc.vector([0, 0, 28.4], unit='m'),
            frequency=sc.scalar(-14, unit='Hz'),
            beam_position=sc.scalar(0, unit='deg'),
            phase=sc.scalar(-112.3, unit='deg'),
            slit_begin=sc.array(dims=["cutout"], values=[-38.5], unit='deg'),
            slit_end=sc.array(dims=["cutout"], values=[38.5], unit='deg'),
            slit_height=None,
            radius=None,
        ),
        "chopper2a": DiskChopper(
            axle_position=sc.vector([0, 0, 50.9774], unit='m'),
            frequency=sc.scalar(-14, unit='Hz'),
            beam_position=sc.scalar(0, unit='deg'),
            phase=sc.scalar(194.1, unit='deg'),
            slit_begin=sc.array(dims=["cutout"], values=[-70.0], unit='deg'),
            slit_end=sc.array(dims=["cutout"], values=[70.0], unit='deg'),
            slit_height=None,
            radius=None,
        ),
        "chopper2b": DiskChopper(
            axle_position=sc.vector([0, 0, 51.0024], unit='m'),
            frequency=sc.scalar(-14, unit='Hz'),
            beam_position=sc.scalar(0, unit='deg'),
            phase=sc.scalar(168.0, unit='deg'),
            slit_begin=sc.array(dims=["cutout"], values=[-70.0], unit='deg'),
            slit_end=sc.array(dims=["cutout"], values=[70.0], unit='deg'),
            slit_height=None,
            radius=None,
        ),
    }
    wf = _make_workflow("analytical")
    wf[unwrap.DiskChoppers[AnyRun]] = choppers
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    dist = sc.scalar(157.5, unit='m')
    wf[LtotalRange[AnyRun, snx.NXdetector]] = dist, dist

    # In the center of the event time offset range, the table should be smooth, free
    # from overlap artifacts.
    eto_range = sc.scalar(10000, unit='us'), sc.scalar(60000, unit='us')

    # Using a normal wavelength range for the source pulse, we expect the choppers to
    # rotate enough times to create the main and secondary subframes in the last frame.
    # The secondary frame should travel all the way to the detector and pollute the
    # lookup table results, meaning it should have large variances.
    wf[SourceBounds] = SourceBounds(
        time=(sc.scalar(0.0, unit='ms'), sc.scalar(5.0, unit='ms')),
        wavelength=(
            sc.scalar(0.001, unit='angstrom'),
            sc.scalar(15.0, unit='angstrom'),
        ),
    )
    table = wf.compute(unwrap.LookupTable[AnyRun, snx.NXdetector])
    at_detector = table.array['distance', -1]

    assert (
        sc.variances(
            at_detector['event_time_offset', slice(eto_range[0], eto_range[1])]
        ).max()
        > sc.scalar(3.0, unit='angstrom^2')
    ).value

    # Using a narrower wavelength range for the source pulse, the secondary frame
    # should be suppressed, and the variances at the detector should be lower.
    wf[SourceBounds] = SourceBounds(
        time=(sc.scalar(0.0, unit='ms'), sc.scalar(5.0, unit='ms')),
        wavelength=(
            sc.scalar(0.001, unit='angstrom'),
            sc.scalar(10.0, unit='angstrom'),
        ),
    )
    table = wf.compute(unwrap.LookupTable[AnyRun, snx.NXdetector])
    at_detector = table.array['distance', -1]

    assert (
        sc.variances(
            at_detector['event_time_offset', slice(eto_range[0], eto_range[1])]
        ).max()
        < sc.scalar(0.1, unit='angstrom^2')
    ).value


def _transmitted_bands(
    frequency: float,
    phase: float,
    slit_begin: tuple[float, ...] = (0.0,),
    slit_end: tuple[float, ...] = (60.0,),
) -> list[tuple[float, float]]:
    """Wavelength bands [Å] transmitted by a chopper at 8 m, by default single-slit."""
    chopper = DiskChopper(
        frequency=sc.scalar(frequency, unit='Hz'),
        beam_position=sc.scalar(90.0, unit='deg'),
        phase=sc.scalar(phase, unit='deg'),
        axle_position=sc.vector([0.0, 0.0, 8.0], unit='m'),
        slit_begin=sc.array(dims=['slit'], values=list(slit_begin), unit='deg'),
        slit_end=sc.array(dims=['slit'], values=list(slit_end), unit='deg'),
    )
    wf = _make_workflow("analytical")
    wf[unwrap.DiskChoppers[AnyRun]] = {'chopper': chopper}
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    wf[SourceBounds] = SourceBounds(
        time=(sc.scalar(0.0, unit='ms'), sc.scalar(5.0, unit='ms')),
        wavelength=(sc.scalar(0.5, unit='angstrom'), sc.scalar(15.0, unit='angstrom')),
    )
    frames = wf.compute(unwrap.ChopperFrameSequence[AnyRun])
    return sorted(
        (
            round(float(s.start_wavelength.value), 3),
            round(float(s.end_wavelength.value), 3),
        )
        for s in frames[-1].subframes
    )


def test_chopper_opening_in_progress_at_pulse_start_transmits():
    # Phase 300 deg is the same physical state as -60 deg: the slit is on the beam
    # from -6 ms to 30 deg / (360 deg * 14 Hz) = 5.95 ms. The slowest neutron that
    # passes leaves at t=0, i.e., v = 8 m / 5.95 ms = 1344 m/s, i.e., 2.943 Å.
    assert _transmitted_bands(frequency=14.0, phase=300.0) == [(0.5, 2.943)]


# Phases at which the chopper transmits a band.
# For clockwise rotation, phase -120 deg - p gives the same timing as phase p
# for anticlockwise rotation.
@pytest.mark.parametrize(
    ('frequency', 'phase'),
    [
        (14.0, -60.0),
        (14.0, 0.0),
        (14.0, 100.0),
        (14.0, 300.0),
        (-14.0, -60.0),
        (-14.0, -120.0),
        (-14.0, -220.0),
        (-14.0, 300.0),
    ],
)
@pytest.mark.parametrize('turns', [-2, -1, 1, 2, 3])
def test_transmitted_bands_are_periodic_in_chopper_phase(
    frequency: float, phase: float, turns: int
) -> None:
    expected = _transmitted_bands(frequency=frequency, phase=phase)
    assert expected
    assert _transmitted_bands(frequency=frequency, phase=phase + 360.0 * turns) == (
        expected
    )


# Phases at which both slits of a two-slit chopper transmit a band.
@pytest.mark.parametrize(
    ('frequency', 'phase'),
    [
        (14.0, -60.0),
        (14.0, 120.0),
        (-14.0, -240.0),
        (-14.0, 150.0),
        (28.0, -60.0),
        (28.0, 30.0),
        (-28.0, -240.0),
        (-28.0, 300.0),
    ],
)
@pytest.mark.parametrize('turns', [-2, -1, 1, 2, 3])
def test_transmitted_bands_of_multi_slit_chopper_are_periodic_in_chopper_phase(
    frequency: float, phase: float, turns: int
) -> None:
    # Slits of different width, so that mixing up openings of the two slits
    # changes the transmitted bands.
    slits = {'slit_begin': (0.0, 180.0), 'slit_end': (40.0, 250.0)}
    expected = _transmitted_bands(frequency=frequency, phase=phase, **slits)
    assert len(expected) >= 2
    assert (
        _transmitted_bands(frequency=frequency, phase=phase + 360.0 * turns, **slits)
        == expected
    )


def test_chopper_processing_drops_choppers_with_zero_frequency():
    wf = _make_workflow("analytical")
    choppers = _make_choppers()
    wf[unwrap.DiskChoppers[AnyRun]] = choppers.copy()
    n_original = len(choppers)
    key = next(iter(choppers))

    all_processed = wf.compute(unwrap.FrameCompatibleDiskChoppers[AnyRun])
    assert len(all_processed) == n_original
    assert key in all_processed

    choppers[key] = dataclasses.replace(
        choppers[key], frequency=sc.scalar(0.0, unit='Hz')
    )

    wf[unwrap.DiskChoppers[AnyRun]] = choppers
    processed = wf.compute(unwrap.FrameCompatibleDiskChoppers[AnyRun])
    assert len(processed) == n_original - 1
    assert key not in processed


def test_chopper_processing_treats_choppers_with_bad_frequency_as_closed():
    wf = _make_workflow("analytical")
    choppers = _make_choppers()
    wf[unwrap.DiskChoppers[AnyRun]] = choppers.copy()
    n_original = len(choppers)
    key = next(iter(choppers))

    all_processed = wf.compute(unwrap.FrameCompatibleDiskChoppers[AnyRun])
    assert len(all_processed) == n_original
    assert key in all_processed

    # Set one of the choppers to have a frequency out of sync with the source (14 Hz of
    # the source is not divisible by 5 Hz).
    choppers[key] = dataclasses.replace(
        choppers[key], frequency=sc.scalar(5.0, unit='Hz')
    )
    wf[unwrap.DiskChoppers[AnyRun]] = choppers
    processed = wf.compute(unwrap.FrameCompatibleDiskChoppers[AnyRun])
    # The chopper is still there
    assert len(processed) == n_original
    assert key in processed
    # The chopper should not have any slits
    assert processed[key].slit_begin.size == 0
    assert processed[key].slit_end.size == 0


def test_chopper_processing_treats_7Hz_choppers_with_pulse_stride_1_as_closed():
    wf = _make_workflow("analytical")
    choppers = _make_choppers()
    n_original = len(choppers)
    key = list(choppers.keys())[-1]

    # Set one of the choppers to have a frequency of 7 Hz, which is not compatible with
    # a pulse stride of 1.
    choppers[key] = dataclasses.replace(
        choppers[key], frequency=sc.scalar(7.0, unit='Hz')
    )
    wf[unwrap.PulseStride[AnyRun]] = 1
    wf[unwrap.DiskChoppers[AnyRun]] = choppers
    processed = wf.compute(unwrap.FrameCompatibleDiskChoppers[AnyRun])
    # The chopper is still there
    assert len(processed) == n_original
    assert key in processed
    # The chopper should not have any slits
    assert processed[key].slit_begin.size == 0
    assert processed[key].slit_end.size == 0


@pytest.mark.parametrize("wavelength_from", ["analytical", "simulation"])
def test_lut_workflow_drops_choppers_with_zero_frequency(wavelength_from):
    wf = _make_workflow(wavelength_from)
    choppers = _make_choppers()
    choppers['FOC_1'] = dataclasses.replace(
        choppers['FOC_1'], frequency=sc.scalar(0.0, unit='Hz')
    )
    wf[unwrap.DiskChoppers[AnyRun]] = choppers
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    if wavelength_from == "simulation":
        wf[unwrap.NumberOfSimulatedNeutrons] = 100_000
        wf[unwrap.SimulationSeed] = 77

    wf[unwrap.LtotalRange[AnyRun, snx.NXdetector]] = (
        sc.scalar(35.0, unit='m'),
        sc.scalar(65.0, unit='m'),
    )
    wf[unwrap.DistanceResolution] = sc.scalar(0.1, unit='m')
    wf[unwrap.TimeResolution] = sc.scalar(250.0, unit='us')

    table = wf.compute(unwrap.LookupTable[AnyRun, snx.NXdetector])
    at_detector = table.array['distance', -1]

    assert not np.isnan(at_detector.values).all()


@pytest.mark.parametrize("wavelength_from", ["analytical", "simulation"])
def test_lut_workflow_treats_choppers_with_bad_frequency_as_closed(wavelength_from):
    wf = _make_workflow(wavelength_from)
    choppers = _make_choppers()
    # Set one of the choppers to have a frequency out of sync with the source (14 Hz of
    # the source is not divisible by 5 Hz).
    choppers['FOC_1'] = dataclasses.replace(
        choppers['FOC_1'], frequency=sc.scalar(5.0, unit='Hz')
    )
    wf[unwrap.DiskChoppers[AnyRun]] = choppers
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    if wavelength_from == "simulation":
        wf[unwrap.NumberOfSimulatedNeutrons] = 100_000
        wf[unwrap.SimulationSeed] = 78

    wf[unwrap.LtotalRange[AnyRun, snx.NXdetector]] = (
        choppers['wfm1'].axle_position.fields.z,
        choppers['FOC_5'].axle_position.fields.z,
    )
    wf[unwrap.DistanceResolution] = sc.scalar(0.1, unit='m')
    wf[unwrap.TimeResolution] = sc.scalar(250.0, unit='us')

    table = wf.compute(unwrap.LookupTable[AnyRun, snx.NXdetector])

    # Before the bad chopper, the table should have some non-NaN values.
    before_bad_chopper = table.array['distance', 1]
    assert not np.isnan(before_bad_chopper.values).all()

    # After the bad chopper, the table should be all NaNs.
    after_bad_chopper = table.array['distance', -1]
    assert np.isnan(after_bad_chopper.values).all()


@pytest.mark.parametrize("wavelength_from", ["analytical", "simulation"])
def test_lut_workflow_chopper_frequency_multiple_of_frame_period(wavelength_from):
    # Chopper settings copied from the BEER instrument at ESS. The FC1B chopper has
    # a frequency of 63 Hz which is 4.5 times the source frequency of 14 Hz, but this
    # is ok because FC2B rotates at 7 Hz, yielding a pulse stride of 2.
    params = {
        "PSC1": {
            "frequency": 168.0,
            "phase": 318.6929881679336,
            "distance": 6.450,
            "open": [0.0],
            "close": [144.0],
        },
        "PSC3": {
            "frequency": -168.0,
            "phase": -318.6929881679336,
            "distance": 7.375,
            "open": [0.0],
            "close": [144.0],
        },
        "FC1A": {
            "frequency": -14.0,
            "phase": -3.22439393604574,
            "distance": 8.283,
            "open": [0.0],
            "close": [72.0],
        },
        "FC1B": {
            "frequency": -63.0,
            "phase": -46.41910994173803,
            "distance": 8.317,
            "open": [0.0],
            "close": [180.0],
        },
        "FC2B": {
            "frequency": -7.0,
            "phase": -68.58171174285046,
            "distance": 80.025,
            "open": [0.0],
            "close": [85.0],
        },
    }
    choppers = {
        key: DiskChopper(
            frequency=ch["frequency"] * sc.Unit("Hz"),
            beam_position=sc.scalar(0.0, unit="deg"),
            phase=ch["phase"] * sc.Unit("deg"),
            axle_position=sc.vector(value=[0, 0, ch["distance"]], unit="m"),
            slit_begin=sc.array(dims=["cutout"], values=ch["open"], unit="deg"),
            slit_end=sc.array(dims=["cutout"], values=ch["close"], unit="deg"),
        )
        for key, ch in params.items()
    }

    wf = _make_workflow(wavelength_from)
    wf[unwrap.DiskChoppers[AnyRun]] = choppers
    wf[NeutronSourcePosition[AnyRun]] = sc.vector([0, 0, 0], unit='m')
    if wavelength_from == "simulation":
        wf[unwrap.NumberOfSimulatedNeutrons] = 100_000
        wf[unwrap.SimulationSeed] = 79

    wf[unwrap.LtotalRange[AnyRun, snx.NXdetector]] = (
        sc.scalar(100.0, unit='m'),
        sc.scalar(157.0, unit='m'),
    )
    wf[unwrap.DistanceResolution] = sc.scalar(0.1, unit='m')
    wf[unwrap.TimeResolution] = sc.scalar(250.0, unit='us')

    table = wf.compute(unwrap.LookupTable[AnyRun, snx.NXdetector])

    at_detector = table.array['distance', -1]
    assert not np.isnan(at_detector.values).all()
