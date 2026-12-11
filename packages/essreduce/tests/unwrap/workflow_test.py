# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
from typing import NewType

import h5py
import numpy as np
import pytest
import sciline
import scipp as sc
import scippnexus as snx
from scipp.testing import assert_identical

from ess.reduce import unwrap
from ess.reduce.nexus.types import (
    DiskChoppers,
    EmptyDetector,
    EmptyMonitor,
    Filename,
    NeutronSourcePosition,
    NeXusData,
    NeXusDetectorName,
    NeXusName,
    Position,
    RawDetector,
    SampleRun,
    SourcePulsePattern,
)
from ess.reduce.nexus.workflow import SOURCE_PULSE_LOG
from ess.reduce.unwrap import (
    FrameUnwrapBackend,
    GenericUnwrapWorkflow,
    fakes,
    simulate_chopper_cascade_using_tof,
)
from ess.reduce.unwrap.types import KeepEventTimeOffset

sl = pytest.importorskip("sciline")

Monitor0 = NewType("Monitor0", int)


def test_GenericUnwrapWorkflow_defaults_to_numba_backend():
    wf = GenericUnwrapWorkflow(run_types=[SampleRun], monitor_types=[])

    assert wf.compute(FrameUnwrapBackend) == FrameUnwrapBackend.numba


def _make_workflow(
    wavelength_from,
    *,
    backend: FrameUnwrapBackend = FrameUnwrapBackend.numba,
    keep_event_time_offset=False,
) -> sciline.Pipeline:
    sizes = {'detector_number': 10}
    detector_geometry = sc.DataArray(
        data=sc.ones(sizes=sizes),
        coords={
            "position": sc.spatial.as_vectors(
                sc.zeros(sizes=sizes, unit='m'),
                sc.zeros(sizes=sizes, unit='m'),
                sc.linspace("detector_number", 79, 81, 10, unit='m'),
            ),
            "detector_number": sc.array(
                dims=["detector_number"], values=np.arange(10), unit=None
            ),
        },
    )

    detector_events = sc.DataArray(
        data=sc.ones(dims=["event"], shape=[1000]),
        coords={
            "event_time_offset": sc.linspace(
                "event", 0.0, 1000.0 / 14, num=1000, unit="ms"
            ).to(unit="ns"),
            "event_id": sc.array(
                dims=["event"], values=np.arange(1000) % 10, unit=None
            ),
        },
    )
    detector_data = sc.DataArray(
        sc.bins(
            begin=sc.array(dims=["pulse"], values=[0], unit=None),
            data=detector_events,
            dim="event",
        )
    )

    monitor_geometry = sc.DataArray(
        data=sc.scalar(0.0), coords={"position": sc.vector([0, 0, 75], unit='m')}
    )

    monitor_data = sc.DataArray(
        data=sc.ones(sizes={'time': 10})
        * sc.arange("frame_time", 0, 300, unit='counts'),
        coords={
            "time": sc.array(dims=["time"], values=np.arange(10), unit=None),
            "frame_time": sc.linspace("frame_time", 0, 71, 301, unit='ms'),
        },
    )

    wf = GenericUnwrapWorkflow(
        run_types=[SampleRun],
        monitor_types=[Monitor0],
        wavelength_from=wavelength_from,
    )
    wf[FrameUnwrapBackend] = backend
    wf[NeXusDetectorName] = "detector"
    wf[NeXusName[Monitor0]] = "monitor"
    wf[unwrap.LookupTableRelativeErrorThreshold] = {
        'detector': np.inf,
        'monitor': np.inf,
    }
    wf[EmptyDetector[SampleRun]] = detector_geometry
    wf[NeXusData[snx.NXdetector, SampleRun]] = detector_data
    wf[EmptyMonitor[SampleRun, Monitor0]] = monitor_geometry
    wf[NeXusData[Monitor0, SampleRun]] = monitor_data
    wf[SourcePulsePattern[SampleRun]] = SourcePulsePattern()
    wf[Position[snx.NXsample, SampleRun]] = sc.vector([0, 0, 77], unit='m')
    wf[NeutronSourcePosition[SampleRun]] = fakes.source_position()
    wf[DiskChoppers[SampleRun]] = fakes.psc_choppers()
    wf[KeepEventTimeOffset] = keep_event_time_offset

    return wf


@pytest.fixture(scope="module")
def simulation_results_psc_choppers():
    return simulate_chopper_cascade_using_tof(
        choppers=fakes.psc_choppers(),
        source_position=fakes.source_position(),
        neutrons=1e6,
        pulse_period=1.0 / sc.scalar(14.0, unit="Hz"),
        pulse_stride=1,
        seed=333,
        facility="ess",
        wmin=None,
        wmax=None,
    )


@pytest.mark.parametrize("wavelength_from", ["simulation", "analytical"])
@pytest.mark.parametrize("detector_or_monitor", ["detector", "monitor"])
@pytest.mark.parametrize("backend", ["numba", "scipy"])
def test_GenericUnwrapWorkflow_computes_wavelength(
    wavelength_from, detector_or_monitor, backend, simulation_results_psc_choppers
):
    wf = _make_workflow(wavelength_from=wavelength_from, backend=backend)

    if wavelength_from == "simulation":
        wf[unwrap.SimulationResults[SampleRun]] = simulation_results_psc_choppers

    if detector_or_monitor == "monitor":
        wavs = wf.compute(unwrap.WavelengthMonitor[SampleRun, Monitor0])
        assert 'wavelength' in wavs.coords
    else:
        wavs = wf.compute(unwrap.WavelengthDetector[SampleRun])
        assert 'wavelength' in wavs.bins.coords


@pytest.mark.parametrize("keep_event_time_offset", [False, True])
def test_GenericUnwrapWorkflow_optionally_keeps_event_time_offset(
    keep_event_time_offset,
):
    wf = _make_workflow(
        wavelength_from="analytical",
        keep_event_time_offset=keep_event_time_offset,
    )

    raw = wf.compute(RawDetector[SampleRun])
    wavs = wf.compute(unwrap.WavelengthDetector[SampleRun])

    if keep_event_time_offset:
        assert_identical(
            wavs.bins.coords['event_time_offset'],
            raw.bins.coords['event_time_offset'],
        )
    else:
        assert 'event_time_offset' not in wavs.bins.coords


@pytest.mark.parametrize("wavelength_from", ["simulation", "analytical"])
def test_GenericUnwrapWorkflow_makes_different_luts_for_detector_and_monitor(
    wavelength_from, simulation_results_psc_choppers
):
    wf = _make_workflow(wavelength_from=wavelength_from)
    if wavelength_from == "simulation":
        wf[unwrap.SimulationResults[SampleRun]] = simulation_results_psc_choppers

    det_table = wf.compute(unwrap.LookupTable[SampleRun, snx.NXdetector])
    mon_table = wf.compute(unwrap.LookupTable[SampleRun, Monitor0])

    assert det_table.array.sizes['distance'] != mon_table.array.sizes['distance']
    assert (
        det_table.array.sizes['event_time_offset']
        == mon_table.array.sizes['event_time_offset']
    )


@pytest.mark.parametrize("wavelength_from", ["simulation", "analytical"])
def test_GenericUnwrapWorkflow_with_lut_from_file(
    wavelength_from, tmp_path: pytest.TempPathFactory, simulation_results_psc_choppers
):
    wf = _make_workflow(wavelength_from=wavelength_from)

    if wavelength_from == "simulation":
        wf[unwrap.SimulationResults[SampleRun]] = simulation_results_psc_choppers

    wf[unwrap.LtotalRange[SampleRun, snx.NXdetector]] = (
        sc.scalar(75.0, unit="m"),
        sc.scalar(85.0, unit="m"),
    )
    lut = wf.compute(unwrap.LookupTable[SampleRun, snx.NXdetector])
    lut.save_hdf5(filename=tmp_path / "lut.h5")

    wf_from_file = _make_workflow(wavelength_from="file")
    wf_from_file[unwrap.LookupTableFilename[SampleRun, snx.NXdetector]] = (
        tmp_path / "lut.h5"
    ).as_posix()

    loaded_lut = wf_from_file.compute(unwrap.LookupTable[SampleRun, snx.NXdetector])
    assert_identical(lut.array, loaded_lut.array)
    assert_identical(lut.pulse_period, loaded_lut.pulse_period)
    assert lut.pulse_stride == loaded_lut.pulse_stride
    assert_identical(lut.distance_resolution, loaded_lut.distance_resolution)
    assert_identical(lut.time_resolution, loaded_lut.time_resolution)
    assert_identical(lut.choppers, loaded_lut.choppers)

    detector = wf_from_file.compute(unwrap.WavelengthDetector[SampleRun])
    assert 'wavelength' in detector.bins.coords


@pytest.mark.parametrize("wavelength_from", ["simulation", "analytical"])
def test_GenericUnwrapWorkflow_with_lut_from_file_old_format(
    wavelength_from, tmp_path: pytest.TempPathFactory, simulation_results_psc_choppers
):
    wf = _make_workflow(wavelength_from=wavelength_from)

    if wavelength_from == "simulation":
        wf[unwrap.SimulationResults[SampleRun]] = simulation_results_psc_choppers

    wf[unwrap.LtotalRange[SampleRun, snx.NXdetector]] = (
        sc.scalar(75.0, unit="m"),
        sc.scalar(85.0, unit="m"),
    )
    lut = wf.compute(unwrap.LookupTable[SampleRun, snx.NXdetector])
    old_lut = sc.DataArray(
        data=lut.array.data,
        coords={
            "distance": lut.array.coords["distance"],
            "event_time_offset": lut.array.coords["event_time_offset"],
            "pulse_period": lut.pulse_period,
            "pulse_stride": sc.scalar(lut.pulse_stride, unit=None),
            "distance_resolution": lut.distance_resolution,
            "time_resolution": lut.time_resolution,
        },
    )
    old_lut.save_hdf5(filename=tmp_path / "lut.h5")

    wf_from_file = _make_workflow(wavelength_from="file")
    wf_from_file[unwrap.LookupTableFilename[SampleRun, snx.NXdetector]] = (
        tmp_path / "lut.h5"
    ).as_posix()
    loaded_lut = wf_from_file.compute(unwrap.LookupTable[SampleRun, snx.NXdetector])
    assert_identical(lut.array, loaded_lut.array)
    assert_identical(lut.pulse_period, loaded_lut.pulse_period)
    assert lut.pulse_stride == loaded_lut.pulse_stride
    assert_identical(lut.distance_resolution, loaded_lut.distance_resolution)
    assert_identical(lut.time_resolution, loaded_lut.time_resolution)
    assert loaded_lut.choppers is None  # No chopper info in old format

    detector = wf_from_file.compute(unwrap.WavelengthDetector[SampleRun])
    assert 'wavelength' in detector.bins.coords


def _save_lut(filename, pulse_period: sc.Variable) -> None:
    unwrap.LookupTable(
        array=sc.DataArray(
            sc.zeros(sizes={'distance': 2, 'event_time_offset': 2}, unit='angstrom'),
            coords={
                'distance': sc.array(dims=['distance'], values=[0.0, 1.0], unit='m'),
                'event_time_offset': sc.concat(
                    [0.0 * pulse_period, pulse_period], 'event_time_offset'
                ),
            },
        ),
        pulse_period=pulse_period,
        pulse_stride=1,
        distance_resolution=sc.scalar(1.0, unit='m'),
        time_resolution=sc.scalar(1.0, unit='ms'),
    ).save_hdf5(filename)


REFERENCE = sc.datetime('2026-03-01T12:00:00', unit='ns')


def _write_source_pulse_log(filename, times_ns: np.ndarray) -> None:
    """NeXus file with only the timing log of the source."""
    with h5py.File(filename, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        instrument = entry.create_group('instrument')
        instrument.attrs['NX_class'] = 'NXinstrument'
        source = instrument.create_group('source')
        source.attrs['NX_class'] = 'NXsource'
        log = source.create_group(SOURCE_PULSE_LOG)
        log.attrs['NX_class'] = 'NXlog'
        log['time'] = times_ns
        log['time'].attrs.update(units='ns', start='1970-01-01T00:00:00Z')
        log['value'] = np.arange(len(times_ns))


def test_GenericUnwrapWorkflow_pulse_period_from_file(
    tmp_path: pytest.TempPathFactory,
):
    start = REFERENCE.value.astype(np.int64)
    _write_source_pulse_log(
        tmp_path / "run.nxs", start + np.arange(12) * 1_000_000_000 + 11
    )
    # The pattern is loaded by the NeXus workflow, independent of wavelength_from.
    wf = GenericUnwrapWorkflow(
        run_types=[SampleRun], monitor_types=[], wavelength_from="analytical"
    )
    wf[Filename[SampleRun]] = tmp_path / "run.nxs"
    assert sc.allclose(
        wf.compute(unwrap.PulsePeriod[SampleRun]).to(unit='s'),
        sc.scalar(1.0, unit='s'),
    )


@pytest.mark.parametrize("wavelength_from", ["simulation", "analytical", "file"])
def test_GenericUnwrapWorkflow_pulse_period_from_source_pulse_pattern(
    wavelength_from,
):
    wf = GenericUnwrapWorkflow(
        run_types=[SampleRun], monitor_types=[], wavelength_from=wavelength_from
    )
    wf[SourcePulsePattern[SampleRun]] = SourcePulsePattern(
        rate=sc.scalar(1.0, unit='Hz'), reference=REFERENCE
    )
    assert sc.allclose(
        wf.compute(unwrap.PulsePeriod[SampleRun]).to(unit='s'),
        sc.scalar(1.0, unit='s'),
    )


def test_GenericUnwrapWorkflow_lut_from_file_matching_source_pulse_pattern(
    tmp_path: pytest.TempPathFactory,
):
    _save_lut(tmp_path / "lut.h5", pulse_period=sc.scalar(1 / 7, unit='s'))
    wf = GenericUnwrapWorkflow(
        run_types=[SampleRun], monitor_types=[], wavelength_from="file"
    )
    wf[unwrap.LookupTableFilename[SampleRun, snx.NXdetector]] = (
        tmp_path / "lut.h5"
    ).as_posix()
    wf[SourcePulsePattern[SampleRun]] = SourcePulsePattern(
        rate=sc.scalar(7.0, unit='Hz'), reference=REFERENCE
    )
    lut = wf.compute(unwrap.LookupTable[SampleRun, snx.NXdetector])
    assert_identical(lut.pulse_period, sc.scalar(1 / 7, unit='s'))


def test_GenericUnwrapWorkflow_lut_from_file_raises_if_period_mismatches_pattern(
    tmp_path: pytest.TempPathFactory,
):
    _save_lut(tmp_path / "lut.h5", pulse_period=sc.scalar(1 / 14, unit='s'))
    wf = GenericUnwrapWorkflow(
        run_types=[SampleRun], monitor_types=[], wavelength_from="file"
    )
    wf[unwrap.LookupTableFilename[SampleRun, snx.NXdetector]] = (
        tmp_path / "lut.h5"
    ).as_posix()
    wf[SourcePulsePattern[SampleRun]] = SourcePulsePattern(
        rate=sc.scalar(7.0, unit='Hz'), reference=REFERENCE
    )
    with pytest.raises(ValueError, match="pulse period"):
        wf.compute(unwrap.LookupTable[SampleRun, snx.NXdetector])
