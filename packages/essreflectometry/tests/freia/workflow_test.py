# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import numpy as np
import pytest
import scipp as sc
from ess.reduce.nexus.types import GravityVector, Position
from ess.reduce.unwrap.types import KeepEventTimeOffset
from scipp.testing import assert_allclose, assert_identical
from scippnexus import NXsample

from ess.freia import FreiaOffspecWorkflow, FreiaWorkflow
from ess.freia.corrections import RunNormalization
from ess.freia.data import freia_small_coda_file
from ess.freia.types import (
    DetectorRegionOfInterest,
    DownstreamSlitCenters,
    SampleSurfaceNormal,
    ShutterPositions,
    ShutterStatusLogs,
    UpstreamSlitCenters,
    WavelengthMonitor,
)
from ess.reflectometry.corrections import footprint_on_sample
from ess.reflectometry.types import (
    BeamSize,
    CorrectedDetector,
    EmptyDetector,
    Filename,
    NeutronSourcePosition,
    QBins,
    ReducibleData,
    ReferenceRun,
    ReflectivityOverQ,
    Sample,
    SampleRun,
    SampleSize,
    WavelengthBins,
    WavelengthDetector,
)


def _make_workflow(run_norm):
    wf = FreiaWorkflow(run_norm=run_norm)
    wf[GravityVector] = sc.vector([0.0, 0.0, 0.0], unit='m/s^2')
    for run, sign, weights in [
        (SampleRun, 1, [20.0, 40.0, 999.0]),
        (ReferenceRun, -1, [100.0, 100.0, 999.0]),
    ]:
        events = sc.DataArray(
            sc.array(dims=['event'], values=weights, variances=weights, unit='counts'),
            coords={
                'wavelength': sc.array(
                    dims=['event'], values=[2.0, 4.0, 2.0], unit='angstrom'
                ),
                'pixel_id': sc.array(dims=['event'], values=[0, 0, 1], unit=None),
            },
        ).group('pixel_id')
        # Sample rotation is 10 degrees. The matching beams make angles of
        # 30 degrees with the surface; the second pixel is outside the ROI.
        angles = np.deg2rad([10.0 + sign * 30.0, 10.0 + sign * 60.0])
        events.coords['position'] = sc.vectors(
            dims=['pixel_id'],
            values=[[0, np.sin(angle), np.cos(angle)] for angle in angles],
            unit='m',
        )
        wf[WavelengthDetector[run]] = events
        wf[Position[NXsample, run]] = sc.vector([0.0, 0.0, 0.0], unit='m')
        # Source position must not set the angular reference frame.
        wf[NeutronSourcePosition[run]] = sc.vector([3.0, 2.0, -20.0], unit='m')
        wf[SampleSurfaceNormal[run]] = sc.vector(
            [0.0, np.cos(np.deg2rad(10.0)), -np.sin(np.deg2rad(10.0))]
        )
        low, high = sorted([10.0 + sign * 20.0, 10.0 + sign * 40.0])
        wf[DetectorRegionOfInterest[run]] = {
            'scattering_angle': (
                sc.scalar(low, unit='deg'),
                sc.scalar(high, unit='deg'),
            )
        }
    wf[WavelengthBins] = sc.array(
        dims=['wavelength'], values=[1.0, 3.0, 5.0], unit='angstrom'
    )
    wf[QBins] = sc.array(dims=['Q'], values=[1.0, 2.0, 4.0, 6.0], unit='1/angstrom')
    return wf


def test_workflow_folds_detector_correctly():
    wf = FreiaWorkflow()
    wf[Filename[SampleRun]] = freia_small_coda_file()
    detector = wf.compute(EmptyDetector[SampleRun])

    assert set(detector.dims) == {"blade", "wire", "strip"}
    all_pos = detector.coords['position']

    # First blade: one flat rectangular blade at the top of the stack
    blade_pos = detector['blade', 0].coords['position']
    assert sc.identical(blade_pos.fields.x.min(), all_pos.fields.x.min())
    assert sc.identical(blade_pos.fields.x.max(), all_pos.fields.x.max())
    assert sc.isclose(
        blade_pos.fields.z.min(), all_pos.fields.z.min(), rtol=sc.scalar(1e-3)
    )
    assert sc.isclose(
        blade_pos.fields.z.max(), all_pos.fields.z.max(), rtol=sc.scalar(1e-2)
    )
    assert sc.identical(blade_pos.fields.y.max(), all_pos.fields.y.max())
    # The blades are inclined, so the inter-blade distance `dy`
    # should be slightly smaller than the height spanned by a blade
    dy = (all_pos.fields.y.max() - all_pos.fields.y.min()) / detector.sizes['blade']
    blade_y_span = (blade_pos.fields.y.max() - blade_pos.fields.y.min()).value
    assert 1 < blade_y_span / dy.value < 2

    # First strip: the left surface of the 3D detector
    strip_pos = detector['strip', 0].coords['position']
    assert sc.identical(strip_pos.fields.x.max(), all_pos.fields.x.max())
    dx = (all_pos.fields.x.max() - all_pos.fields.x.min()) / detector.sizes['strip']
    assert strip_pos.fields.x.min().value > (all_pos.fields.x.max() - 1.5 * dx).value
    assert sc.identical(strip_pos.fields.z.min(), all_pos.fields.z.min())
    assert sc.identical(strip_pos.fields.z.max(), all_pos.fields.z.max())
    assert sc.identical(strip_pos.fields.y.min(), all_pos.fields.y.min())
    assert sc.identical(strip_pos.fields.y.max(), all_pos.fields.y.max())

    # First wire: the back surface of the 3D detector
    wire_pos = detector['wire', 0].coords['position']
    assert sc.identical(wire_pos.fields.x.min(), all_pos.fields.x.min())
    assert sc.identical(wire_pos.fields.x.max(), all_pos.fields.x.max())
    assert sc.isclose(
        wire_pos.fields.y.min(), all_pos.fields.y.min(), rtol=sc.scalar(1e-1)
    )
    assert sc.isclose(
        wire_pos.fields.y.max(), all_pos.fields.y.max(), rtol=sc.scalar(1e-3)
    )
    # The wires are inclined, so the inter-wire distance `dz`
    # should be slightly smaller than the depth spanned by a wire
    dz = (all_pos.fields.z.max() - all_pos.fields.z.min()) / detector.sizes['wire']
    wire_z_span = (wire_pos.fields.z.max() - wire_pos.fields.z.min()).value
    assert 1 < wire_z_span / dz.value < 1.5
    assert sc.identical(wire_pos.fields.z.max(), all_pos.fields.z.max())


def test_reduce_reflectivity_with_monitor_and_footprint():
    wf = _make_workflow(RunNormalization.monitor_histogram)
    sample_size = sc.scalar(10.0, unit='mm')
    beam_size = sc.scalar(5.0, unit='mm')
    wf[SampleSize[SampleRun]] = sample_size
    wf[BeamSize[SampleRun]] = beam_size
    for run, values in [(SampleRun, [4.0, 8.0]), (ReferenceRun, [2.0, 2.0])]:
        wf[WavelengthMonitor[run]] = sc.DataArray(
            sc.array(dims=['wavelength'], values=values, unit='counts'),
            coords={'wavelength': wf.compute(WavelengthBins)},
        )

    result = wf.compute(ReflectivityOverQ)

    fraction = footprint_on_sample(sc.scalar(30.0, unit='deg'), beam_size, sample_size)
    # Q bins contain wavelengths 4 and 2 angstrom, respectively.
    expected = (
        sc.array(dims=['Q'], values=[0.1, 0.1], variances=[0.00035, 0.0006]) / fraction
    )
    assert_allclose(result['Q', :2].data, expected)
    assert_identical(
        result.masks['direct_beam'],
        sc.array(dims=['Q'], values=[False, False, True]),
    )


def test_rebinning_integrates_before_dividing():
    wf = _make_workflow(RunNormalization.none)
    wf[Sample] = wf[ReducibleData[SampleRun]]
    wf[QBins] = sc.array(dims=['Q'], values=[1.0, 4.0], unit='1/angstrom')

    result = wf.compute(ReflectivityOverQ)

    assert_allclose(
        result.data,
        sc.array(
            dims=['Q'], values=[60.0 / 200.0], variances=[0.3**2 * (1 / 60 + 1 / 200)]
        ),
    )


@pytest.mark.parametrize(
    ('run', 'expected_coords'),
    [
        (SampleRun, {'scattering_angle', 'theta', 'Q'}),
        (
            ReferenceRun,
            {'scattering_angle', 'outgoing_direction', 'sample_surface_normal'},
        ),
    ],
)
def test_sample_and_reference_keep_only_requested_coordinates(run, expected_coords):
    wf = _make_workflow(RunNormalization.none)

    result = wf.compute(CorrectedDetector[run])

    assert set(result.coords) | set(result.bins.coords) == expected_coords | {
        'pixel_id',
        'position',
        'wavelength',
    }


@pytest.mark.parametrize('method', ['closest', 'fixed_slits'])
def test_offspec_workflow_supports_scalar_incidence_for_a_single_beam(method):
    wf = FreiaOffspecWorkflow(incident_beam_from=method)
    assert wf.compute(KeepEventTimeOffset) is False
    wf[GravityVector] = sc.vector([0.0, 0.0, 0.0], unit='m/s^2')
    wf[Position[NXsample, SampleRun]] = sc.vector([0.0, 0.0, 0.0], unit='m')
    wf[NeutronSourcePosition[SampleRun]] = sc.vector([0.0, 0.0, -10.0], unit='m')
    # Horizontal incidence onto a sample tilted by 30 degrees.
    wf[SampleSurfaceNormal[SampleRun]] = sc.vector([0.0, np.sqrt(3) / 2, -0.5])
    wf[UpstreamSlitCenters[SampleRun]] = {'beam': sc.vector([0.0, 0.0, -2.0], unit='m')}
    wf[DownstreamSlitCenters[SampleRun]] = {
        'beam': sc.vector([0.0, 0.0, -1.0], unit='m')
    }
    # Reflection angles are 30 degrees at pixel 0 and 0 degrees at pixel 1.
    # No timing coordinates or shutter inputs are needed.
    data = sc.DataArray(
        sc.ones(dims=['event'], shape=[3], with_variances=True, unit='counts'),
        coords={
            'wavelength': sc.array(
                dims=['event'], values=[2.0, 4.0, 2.0], unit='angstrom'
            ),
            'pixel_id': sc.array(dims=['event'], values=[0, 0, 1], unit=None),
        },
    ).group('pixel_id')
    data.coords['position'] = sc.vectors(
        dims=['pixel_id'],
        values=[[0.0, np.sqrt(3) / 2, 0.5], [0.0, 0.5, np.sqrt(3) / 2]],
        unit='m',
    )
    wf[WavelengthDetector[SampleRun]] = data

    result = wf.compute(CorrectedDetector[SampleRun])

    assert_allclose(
        result.coords['incident_angle'], sc.scalar(30.0, unit='deg').to(unit='rad')
    )
    assert_allclose(
        result.bins.coords['Qx'].bins.constituents['data'],
        sc.array(
            dims=['event'],
            values=[0.0, 0.0, np.pi * (1 - np.sqrt(3) / 2)],
            unit='1/angstrom',
        ),
        atol=sc.scalar(1e-15, unit='1/angstrom'),
    )
    assert_allclose(
        result.bins.coords['Qz'].bins.constituents['data'],
        sc.array(
            dims=['event'],
            values=[np.pi, np.pi / 2, np.pi / 2],
            unit='1/angstrom',
        ),
    )
    assert_identical(result.bins.data, data.bins.data)
    assert result.sum().value == 3.0


@pytest.mark.parametrize(
    ('method', 'expected'),
    [('closest', [1.0, 1.0, 1.0, 1.0]), ('shutter_logs', [0.3, 1.0, np.nan, np.nan])],
)
def test_offspec_workflow_assigns_incidence_with_independent_methods(method, expected):
    wf = FreiaOffspecWorkflow(incident_beam_from=method)
    assert wf.compute(KeepEventTimeOffset) is (method == 'shutter_logs')
    wf[GravityVector] = sc.vector([0.0, 0.0, 0.0], unit='m/s^2')
    wf[Position[NXsample, SampleRun]] = sc.vector([0.0, 0.0, 0.0], unit='m')
    wf[NeutronSourcePosition[SampleRun]] = sc.vector([0.0, 0.0, -29.0], unit='m')
    wf[SampleSurfaceNormal[SampleRun]] = sc.vector([0.0, 1.0, 0.0])
    angles = {'a': 0.3, 'b': 1.0}
    wf[UpstreamSlitCenters[SampleRun]] = {
        name: sc.vector([0.0, 2 * np.tan(np.deg2rad(angle)), -2.0], unit='m')
        for name, angle in angles.items()
    }
    wf[DownstreamSlitCenters[SampleRun]] = {
        name: sc.vector([0.0, np.tan(np.deg2rad(angle)), -1.0], unit='m')
        for name, angle in angles.items()
    }
    # All four reflected rays look like the 1 degree beam to the closest method.
    data = (
        sc.DataArray(
            sc.ones(dims=['event'], shape=[4], with_variances=True, unit='counts'),
            coords={
                'pixel': sc.zeros(dims=['event'], shape=[4], dtype='int64', unit=None),
                'event_time_zero': sc.datetimes(
                    dims=['event'], values=[0] * 4, unit='ns'
                ),
                'event_time_offset': sc.array(
                    dims=['event'], values=[30, 40, 50, 60], unit='ms'
                ),
                'wavelength': (
                    sc.constants.h
                    / sc.constants.m_n
                    / sc.full(dims=['event'], shape=[4], value=1000.0, unit='m/s')
                ).to(unit='angstrom'),
            },
        )
        .group('pixel')
        .assign_coords(
            position=sc.vectors(
                dims=['pixel'],
                values=[[0.0, np.sin(np.deg2rad(1.0)), np.cos(np.deg2rad(1.0))]],
                unit='m',
            ),
        )
    )
    wf[WavelengthDetector[SampleRun]] = data

    def log(times, states):
        return sc.DataArray(
            sc.array(dims=['time'], values=states),
            coords={
                'time': sc.datetimes(dims=['time'], values=times, unit='ms'),
            },
        )

    if method == 'shutter_logs':
        # Shutters are independent of the slit geometry and at different distances
        # from the source. Reverse their key order to check pairing by beam name.
        wf[ShutterPositions[SampleRun]] = {
            'b': sc.vector([0.0, 0.0, -9.0], unit='m'),
            'a': sc.vector([0.0, 0.0, -19.0], unit='m'),
        }
        wf[ShutterStatusLogs[SampleRun]] = {
            'a': log([0, 15, 25, 35], [True, False, True, False]),
            'b': log([0, 25, 45], [False, True, False]),
        }

    result = wf.compute(CorrectedDetector[SampleRun])
    assigned = result.bins.coords['incident_angle'].bins.constituents['data']
    assert_allclose(
        assigned,
        sc.array(dims=['event'], values=expected, unit='deg').to(unit='rad'),
        equal_nan=True,
    )
    input_coords = set(data.coords) | set(data.bins.coords)
    assert set(result.coords) | set(result.bins.coords) == input_coords | {
        'scattering_angle',
        'incident_angle',
        'reflection_angle',
        'Qx',
        'Qz',
    }
    assert_identical(result.bins.data, data.bins.data)
    unassigned = np.isnan(expected)
    assert_identical(
        result.bins.masks['incident_beam_unassigned'].bins.constituents['data'],
        sc.array(dims=['event'], values=unassigned),
    )
    assert result.sum().value == np.count_nonzero(~unassigned)
