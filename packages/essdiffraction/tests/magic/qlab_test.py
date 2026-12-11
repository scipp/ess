# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

import numpy as np
import pytest
import scipp as sc
import scippnexus as snx
from ess.magic import (
    AnalysisWavelengthBand,
    HKLDetector,
    MagicWorkflow,
    QLabDetector,
    QSampleDetector,
    SettingIndex,
    SettingPulseWindows,
    UBMatrix,
    WavelengthFitBand,
)
from scipp.testing import assert_allclose
from scippneutron.conversion.tof import hkl_vec_from_elastic_Q_vec

from ess.reduce.nexus.types import Position, SampleRun
from ess.reduce.unwrap import WavelengthDetector


@pytest.fixture(params=['angstrom', 'pm'])
def workflow(request):
    if request.param == 'angstrom':
        low, high = 0.65, 2.25
        values = [np.nextafter(low, 0), low, high, np.nextafter(high, np.inf), 1.0]
    else:
        values = [64, 65, 225, 226, 100]
    counts = np.arange(1.0, 6.0)
    events = sc.DataArray(
        sc.array(dims=['event'], values=counts, variances=counts, unit='counts'),
        coords={
            'wavelength': sc.array(dims=['event'], values=values, unit=request.param),
            'event_time_zero': sc.datetimes(dims=['event'], values=range(5), unit='ns'),
            'event_time_offset': sc.arange('event', 100, 105, unit='us'),
            'detector_number': sc.array(
                dims=['event'], values=[7, 7, 7, 7, 11], unit=None
            ),
        },
    )
    pixels = sc.array(dims=['detector_number'], values=[7, 11, 13], unit=None)
    scan = MagicWorkflow()
    scan[Position[snx.NXsample, SampleRun]] = sc.vector([1, 2, 3], unit='m')
    scan[WavelengthDetector[SampleRun]] = events.group(pixels).assign_coords(
        position=sc.vectors(
            dims=['detector_number'],
            values=[[4, -2, 3], [-1, 3, 5], [1, 2, 4]],
            unit='m',
        )
    )
    return scan


def test_signed_lab_q_and_inclusive_wavelength_selection(workflow):
    workflow[WavelengthFitBand] = sc.array(
        dims=['wavelength'], values=[10.0, 20.0], unit='angstrom'
    )
    waves = workflow.compute(WavelengthDetector[SampleRun])
    result = workflow.compute(QLabDetector[SampleRun])
    np.testing.assert_array_equal(result.bins.size().values, [2, 1, 0])
    for name in ('detector_number', 'position'):
        assert sc.identical(result.coords[name], waves.coords[name])
    np.testing.assert_allclose(
        result.coords['two_theta'].to(unit='rad').values,
        [np.pi / 2, np.arccos(2 / 3), 0],
    )
    # Detectors 7 and 11 see outgoing unit vectors (3, -4, 0)/5 and (-2, 1, 2)/3.
    for i, rows, direction in (
        (0, slice(1, 3), [-0.6, 0.8, 1.0]),
        (1, slice(None), [2 / 3, -1 / 3, 1 / 3]),
    ):
        pixel = result['detector_number', i].value
        expected = waves['detector_number', i].value['event', rows]
        assert sc.identical(pixel.drop_coords('Q_lab'), expected)
        wave = expected.coords['wavelength'].to(unit='angstrom', dtype='float64')
        expected_q = 2 * np.pi * np.array(direction) / wave.values[:, None]
        np.testing.assert_allclose(
            pixel.coords['Q_lab'].to(unit='1/angstrom').values, expected_q
        )


@pytest.mark.parametrize(
    ('band_pm', 'counts'), [([100, 200], [0, 1, 0]), ([500, 600], [0, 0, 0])]
)
def test_analysis_band_in_picometres_preserves_pixels(workflow, band_pm, counts):
    workflow[AnalysisWavelengthBand] = sc.array(
        dims=['wavelength'], values=band_pm, unit='pm'
    )
    result = workflow.compute(QLabDetector[SampleRun])
    np.testing.assert_array_equal(result.bins.size().values, counts)
    assert result.bins.coords['Q_lab'].bins.unit == sc.Unit('1/angstrom')


@pytest.mark.parametrize(
    ('angle', 'unit', 'cos', 'sin'),
    [(0, 'deg', 1, 0), (90, 'deg', 0, 1), (-np.pi / 2, 'rad', 0, -1)],
)
def test_sample_q_undoes_selected_rotation_about_y(workflow, angle, unit, cos, sin):
    angles = sc.array(dims=['setting'], values=[0, angle], unit=unit)
    workflow[SettingPulseWindows] = sc.Dataset(coords={'sample_angle': angles})
    workflow[SettingIndex] = 1
    lab_key, sample_key = QLabDetector[SampleRun], QSampleDetector[SampleRun]
    outputs = workflow.compute((lab_key, sample_key))
    lab, sample = outputs[lab_key], outputs[sample_key]
    assert sc.identical(sample.coords['sample_angle'], angles['setting', 1])
    assert sc.identical(
        sample.drop_coords('sample_angle').bins.drop_coords('Q_sample'), lab
    )
    for i in range(lab.sizes['detector_number']):
        pixel = sample['detector_number', i].value
        x, y, z = pixel.coords['Q_lab'].values.T
        expected = np.column_stack((cos * x - sin * z, y, sin * x + cos * z))
        np.testing.assert_allclose(
            pixel.coords['Q_sample'].to(unit='1/angstrom').values, expected, atol=1e-14
        )


@pytest.mark.parametrize(
    ('coord', 'unit', 'error'),
    [('bank_a_angle', 'deg', ValueError), ('sample_angle', 'm', sc.UnitError)],
)
def test_sample_q_requires_angular_sample_stick_readback(workflow, coord, unit, error):
    workflow[SettingPulseWindows] = sc.Dataset(
        coords={coord: sc.array(dims=['setting'], values=[0], unit=unit)}
    )
    with pytest.raises(error):
        workflow.compute(QSampleDetector[SampleRun])


@pytest.fixture
def rotated(workflow):
    workflow[SettingPulseWindows] = sc.Dataset(
        coords={'sample_angle': sc.array(dims=['setting'], values=[90], unit='deg')}
    )
    return workflow


def test_hkl_from_rotated_events_and_oblique_ub(rotated):
    sample = rotated.compute(QSampleDetector[SampleRun])
    ub = sc.spatial.linear_transform(
        value=[[0, -5, 0], [2.5, 1.25, 0], [0, 0, 10]], unit='1/nm'
    )
    rotated[UBMatrix[SampleRun]] = ub
    result = rotated.compute(HKLDetector[SampleRun])
    assert sc.identical(result.bins.drop_coords('hkl_vec'), sample)
    assert result.bins.coords['hkl_vec'].bins.unit == sc.units.one

    # ScippNeutron starts in the lab frame and takes the forward +90° Y rotation.
    expected = hkl_vec_from_elastic_Q_vec(
        Q_vec=sample.bins.coords['Q_lab'],
        ub_matrix=ub,
        sample_rotation=sc.spatial.linear_transform(
            value=[[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        ),
    ).to(unit='dimensionless', copy=False)
    assert_allclose(result.bins.coords['hkl_vec'], expected, rtol=sc.scalar(1e-14))

    # In inverse angstroms, UB maps (h, k, l) to (-k/2, h/4 + k/8, l).
    # The sample-frame scattering directions are (-1, 4/5, -3/5) and
    # (-1/3, -1/3, 2/3) after undoing the 90-degree rotation.
    for i, indices_at_one_angstrom in enumerate(
        ([2.2, 2, -0.6], [-5 / 3, 2 / 3, 2 / 3])
    ):
        pixel = result['detector_number', i].value
        wave = pixel.coords['wavelength'].to(unit='angstrom', dtype='float64')
        np.testing.assert_allclose(
            pixel.coords['hkl_vec'].values,
            np.asarray(indices_at_one_angstrom) / wave.values[:, None],
        )


@pytest.mark.parametrize(
    ('ub', 'error'),
    [
        (sc.scalar(1, unit='1/angstrom'), ValueError),
        (
            sc.spatial.linear_transforms(
                dims=['setting'], values=[np.eye(3)], unit='1/angstrom'
            ),
            ValueError,
        ),
        (
            sc.spatial.linear_transform(value=np.diag([1, 0, 1]), unit='1/nm'),
            ValueError,
        ),
        (
            sc.spatial.linear_transform(value=np.diag([1, np.nan, 1]), unit='1/nm'),
            ValueError,
        ),
        (sc.spatial.linear_transform(value=np.eye(3), unit='m'), sc.UnitError),
    ],
)
def test_hkl_requires_scalar_finite_invertible_reciprocal_basis(rotated, ub, error):
    rotated[UBMatrix[SampleRun]] = ub
    with pytest.raises(error):
        rotated.compute(HKLDetector[SampleRun])
