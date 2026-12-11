# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

import numpy as np
import pytest
import scipp as sc
from ess.magic import (
    HKLDetector,
    IntegrationSigmas,
    MagicWorkflow,
    ReflectionEvents,
    ReflectionRegions,
)
from scipp.testing import assert_identical

from ess.reduce.nexus.types import SampleRun


@pytest.fixture
def workflow():
    # Centre is on +Y. Widths are 0.1 Å⁻¹ along Y and 0.02 Å⁻¹ across.
    q = np.tile([0.0, 2.0, 0.0], (11, 1))
    q[3, 1] += 0.301  # At 3.01 radial sigmas the voxel centre is inside the signal.
    q[4, 0] += 0.0598  # At 2.99 transverse sigmas the voxel is in the collar.
    q[5, 0] += 0.30  # Outside the local box.
    q[8, 2] += 0.07  # Transverse collar on the second transverse axis.
    q[9, 2] += 0.14  # Inside the box but outside both regions.
    events = sc.DataArray(
        sc.array(
            dims=['event'],
            values=np.arange(11.0),
            variances=np.arange(11.0) + 1,
            unit='counts',
        ),
        coords={
            'Q_sample': sc.vectors(dims=['event'], values=q, unit='1/angstrom'),
            'hkl_vec': sc.vectors(dims=['event'], values=q / (2 * np.pi)),
            'serial': sc.arange('event', 11, unit=None),
        },
        masks={'bad_pulse': sc.arange('event', 11) == sc.scalar(6)},
    )
    # Two gaps in the backing buffer, one masked pixel and one empty pixel.
    pixels = sc.DataArray(
        sc.bins(
            dim='event',
            data=events,
            begin=sc.array(dims=['detector_number'], values=[1, 8, 10, 11], unit=None),
            end=sc.array(dims=['detector_number'], values=[7, 10, 11, 11], unit=None),
        ),
        coords={'detector_number': sc.arange('detector_number', 10, 50, 10, unit=None)},
        masks={
            'bad_pixel': sc.array(
                dims=['detector_number'], values=[False, False, True, False]
            )
        },
    )
    regions = sc.Dataset(
        {
            'sigma_radial': sc.array(dims=['peak'], values=[1, 1, 1], unit='1/nm'),
            'sigma_transverse': sc.array(dims=['peak'], values=[0.2] * 3, unit='1/nm'),
        },
        coords={
            'Q_sample': sc.vectors(
                dims=['peak'],
                values=[[0, 2, 0], [0, 2.01, 0], [0, 9, 0]],
                unit='1/angstrom',
            ),
            'reflection': sc.array(dims=['peak'], values=[11, 22, 33], unit=None),
        },
    )
    wf = MagicWorkflow()
    wf[HKLDetector[SampleRun]] = pixels
    wf[ReflectionRegions[SampleRun]] = regions
    wf[IntegrationSigmas] = IntegrationSigmas(radial=3.0, transverse=3.0)
    return wf, events, regions


def test_assigns_independent_voxel_regions_preserving_events(workflow):
    wf, events, regions = workflow
    result = wf.compute(ReflectionEvents[SampleRun])
    assert_identical(result.coords['reflection'], regions.coords['reflection'])
    assert_identical(result.coords['Q_sample'], regions.coords['Q_sample'])
    for name in ('sigma_radial', 'sigma_transverse'):
        assert_identical(result.coords[name], regions[name].data)
    for role, serials, detectors in (
        ('signal', [1, 2, 3], [10, 10, 10]),
        ('background_collar', [4, 8], [10, 20]),
    ):
        np.testing.assert_array_equal(
            result[role].bins.size().values, [len(serials)] * 2 + [0]
        )
        for peak in (0, 1):
            assigned = sc.sort(result[role]['peak', peak].value, key='serial')
            expected = events['event', serials]
            assert_identical(assigned.data, expected.data)
            for name in expected.coords:
                assert_identical(assigned.coords[name], expected.coords[name])
            np.testing.assert_array_equal(
                assigned.coords['detector_number'].values, detectors
            )


def test_empty_region_list_keeps_empty_event_payload(workflow):
    wf, events, regions = workflow
    wf[ReflectionRegions[SampleRun]] = regions['peak', :0]
    result = wf.compute(ReflectionEvents[SampleRun])
    assert result.sizes == {'peak': 0}
    for role in ('signal', 'background_collar'):
        assert result[role].bins.unit == events.unit
        assert result[role].bins.coords['hkl_vec'].bins.dtype == sc.DType.vector3


def test_fully_masked_bank_keeps_all_regions_empty(workflow):
    wf, _, _ = workflow
    data = wf.compute(HKLDetector[SampleRun])
    data.masks['bank_off'] = sc.scalar(True)
    wf[HKLDetector[SampleRun]] = data
    result = wf.compute(ReflectionEvents[SampleRun])
    for role in ('signal', 'background_collar'):
        np.testing.assert_array_equal(result[role].bins.size().values, [0, 0, 0])
    assert data.masks['bank_off'].ndim == 0


def test_region_requires_one_centre_for_each_reflection(workflow):
    wf, _, regions = workflow
    regions.coords['Q_sample'] = sc.vector([0, 2, 0], unit='1/angstrom')
    with pytest.raises(ValueError, match='one Q_sample vector centre'):
        wf.compute(ReflectionEvents[SampleRun])


def test_region_requires_positive_widths(workflow):
    wf, _, regions = workflow
    regions['sigma_radial'].values[1] = 0
    with pytest.raises(ValueError, match='positive sigma_radial'):
        wf.compute(ReflectionEvents[SampleRun])


@pytest.mark.parametrize(
    ('width', 'mask'),
    [
        ('sigma_radial', sc.scalar(True)),
        ('sigma_transverse', sc.array(dims=['peak'], values=[False, True, False])),
    ],
)
def test_rejects_masked_widths(workflow, width, mask):
    wf, _, regions = workflow
    regions[width].masks['failed_fit'] = mask
    with pytest.raises(ValueError, match=f'masked {width}'):
        wf.compute(ReflectionEvents[SampleRun])


def test_all_false_width_masks_preserve_assignments(workflow):
    wf, _, regions = workflow
    expected = wf.compute(ReflectionEvents[SampleRun])
    regions['sigma_radial'].masks['failed_fit'] = sc.scalar(False)
    regions['sigma_transverse'].masks['failed_fit'] = sc.zeros(
        sizes=regions.sizes, dtype='bool'
    )
    assert_identical(wf.compute(ReflectionEvents[SampleRun]), expected)


@pytest.mark.parametrize('radial', [2.4, 3.25, 6.5])
def test_rejects_extents_outside_effective_mantid_grid(workflow, radial):
    wf, _, _ = workflow
    wf[IntegrationSigmas] = IntegrationSigmas(radial=radial, transverse=3.0)
    with pytest.raises(ValueError, match='half-sigma steps'):
        wf.compute(ReflectionEvents[SampleRun])


def _members(q, centres, sigma_radial, sigma_transverse, transverse_extent=3.5):
    # Event serials distinguish repeated source coordinates.
    events = sc.DataArray(
        sc.arange('event', len(q), unit='counts'),
        coords={
            'Q_sample': sc.vectors(dims=['event'], values=q, unit='1/angstrom'),
            'detector_number': sc.zeros(
                sizes={'event': len(q)}, dtype='int64', unit=None
            ),
        },
    )
    wf = MagicWorkflow()
    wf[HKLDetector[SampleRun]] = events.group('detector_number')
    wf[ReflectionRegions[SampleRun]] = sc.Dataset(
        {
            name: sc.full(sizes={'peak': len(centres)}, value=width, unit='1/angstrom')
            for name, width in [
                ('sigma_radial', sigma_radial),
                ('sigma_transverse', sigma_transverse),
            ]
        },
        coords={
            'Q_sample': sc.vectors(dims=['peak'], values=centres, unit='1/angstrom')
        },
    )
    wf[IntegrationSigmas] = IntegrationSigmas(radial=3.0, transverse=transverse_extent)
    result = wf.compute(ReflectionEvents[SampleRun])
    return [
        {role: sorted(result[role]['peak', i].value.values) for role in result}
        for i in range(len(centres))
    ]


@pytest.mark.parametrize(
    ('axis', 'offset', 'role'),
    [(2, 31 / 512, 'signal'), (0, 33 / 512, 'background_collar')],
)
def test_exact_voxel_faces_and_their_float32_neighbours(axis, offset, role):
    # These widths give a voxel pitch of 1/256 Å⁻¹ on all three axes.
    centre = [0, 0, 2]
    q = np.tile(centre, (6, 1)).astype(float)
    for i, face in enumerate(
        np.float32([centre[axis] - offset, centre[axis] + offset])
    ):
        q[3 * i : 3 * i + 3, axis] = [
            np.nextafter(face, np.float32(-np.inf)),
            face,
            np.nextafter(face, np.float32(np.inf)),
        ]
    [members] = _members(q, [centre], 71 / (512 * (6 * 1.15)), 61 / (512 * 12))
    expected = {'signal': [], 'background_collar': []}
    # The lower face is included and the upper face excluded.
    expected[role] = [1, 2, 3]
    assert members == expected


def test_near_vertical_basis_recovers_local_transverse_displacement():
    centre = np.array([9.5e-7, 1.0, 0.0])
    # A radial shift plus five transverse sigmas along the fallback X axis.
    # Projecting onto X also picks up part of the radial shift.
    q = [centre, 0.8 * centre + [-5e-7, 0, 0]]
    [members] = _members(q, [centre], 0.07, 1e-7)
    assert members == {'signal': [0], 'background_collar': [1]}


@pytest.mark.parametrize('order', [(0, 1), (1, 0)])
def test_overlap_preserves_crossed_roles_and_shared_signal(order):
    a, b = [0, 2, 0], [0.08, 2, 0]
    centres = [a, b]
    q = [a, b, [0.04, 2, 0], a]
    members = _members(q, [centres[i] for i in order], 0.1, 0.02, transverse_extent=3.0)
    expected = [
        {'signal': [0, 2, 3], 'background_collar': [1]},
        {'signal': [1, 2], 'background_collar': [0, 3]},
    ]
    assert members == [expected[i] for i in order]
