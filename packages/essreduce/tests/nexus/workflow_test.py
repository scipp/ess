# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024 Scipp contributors (https://github.com/scipp)
import re
from collections.abc import Collection, MutableMapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NewType

import h5py
import numpy as np
import pytest
import sciline as sl
import scipp as sc
import scippnexus as snx
from scipp.testing import assert_identical
from scippneutron.metadata import RadiationProbe, SourceType

from ess.reduce.masking import (
    MaskIdCoordLocations,
    PixelMaskFilenames,
    PixelMasks,
)
from ess.reduce.nexus import (
    compute_component_position,
    load_from_path,
    merge_ticks_to_source_pulses,
    workflow,
)
from ess.reduce.nexus.types import (
    Beamline,
    DetectorPixelPositions,
    DiskChoppers,
    EmptyDetector,
    Filename,
    Measurement,
    MonitorType,
    NeXusComponentLocationSpec,
    NeXusFileSpec,
    NeXusLocationSpec,
    NeXusName,
    NeXusTransformation,
    PreopenNeXusFile,
    ProtonCharge,
    RawChoppers,
    RawDetector,
    RawMonitor,
    RunType,
    SampleRun,
    Source,
    SourcePulsePattern,
    TimeInterval,
    TransformationOverrides,
)
from ess.reduce.nexus.workflow import (
    GenericNeXusWorkflow,
    LoadDetectorWorkflow,
    LoadMonitorWorkflow,
)

BackgroundRun = NewType('BackgroundRun', int)
EmptyBeamRun = NewType('EmptyBeamRun', int)

Monitor1 = NewType('Monitor1', int)
Monitor2 = NewType('Monitor2', int)
Monitor3 = NewType('Monitor3', int)


@pytest.fixture(params=[{}, {'aux': 1}])
def group_with_no_position(request) -> workflow.NeXusComponent[snx.NXsample, SampleRun]:
    return workflow.NeXusComponent[snx.NXsample, SampleRun](sc.DataGroup(request.param))


@pytest.fixture
def depends_on() -> snx.TransformationChain:
    translation = snx.nxtransformations.Transform(
        name='/entry/instrument/comp1/transformations/trans1',
        transformation_type='translation',
        value=sc.scalar(1.0, unit='m'),
        vector=sc.vector(value=[1.0, 2.0, 3.0], unit=''),
        depends_on=snx.DependsOn(parent='', value='.'),
        offset=None,
    )
    return snx.TransformationChain(
        parent='/entry/instrument/comp1',
        value='transformations/trans1',
        transformations=sc.DataGroup({translation.name: translation}),
    )


@pytest.fixture
def time_dependent_depends_on() -> snx.TransformationChain:
    """A chain of two transformations, the second one time-dependent."""
    trans1 = snx.nxtransformations.Transform(
        name='/entry/instrument/comp1/transformations/trans1',
        transformation_type='translation',
        value=sc.scalar(1.0, unit='m'),
        vector=sc.vector(value=[1.0, 0.0, 0.0], unit=''),
        depends_on=snx.DependsOn(
            parent='/entry/instrument/comp1/transformations', value='trans2'
        ),
    )
    trans2 = snx.nxtransformations.Transform(
        name='/entry/instrument/comp1/transformations/trans2',
        transformation_type='translation',
        value=sc.DataArray(
            sc.array(dims=['time'], values=[1.0, 2.0, 3.0], unit='m'),
            coords={'time': sc.array(dims=['time'], values=[0.0, 1.0, 2.0], unit='s')},
        ),
        vector=sc.vector(value=[0.0, 1.0, 0.0], unit=''),
        depends_on=snx.DependsOn(
            parent='/entry/instrument/comp1/transformations', value='.'
        ),
    )
    return snx.TransformationChain(
        parent='/entry/instrument/comp1',
        value='transformations/trans1',
        transformations=sc.DataGroup({trans1.name: trans1, trans2.name: trans2}),
    )


@pytest.fixture
def transform(
    depends_on: snx.TransformationChain,
) -> NeXusTransformation[snx.NXdetector, SampleRun]:
    return NeXusTransformation.from_chain(depends_on)


def test_can_compute_position_of_group(depends_on: snx.TransformationChain) -> None:
    position = sc.vector([1.0, 2.0, 3.0], unit='m')
    group = workflow.NeXusComponent[snx.NXsource, SampleRun](
        sc.DataGroup(depends_on=depends_on)
    )
    chain = workflow.get_transformation_chain(group, {})
    trans = workflow.to_transformation(
        chain,
        interval=TimeInterval(slice(None, None)),
    )
    assert_identical(workflow.compute_position(trans), position)


def test_to_transform_with_positional_time_interval(
    time_dependent_depends_on: snx.TransformationChain,
) -> None:
    origin = sc.vector([0.0, 0.0, 0.0], unit='m')

    transform = workflow.to_transformation(
        time_dependent_depends_on,
        TimeInterval(slice(0, 1)),
    ).value
    assert sc.identical(transform * origin, sc.vector([1.0, 1.0, 0.0], unit='m'))

    transform = workflow.to_transformation(
        time_dependent_depends_on,
        TimeInterval(slice(1, 2)),
    ).value
    assert sc.identical(transform * origin, sc.vector([1.0, 2.0, 0.0], unit='m'))

    transform = workflow.to_transformation(
        time_dependent_depends_on,
        TimeInterval(slice(2, 3)),
    ).value
    assert sc.identical(transform * origin, sc.vector([1.0, 3.0, 0.0], unit='m'))


def test_to_transform_with_label_based_time_interval_single_point(
    time_dependent_depends_on: snx.TransformationChain,
) -> None:
    origin = sc.vector([0.0, 0.0, 0.0], unit='m')

    transform = workflow.to_transformation(
        time_dependent_depends_on,
        TimeInterval(slice(sc.scalar(0.1, unit='s'), sc.scalar(0.9, unit='s'))),
    ).value
    assert sc.identical(transform * origin, sc.vector([1.0, 1.0, 0.0], unit='m'))

    transform = workflow.to_transformation(
        time_dependent_depends_on,
        TimeInterval(slice(sc.scalar(1.1, unit='s'), sc.scalar(1.9, unit='s'))),
    ).value
    assert sc.identical(transform * origin, sc.vector([1.0, 2.0, 0.0], unit='m'))

    transform = workflow.to_transformation(
        time_dependent_depends_on,
        TimeInterval(slice(sc.scalar(2.1, unit='s'), sc.scalar(2.9, unit='s'))),
    ).value
    assert sc.identical(transform * origin, sc.vector([1.0, 3.0, 0.0], unit='m'))

    # No more new values after 2 seconds
    transform = workflow.to_transformation(
        time_dependent_depends_on,
        TimeInterval(slice(sc.scalar(1000.0, unit='s'), sc.scalar(2000.0, unit='s'))),
    ).value
    assert sc.identical(transform * origin, sc.vector([1.0, 3.0, 0.0], unit='m'))


def test_to_transform_raises_if_interval_does_not_yield_unique_value(
    time_dependent_depends_on: snx.TransformationChain,
) -> None:
    with pytest.raises(ValueError, match='Transform is time-dependent'):
        workflow.to_transformation(
            time_dependent_depends_on,
            TimeInterval(slice(sc.scalar(0.1, unit='s'), sc.scalar(1.9, unit='s'))),
        )


def test_to_transform_with_custom_time_filter(
    time_dependent_depends_on: snx.TransformationChain,
) -> None:
    def time_filter(transformation: sc.DataArray) -> sc.DataArray:
        # -1* so we can see that the filter does something
        return -1 * transformation

    transform = workflow.to_transformation(
        time_dependent_depends_on,
        TimeInterval(slice(sc.scalar(0.1, unit='s'), sc.scalar(1.9, unit='s'))),
        time_filter=time_filter,
    ).value

    expected = sc.DataArray(
        sc.vectors(
            dims=['time'], values=[[1.0, -1.0, 0.0], [1.0, -2.0, 0.0]], unit='m'
        ),
        coords={'time': sc.array(dims=['time'], values=[0.0, 1.0], unit='s')},
    )
    sc.testing.assert_identical(
        transform * sc.vector([0.0, 0.0, 0.0], unit='m'), expected
    )


def test_to_transform_with_time_filter_slice_single_value(
    time_dependent_depends_on: snx.TransformationChain,
) -> None:
    def time_filter(transformation: sc.DataArray) -> sc.DataArray:
        return transformation['time', 1]

    transform = workflow.to_transformation(
        time_dependent_depends_on,
        TimeInterval(slice(sc.scalar(0.1, unit='s'), sc.scalar(1.9, unit='s'))),
        time_filter=time_filter,
    ).value

    # Note that after slicing a single value, we should just have the Variable, not a
    # DataArray.
    expected = sc.vector([1.0, 2.0, 0.0], unit='m')
    sc.testing.assert_identical(
        transform * sc.vector([0.0, 0.0, 0.0], unit='m'), expected
    )


def test_given_no_sample_load_nexus_sample_returns_group_with_origin_depends_on(
    loki_tutorial_sample_run_60250: Path,
) -> None:
    filespec = workflow.file_path_to_file_spec(
        loki_tutorial_sample_run_60250, preopen=True
    )
    spec = workflow.unique_component_spec(filespec)
    assert spec.filename['/entry'][snx.NXsample] == {}
    sample = workflow.load_nexus_sample(spec)
    assert list(sample) == ['depends_on']
    chain = workflow.get_transformation_chain(sample, {})
    transformation = workflow.to_transformation(
        chain,
        interval=TimeInterval(slice(None, None)),
    )
    position = workflow.compute_position(transformation)
    assert_identical(position, sc.vector([0.0, 0.0, 0.0], unit='m'))


def test_get_transformation_chain_raises_exception_if_position_not_found(
    group_with_no_position,
) -> None:
    with pytest.raises(KeyError, match='depends_on'):
        workflow.get_transformation_chain(group_with_no_position, {})


@pytest.fixture
def nexus_detector(
    depends_on: snx.TransformationChain,
) -> workflow.NeXusComponent[snx.NXdetector, SampleRun]:
    detector_number = sc.arange('detector_number', 6, unit=None)
    data = sc.DataArray(
        sc.empty_like(detector_number),
        coords={
            'detector_number': detector_number,
            'x_pixel_offset': sc.linspace('detector_number', 0, 1, num=6, unit='m'),
        },
    )
    return workflow.NeXusComponent[snx.NXdetector, SampleRun](
        sc.DataGroup(data=data, depends_on=depends_on, nexus_component_name='detector1')
    )


@pytest.fixture
def source_position() -> sc.Variable:
    return sc.vector([0.0, 0.0, -10.0], unit='m')


def get_calibrated_detector(
    nexus_detector: workflow.NeXusComponent[snx.NXdetector, SampleRun],
    *,
    transform: NeXusTransformation[snx.NXdetector, SampleRun],
    offset: sc.Variable = workflow.no_offset,
    bank_sizes: dict | None = None,
) -> workflow.EmptyDetector[SampleRun]:
    """Run the providers that the workflow chains to get an EmptyDetector."""
    bank_sizes = bank_sizes or {}
    positions = workflow.compute_detector_pixel_positions(
        nexus_detector, transform=transform, offset=offset, bank_sizes=bank_sizes
    )
    return workflow.get_calibrated_detector(
        nexus_detector,
        positions=positions,
        bank_sizes=bank_sizes,
        pixel_masks=PixelMasks(),
        mask_id_coord_locs=None,
    )


def test_get_calibrated_detector_extracts_data_field_from_nexus_detector(
    nexus_detector, transform
) -> None:
    detector = get_calibrated_detector(nexus_detector, transform=transform)
    assert_identical(detector, compute_component_position(nexus_detector)['data'])


def test_get_calibrated_detector_folds_detector_number_if_mapping_given(
    nexus_detector, transform
) -> None:
    sizes = {'xpixel': 2, 'ypixel': 3}
    bank_sizes = {'detector1': sizes}
    detector = get_calibrated_detector(
        nexus_detector, transform=transform, bank_sizes=bank_sizes
    )
    assert detector.sizes == sizes


def test_get_calibrated_detector_works_if_nexus_component_name_is_missing(
    nexus_detector, transform
):
    del nexus_detector['nexus_component_name']
    detector = get_calibrated_detector(nexus_detector, transform=transform)
    assert detector.sizes == nexus_detector['data'].sizes


def test_get_calibrated_detector_adds_offset_to_position(
    nexus_detector, transform
) -> None:
    offset = sc.vector([0.1, 0.2, 0.3], unit='m')
    detector = get_calibrated_detector(
        nexus_detector, transform=transform, offset=offset
    )
    position = (
        compute_component_position(nexus_detector)['data'].coords['position'] + offset
    )
    assert detector.coords['position'].sizes == {'detector_number': 6}
    assert_identical(detector.coords['position'], position)


def test_get_calibrated_detector_adds_per_pixel_offset_to_position(
    nexus_detector, transform
) -> None:
    offset = sc.vectors(
        dims=['detector_number'], values=np.arange(18.0).reshape(6, 3), unit='mm'
    )
    detector = get_calibrated_detector(
        nexus_detector, transform=transform, offset=offset
    )
    position = compute_component_position(nexus_detector)['data'].coords[
        'position'
    ] + offset.to(unit='m')
    assert_identical(detector.coords['position'], position)


def test_get_calibrated_detector_position_dims_matches_data_dims(
    nexus_detector, transform
) -> None:
    nexus_detector2d = nexus_detector.fold('detector_number', sizes={'y': 2, 'x': 3})
    nexus_detector2d['data'].coords['x_pixel_offset'] = sc.linspace(
        'x', 0, 1, num=3, unit='m'
    )
    nexus_detector2d['data'].coords['y_pixel_offset'] = sc.linspace(
        'y', 0, 1, num=2, unit='m'
    )
    offset = sc.vector([0.1, 0.2, 0.3], unit='m')
    detector = get_calibrated_detector(
        nexus_detector2d, transform=transform, offset=offset
    )
    assert detector.sizes == {'y': 2, 'x': 3}
    assert detector.coords['position'].sizes == {'y': 2, 'x': 3}


@pytest.mark.parametrize(
    'transform_value',
    [
        sc.spatial.translation(value=[1.0, 2.0, 3.0], unit='m'),
        sc.spatial.rotations_from_rotvecs(sc.vector([0.1, 0.2, 0.3], unit='rad')),
    ],
)
def test_get_calibrated_detector_position_unit_matches_offset_unit(
    nexus_detector, transform_value
) -> None:
    transform = NeXusTransformation(transform_value)
    nexus_detector['data'].coords['x_pixel_offset'] = (
        nexus_detector['data'].coords['x_pixel_offset'].to(unit='mm')
    )
    offset = sc.vector([0.1, 0.2, 0.3], unit='m')
    detector = get_calibrated_detector(
        nexus_detector, transform=transform, offset=offset
    )
    assert detector.coords['position'].unit == 'mm'


def test_get_calibrated_detector_forwards_coords(nexus_detector, transform) -> None:
    nexus_detector['data'].coords['abc'] = sc.scalar(1.2)
    detector = get_calibrated_detector(nexus_detector, transform=transform)
    assert 'abc' in detector.coords


def test_get_calibrated_detector_forwards_masks(
    nexus_detector,
    transform,
) -> None:
    nexus_detector['data'].masks['mymask'] = sc.scalar(False)
    detector = get_calibrated_detector(nexus_detector, transform=transform)
    assert 'mymask' in detector.masks


def test_get_calibrated_detector_with_time_dependent_transformation(
    time_dependent_depends_on: snx.TransformationChain,
) -> None:
    """Test that get_calibrated_detector works with time-dependent transformations.

    This test verifies that when a transformation is time-dependent and resolved
    to a specific time interval, the detector positions are correctly computed
    using the transformation value at that time.
    """
    # Create a simple detector with pixel offsets
    detector_number = sc.arange('detector_number', 4, unit=None)
    data = sc.DataArray(
        sc.empty_like(detector_number),
        coords={
            'detector_number': detector_number,
            'x_pixel_offset': sc.array(
                dims=['detector_number'], values=[0.0, 0.1, 0.2, 0.3], unit='m'
            ),
            'y_pixel_offset': sc.zeros(dims=['detector_number'], shape=[4], unit='m'),
            'z_pixel_offset': sc.zeros(dims=['detector_number'], shape=[4], unit='m'),
        },
    )
    nexus_detector = workflow.NeXusComponent[snx.NXdetector, SampleRun](
        sc.DataGroup(
            data=data,
            depends_on=time_dependent_depends_on,
            nexus_component_name='detector1',
        )
    )

    # Resolve the time-dependent transformation to a specific time interval
    # Using the middle time bin (time index 1): translation of (1, 2, 0) m
    transform = workflow.to_transformation(
        time_dependent_depends_on,
        TimeInterval(slice(1, 2)),
    )

    # Get the calibrated detector
    detector = get_calibrated_detector(nexus_detector, transform=transform)

    # Verify the detector has the correct structure
    assert detector.sizes == {'detector_number': 4}
    assert 'position' in detector.coords
    assert detector.coords['position'].sizes == {'detector_number': 4}

    # Verify the positions are correctly computed
    # The transformation: translate (1, 0, 0) then translate (0, 2, 0)
    # Combined with pixel offsets in x: [0.0, 0.1, 0.2, 0.3]
    # Expected positions:
    # [(1.0, 2.0, 0.0), (1.1, 2.0, 0.0), (1.2, 2.0, 0.0), (1.3, 2.0, 0.0)]
    expected_x = sc.array(
        dims=['detector_number'], values=[1.0, 1.1, 1.2, 1.3], unit='m'
    )
    expected_y = sc.array(
        dims=['detector_number'], values=[2.0, 2.0, 2.0, 2.0], unit='m'
    )
    expected_z = sc.array(
        dims=['detector_number'], values=[0.0, 0.0, 0.0, 0.0], unit='m'
    )

    assert sc.allclose(
        detector.coords['position'].fields.x, expected_x, rtol=sc.scalar(1e-10)
    )
    assert sc.allclose(
        detector.coords['position'].fields.y, expected_y, rtol=sc.scalar(1e-10)
    )
    assert sc.allclose(
        detector.coords['position'].fields.z, expected_z, rtol=sc.scalar(1e-10)
    )


@pytest.fixture
def calibrated_detector() -> workflow.EmptyDetector[SampleRun]:
    detector_number = sc.arange('detector_number', 6, unit=None)
    return workflow.EmptyDetector[SampleRun](
        sc.DataArray(
            sc.empty_like(detector_number),
            coords={
                'position': sc.vector([1.0, 2.0, 3.0], unit='m'),
                'detector_number': detector_number,
            },
        ).fold('detector_number', sizes={'xpixel': 2, 'ypixel': 3})
    )


@pytest.fixture
def detector_event_data() -> workflow.NeXusData[snx.NXdetector, SampleRun]:
    content = sc.DataArray(
        sc.ones(dims=['event'], shape=[17], unit='counts'),
        coords={'event_id': sc.arange('event', 17, unit=None) % sc.index(6)},
    )
    weights = sc.bins(data=content, dim='event')
    return workflow.NeXusData[snx.NXdetector, SampleRun](
        sc.DataArray(
            weights,
            coords={
                'event_time_zero': sc.linspace(
                    dim=weights.dim, start=0, stop=1, num=weights.size, unit='s'
                )
            },
        )
    )


def test_assemble_detector_data_groups_events_by_detector_number(
    calibrated_detector, detector_event_data
) -> None:
    detector = workflow.assemble_detector_data(calibrated_detector, detector_event_data)
    assert detector.is_binned
    assert_identical(
        detector.coords['detector_number'],
        calibrated_detector.coords['detector_number'],
    )
    # 17 events with arange%6 event_id, so 2 events in last bin
    assert_identical(
        detector.data.bins.size(),
        sc.array(dims=('xpixel', 'ypixel'), values=[[3, 3, 3], [3, 3, 2]], unit=None),
    )


def test_assemble_detector_data_does_not_add_event_id_coord(
    calibrated_detector, detector_event_data
) -> None:
    detector = workflow.assemble_detector_data(calibrated_detector, detector_event_data)
    assert 'event_id' not in detector.coords


def test_assemble_detector_data_adds_variances_to_weights(
    calibrated_detector, detector_event_data
) -> None:
    detector = workflow.assemble_detector_data(calibrated_detector, detector_event_data)
    assert detector_event_data.values[0].variances is None
    assert detector.values[0].variances is not None
    assert_identical(sc.variances(detector), sc.values(detector))


def test_assemble_detector_preserves_coords(calibrated_detector, detector_event_data):
    calibrated_detector.coords['abc'] = sc.scalar(1.2)
    detector = workflow.assemble_detector_data(calibrated_detector, detector_event_data)
    assert 'abc' in detector.coords


def test_assemble_detector_preserves_masks(calibrated_detector, detector_event_data):
    calibrated_detector.masks['mymask'] = sc.scalar(False)
    detector = workflow.assemble_detector_data(calibrated_detector, detector_event_data)
    assert 'mymask' in detector.masks


@pytest.fixture
def nexus_monitor(
    depends_on: snx.TransformationChain,
) -> workflow.NeXusComponent[Monitor1, SampleRun]:
    data = sc.DataArray(sc.scalar(1.2), coords={'something': sc.scalar(13)})
    return workflow.NeXusComponent[Monitor1, SampleRun](
        sc.DataGroup(data=data, depends_on=depends_on)
    )


def test_get_calibrated_monitor_extracts_data_field_from_nexus_monitor(
    nexus_monitor,
) -> None:
    monitor = workflow.get_calibrated_monitor(
        nexus_monitor,
        offset=workflow.no_offset,
        transform=NeXusTransformation.from_chain(
            workflow.get_transformation_chain(nexus_monitor, {}),
        ),
    )
    assert_identical(
        monitor.drop_coords('position'),
        compute_component_position(nexus_monitor)['data'],
    )


def test_get_calibrated_monitor_subtracts_offset_from_position(
    nexus_monitor,
) -> None:
    offset = sc.vector([0.1, 0.2, 0.3], unit='m')
    monitor = workflow.get_calibrated_monitor(
        nexus_monitor,
        offset=offset,
        transform=NeXusTransformation.from_chain(
            workflow.get_transformation_chain(nexus_monitor, {}),
        ),
    )
    assert_identical(monitor.coords['position'], sc.vector([1.1, 2.2, 3.3], unit='m'))


def test_get_calibrated_monitor_without_transformations_is_at_offset() -> None:
    depends_on = snx.TransformationChain(parent='/entry/instrument/mon', value='.')
    nexus_monitor = workflow.NeXusComponent[Monitor1, SampleRun](
        sc.DataGroup(data=sc.DataArray(sc.scalar(1.2)), depends_on=depends_on)
    )
    offset = sc.vector([0.1, 0.2, 0.3], unit='m')
    monitor = workflow.get_calibrated_monitor(
        nexus_monitor,
        offset=offset,
        transform=NeXusTransformation.from_chain(depends_on),
    )
    assert_identical(monitor.coords['position'], offset)


def test_get_calibrated_monitor_with_time_dependent_transformation(
    time_dependent_depends_on: snx.TransformationChain,
) -> None:
    """Test that get_calibrated_monitor works with time-dependent transformations.

    This test verifies that when a transformation is time-dependent and resolved
    to a specific time interval, the monitor position is correctly computed using
    the transformation value at that time.
    """
    # Create a simple monitor
    data = sc.DataArray(sc.scalar(1.2), coords={'something': sc.scalar(13)})
    nexus_monitor = workflow.NeXusComponent[Monitor1, SampleRun](
        sc.DataGroup(data=data, depends_on=time_dependent_depends_on)
    )

    # Resolve the time-dependent transformation to a specific time interval
    # Using the middle time bin (time index 1): translation of (1, 2, 0) m
    transform = workflow.to_transformation(
        time_dependent_depends_on,
        TimeInterval(slice(1, 2)),
    )

    # Get the calibrated monitor
    monitor = workflow.get_calibrated_monitor(
        nexus_monitor, transform=transform, offset=workflow.no_offset
    )

    # Verify the monitor has the correct structure
    assert 'position' in monitor.coords

    # Verify the position is correctly computed
    # The transformation: translate (1, 0, 0) then translate (0, 2, 0)
    # Applied to origin gives position (1, 2, 0)
    expected_position = sc.vector([1.0, 2.0, 0.0], unit='m')
    assert sc.allclose(
        monitor.coords['position'], expected_position, rtol=sc.scalar(1e-10)
    )


@pytest.fixture
def calibrated_monitor() -> workflow.EmptyMonitor[SampleRun, Monitor1]:
    return workflow.EmptyMonitor[SampleRun, Monitor1](
        sc.DataArray(
            sc.scalar(0),
            coords={'position': sc.vector([1.0, 2.0, 3.0], unit='m')},
        )
    )


@pytest.fixture
def monitor_event_data() -> workflow.NeXusData[Monitor1, SampleRun]:
    content = sc.DataArray(sc.ones(dims=['event'], shape=[17], unit='counts'))
    weights = sc.bins(data=content, dim='event')
    return workflow.NeXusData[Monitor1, SampleRun](
        sc.DataArray(
            weights,
            coords={
                'event_time_zero': sc.linspace(
                    dim=weights.dim, start=0, stop=1, num=weights.size, unit='s'
                )
            },
        )
    )


@pytest.fixture
def monitor_histogram_data() -> workflow.NeXusData[Monitor1, SampleRun]:
    time = sc.epoch(unit='ns') + sc.arange('time', 1, 6, unit='s').to(unit='ns')
    frame_time = sc.arange('frame_time', 12, unit='ms').to(unit='ns')
    return workflow.NeXusData[Monitor1, SampleRun](
        sc.DataArray(
            10.0
            * sc.arange('x', 5 * 12, unit='counts').fold(
                'x', sizes={'time': 5, 'frame_time': 12}
            ),
            coords={'time': time, 'frame_time': frame_time},
        )
    )


def test_assemble_monitor_data_adds_events_as_values_and_coords(
    calibrated_monitor, monitor_event_data
) -> None:
    monitor_data = workflow.assemble_monitor_data(
        calibrated_monitor, monitor_event_data
    )
    assert_identical(
        monitor_data.drop_coords(tuple(calibrated_monitor.coords)), monitor_event_data
    )


def test_assemble_monitor_data_adds_variances_to_events(
    calibrated_monitor, monitor_event_data
) -> None:
    monitor_data = workflow.assemble_monitor_data(
        calibrated_monitor, monitor_event_data
    )
    assert_identical(
        sc.variances(monitor_data.drop_coords(tuple(calibrated_monitor.coords))),
        monitor_event_data,
    )


def test_assemble_monitor_data_adds_histogram_as_values_and_coords(
    calibrated_monitor, monitor_histogram_data
) -> None:
    monitor_data = workflow.assemble_monitor_data(
        calibrated_monitor, monitor_histogram_data
    )
    assert_identical(
        monitor_data.drop_coords(tuple(calibrated_monitor.coords)),
        monitor_histogram_data,
    )


def test_assemble_monitor_data_adds_variances_to_weights(
    calibrated_monitor, monitor_histogram_data
) -> None:
    monitor_data = workflow.assemble_monitor_data(
        calibrated_monitor, monitor_histogram_data
    )
    assert_identical(
        sc.variances(monitor_data.drop_coords(tuple(calibrated_monitor.coords))),
        monitor_histogram_data,
    )


def test_assemble_monitor_preserves_coords(calibrated_monitor, monitor_event_data):
    calibrated_monitor.coords['abc'] = sc.scalar(1.2)
    monitor_data = workflow.assemble_monitor_data(
        calibrated_monitor, monitor_event_data
    )
    assert 'abc' in monitor_data.coords


def test_assemble_monitor_preserves_masks(calibrated_monitor, monitor_event_data):
    calibrated_monitor.masks['mymask'] = sc.scalar(False)
    monitor_data = workflow.assemble_monitor_data(
        calibrated_monitor, monitor_event_data
    )
    assert 'mymask' in monitor_data.masks


def test_load_event_monitor_workflow(loki_tutorial_sample_run_60250: Path) -> None:
    wf = LoadMonitorWorkflow(run_types=[SampleRun], monitor_types=[Monitor1])
    wf[Filename[SampleRun]] = loki_tutorial_sample_run_60250
    wf[NeXusName[Monitor1]] = 'monitor_1'
    da = wf.compute(RawMonitor[SampleRun, Monitor1])
    assert 'position' in da.coords
    assert da.is_binned
    assert da.dims == ('event_time_zero',)
    assert da.bins.constituents['data'].variances is not None


def test_load_histogram_monitor_workflow(dream_coda_test_file: Path) -> None:
    wf = LoadMonitorWorkflow(run_types=[SampleRun], monitor_types=[Monitor1])
    wf[Filename[SampleRun]] = dream_coda_test_file
    wf[NeXusName[Monitor1]] = 'monitor_bunker'
    da = wf.compute(RawMonitor[SampleRun, Monitor1])
    assert 'position' in da.coords
    assert not da.is_binned
    assert set(da.dims) == {'time', 'frame_time'}
    assert 'time' in da.coords.keys()
    assert 'frame_time' in da.coords.keys()
    assert da.variances is not None


@pytest.fixture
def histogram_monitor_with_auxiliary_signals(tmp_path: Path) -> Path:
    """Histogram monitor in the layout the file writer uses for da00 data."""
    path = tmp_path / 'monitor.nxs'
    with h5py.File(path, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        instrument = entry.create_group('instrument')
        instrument.attrs['NX_class'] = 'NXinstrument'
        monitor = instrument.create_group('monitor')
        monitor.attrs['NX_class'] = 'NXmonitor'
        monitor['depends_on'] = 'transformations/translation'
        transformations = monitor.create_group('transformations')
        transformations.attrs['NX_class'] = 'NXtransformations'
        translation = transformations.create_dataset('translation', data=1.5)
        translation.attrs.update(
            units='m', transformation_type='translation', vector=[0, 0, 1]
        )
        translation.attrs['depends_on'] = '.'
        data = monitor.create_group('data')
        data.attrs.update(
            NX_class='NXdata',
            signal='signal',
            axes=['time', 'frame_time'],
            auxiliary_signals=['frame_total'],
        )
        data['signal'] = np.ones((3, 4), dtype='int32')
        data['signal'].attrs['units'] = 'counts'
        data['time'] = np.arange(3, dtype='uint64')
        data['time'].attrs['units'] = 'ns'
        data['frame_time'] = np.arange(5, dtype='int64')
        data['frame_time'].attrs['units'] = 'ns'
        data['frame_total'] = np.ones((3, 2), dtype='int32')
        data['frame_total'].attrs['units'] = 'counts'
        data['reference_time'] = np.zeros((3, 2), dtype='int64')
        data['reference_time'].attrs['units'] = 'us'
    return path


def test_load_histogram_monitor_with_auxiliary_signals(
    histogram_monitor_with_auxiliary_signals: Path,
) -> None:
    wf = LoadMonitorWorkflow(run_types=[SampleRun], monitor_types=[Monitor1])
    wf[Filename[SampleRun]] = histogram_monitor_with_auxiliary_signals
    wf[NeXusName[Monitor1]] = 'monitor'
    da = wf.compute(RawMonitor[SampleRun, Monitor1])
    assert da.sizes == {'time': 3, 'frame_time': 4}
    assert set(da.coords) == {'time', 'frame_time', 'position'}
    assert_identical(da.coords['position'], sc.vector([0.0, 0.0, 1.5], unit='m'))


def test_load_detector_workflow(loki_tutorial_sample_run_60250: Path) -> None:
    wf = LoadDetectorWorkflow(run_types=[SampleRun])
    wf[Filename[SampleRun]] = loki_tutorial_sample_run_60250
    wf[NeXusName[snx.NXdetector]] = 'larmor_detector'
    da = wf.compute(RawDetector[SampleRun])
    assert 'position' in da.coords
    assert da.is_binned
    assert da.dims == ('detector_number',)


def test_load_histogram_detector_workflow(tbl_commissioning_orca_file: Path) -> None:
    wf = LoadDetectorWorkflow(run_types=[SampleRun])
    wf[Filename[SampleRun]] = tbl_commissioning_orca_file
    wf[NeXusName[snx.NXdetector]] = 'orca_detector'
    da = wf.compute(RawDetector[SampleRun])
    assert 'position' in da.coords
    assert not da.is_binned
    assert 'time' in da.dims
    assert da.ndim == 3


def test_load_empty_histogram_detector_workflow(
    tbl_commissioning_orca_file: Path,
) -> None:
    wf = LoadDetectorWorkflow(run_types=[SampleRun])
    wf[Filename[SampleRun]] = tbl_commissioning_orca_file
    wf[NeXusName[snx.NXdetector]] = 'orca_detector'
    da = wf.compute(EmptyDetector[SampleRun])
    assert 'position' in da.coords
    assert not da.is_binned
    # The empty detector has no time dimension, only the dimensions of the geometry
    assert 'time' not in da.dims
    assert da.ndim == 2


def test_load_detector_workflow_uses_pixel_positions_for_empty_detector(
    loki_tutorial_sample_run_60250: Path,
) -> None:
    wf = LoadDetectorWorkflow(run_types=[SampleRun])
    wf[Filename[SampleRun]] = loki_tutorial_sample_run_60250
    wf[NeXusName[snx.NXdetector]] = 'larmor_detector'
    positions = wf.compute(DetectorPixelPositions[SampleRun])
    shifted = positions + sc.vector([0.0, 0.0, 1.0], unit=positions.unit)
    wf[DetectorPixelPositions[SampleRun]] = shifted
    da = wf.compute(EmptyDetector[SampleRun])
    assert_identical(da.coords['position'], shifted)


@pytest.mark.parametrize('preopen', [True, False])
def test_generic_nexus_workflow(
    preopen: bool, loki_tutorial_sample_run_60250: Path
) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[Monitor1])
    wf[Filename[SampleRun]] = loki_tutorial_sample_run_60250
    wf[NeXusName[Monitor1]] = 'monitor_1'
    wf[NeXusName[snx.NXdetector]] = 'larmor_detector'
    wf[PreopenNeXusFile] = preopen
    da = wf.compute(RawDetector[SampleRun])
    assert 'position' in da.coords
    assert da.is_binned
    assert da.dims == ('detector_number',)
    da = wf.compute(RawMonitor[SampleRun, Monitor1])
    assert 'position' in da.coords
    assert da.is_binned
    assert da.dims == ('event_time_zero',)


def test_generic_nexus_workflow_load_choppers(bifrost_simulated_elastic: Path) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[Filename[SampleRun]] = bifrost_simulated_elastic
    choppers = wf.compute(RawChoppers[SampleRun])

    assert choppers.keys() == {
        '005_PulseShapingChopper',
        '006_PulseShapingChopper2',
        '019_FOC1',
        '048_FOC2',
        '095_BWC1',
        '096_BWC2',
    }
    chopper = choppers['005_PulseShapingChopper']
    assert 'position' in chopper
    assert 'rotation_speed' in chopper
    assert chopper['slit_edges'].shape == (2,)


def test_generic_nexus_workflow_load_beamline_metadata(
    bifrost_simulated_elastic: Path,
) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[Filename[SampleRun]] = bifrost_simulated_elastic
    beamline = wf.compute(Beamline[SampleRun])

    assert beamline.name == 'BIFROST'
    assert beamline.facility == 'ESS'
    assert beamline.site == 'ESS'


def test_generic_nexus_workflow_load_source_metadata(
    dream_coda_test_file: Path,
) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[Filename[SampleRun]] = dream_coda_test_file
    source = wf.compute(Source[SampleRun])

    assert source.name == 'ESS'
    assert source.probe == RadiationProbe.Neutron
    assert source.source_type == SourceType.SpallationNeutronSource


def test_generic_nexus_workflow_load_measurement_metadata(
    loki_tutorial_sample_run_60250: Path, loki_tutorial_background_run_60248: Path
) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[Filename[SampleRun]] = loki_tutorial_sample_run_60250
    wf[Filename[BackgroundRun]] = loki_tutorial_background_run_60248
    measurement = wf.compute(Measurement[SampleRun])

    assert measurement.title == 'My experiment'
    assert measurement.experiment_id == 'p1234'
    assert measurement.start_time == datetime(2022, 2, 28, 21, 15, 0, tzinfo=UTC)
    assert measurement.end_time == datetime(2032, 2, 29, 9, 15, 0, tzinfo=UTC)
    assert measurement.run_number is None
    assert measurement.experiment_doi is None


def test_generic_nexus_workflow_includes_only_given_run_and_monitor_types() -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[Monitor2, Monitor1])
    graph = wf.underlying_graph

    # Check some examples to avoid relying entirely on complicated loops below.
    assert RawDetector[SampleRun] in graph
    assert RawDetector[BackgroundRun] not in graph
    assert RawMonitor[SampleRun, Monitor1] in graph
    assert RawMonitor[SampleRun, Monitor2] in graph
    assert RawMonitor[SampleRun, Monitor3] not in graph
    assert RawMonitor[BackgroundRun, Monitor1] not in graph
    assert RawMonitor[BackgroundRun, Monitor2] not in graph
    assert RawMonitor[BackgroundRun, Monitor3] not in graph
    assert RawChoppers[SampleRun] in graph
    assert RawChoppers[BackgroundRun] not in graph

    assert NeXusComponentLocationSpec[Monitor1, SampleRun] in graph
    assert NeXusComponentLocationSpec[Monitor2, SampleRun] in graph
    assert NeXusComponentLocationSpec[Monitor3, SampleRun] not in graph
    assert NeXusComponentLocationSpec[snx.NXdetector, SampleRun] in graph
    assert NeXusComponentLocationSpec[snx.NXsample, SampleRun] in graph
    assert NeXusComponentLocationSpec[snx.NXsource, SampleRun] in graph
    assert NeXusComponentLocationSpec[Monitor1, BackgroundRun] not in graph
    assert NeXusComponentLocationSpec[Monitor2, BackgroundRun] not in graph
    assert NeXusComponentLocationSpec[Monitor3, BackgroundRun] not in graph
    assert NeXusComponentLocationSpec[snx.NXdetector, BackgroundRun] not in graph
    assert NeXusComponentLocationSpec[snx.NXsample, BackgroundRun] not in graph
    assert NeXusComponentLocationSpec[snx.NXsource, BackgroundRun] not in graph

    excluded_run_types = set(RunType.__constraints__) - {SampleRun}
    excluded_monitor_types = set(MonitorType.__constraints__) - {Monitor1, Monitor2}
    for node in graph:
        assert_not_contains_type_arg(node, excluded_run_types)
        assert_not_contains_type_arg(node, excluded_monitor_types)


def test_generic_nexus_workflow_includes_only_given_run_types() -> None:
    wf = GenericNeXusWorkflow(
        run_types=[EmptyBeamRun],
        monitor_types=[Monitor1, Monitor2, Monitor3],
    )
    graph = wf.underlying_graph

    # Check some examples to avoid relying entirely on complicated loops below.
    assert RawDetector[EmptyBeamRun] in graph
    assert RawDetector[SampleRun] not in graph
    assert RawMonitor[EmptyBeamRun, Monitor1] in graph
    assert RawMonitor[EmptyBeamRun, Monitor2] in graph
    assert RawMonitor[EmptyBeamRun, Monitor3] in graph
    assert RawMonitor[SampleRun, Monitor1] not in graph
    assert RawMonitor[SampleRun, Monitor2] not in graph
    assert RawMonitor[SampleRun, Monitor3] not in graph
    assert RawChoppers[EmptyBeamRun] in graph
    assert RawChoppers[SampleRun] not in graph

    excluded_run_types = set(RunType.__constraints__) - {EmptyBeamRun}
    for node in graph:
        assert_not_contains_type_arg(node, excluded_run_types)


def test_generic_nexus_workflow_includes_only_given_monitor_types() -> None:
    wf = GenericNeXusWorkflow(
        run_types=[SampleRun, BackgroundRun],
        monitor_types=[Monitor1],
    )
    graph = wf.underlying_graph

    # Check some examples to avoid relying entirely on complicated loops below.
    assert RawDetector[SampleRun] in graph
    assert RawDetector[BackgroundRun] in graph
    assert RawMonitor[SampleRun, Monitor1] in graph
    assert RawMonitor[SampleRun, Monitor2] not in graph
    assert RawMonitor[SampleRun, Monitor3] not in graph
    assert RawMonitor[BackgroundRun, Monitor1] in graph
    assert RawMonitor[BackgroundRun, Monitor2] not in graph
    assert RawMonitor[BackgroundRun, Monitor3] not in graph
    assert RawChoppers[SampleRun] in graph
    assert RawChoppers[BackgroundRun] in graph

    excluded_monitor_types = set(MonitorType.__constraints__) - {Monitor1}
    for node in graph:
        assert_not_contains_type_arg(node, excluded_monitor_types)


def assert_not_contains_type_arg(node: object, excluded: set[type]) -> None:
    assert not any(arg in excluded for arg in getattr(node, "__args__", ())), (
        f"Node {node} contains one of {excluded!r}"
    )


def test_generic_nexus_workflow_load_custom_field_user_affiliation(
    loki_tutorial_sample_run_60250: Path,
) -> None:
    class UserAffiliation(sl.Scope[RunType, str], str):
        """User affiliation."""

    def load_user_affiliation(
        file: NeXusFileSpec[RunType], path: NeXusName[UserAffiliation[RunType]]
    ) -> UserAffiliation[RunType]:
        return UserAffiliation[RunType](
            load_from_path(NeXusLocationSpec(filename=file.value, component_name=path))
        )

    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf.insert(load_user_affiliation)
    wf[Filename[SampleRun]] = loki_tutorial_sample_run_60250
    # Path is relative to the top-level '/entry'
    wf[NeXusName[UserAffiliation[SampleRun]]] = 'user_0/affiliation'
    affiliation = wf.compute(UserAffiliation[SampleRun])
    assert affiliation == 'ESS'


def test_generic_nexus_workflow_load_custom_group_user(
    loki_tutorial_sample_run_60250: Path,
) -> None:
    class UserInfo(sl.Scope[RunType, str], str):
        """User info."""

    def load_user_info(
        file: NeXusFileSpec[RunType], path: NeXusName[UserInfo[RunType]]
    ) -> UserInfo[RunType]:
        return UserInfo[RunType](
            load_from_path(NeXusLocationSpec(filename=file.value, component_name=path))
        )

    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf.insert(load_user_info)
    wf[Filename[SampleRun]] = loki_tutorial_sample_run_60250
    # Path is relative to the top-level '/entry'
    wf[NeXusName[UserInfo]] = 'user_0'
    user_info = wf.compute(UserInfo[SampleRun])
    assert user_info['affiliation'] == 'ESS'
    assert user_info['name'] == 'John Doe'


def _make_chopper_log(values):
    if values.size == 1:
        values = sc.concat([values], dim='time')

    return sc.DataArray(
        data=values.rename_dims({values.dim: 'time'}),
        coords={
            'time': sc.datetime('2022-01-01T00:00:00'),
            'average_value': values.mean(),
            'minimum_value': values.min(),
            'maximum_value': values.max(),
        },
    )


def _make_empty_log():
    return sc.DataArray(
        data=sc.array(dims=['time'], values=[]),
        coords={
            'time': sc.datetime('2022-01-01T00:00:00'),
            'average_value': sc.scalar(0.0),
            'minimum_value': sc.scalar(0.0),
            'maximum_value': sc.scalar(0.0),
        },
    )


def test_convert_raw_to_disk_choppers():
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    choppers = sc.DataGroup(
        {
            'chopper1': sc.DataGroup(
                {
                    'position': sc.vector([0, 0, 6], unit='m'),
                    'delay': _make_chopper_log(sc.scalar(0, unit='ns')),
                    'radius': sc.scalar(0.5, unit='m'),
                    'rotation_speed_setpoint': _make_chopper_log(
                        sc.scalar(14.0, unit='Hz')
                    ),
                    'rotation_speed': _make_chopper_log(
                        sc.array(dims=['time'], values=[14.1, 13.9, 14.001], unit='Hz')
                    ),
                    'slit_edges': sc.array(
                        dims=['edge'], values=[7.35, 54.08], unit='deg'
                    ),
                    'beam_position': sc.scalar(0.0, unit='deg'),
                }
            )
        }
    )
    wf[RawChoppers[SampleRun]] = choppers
    disk_choppers = wf.compute(DiskChoppers[SampleRun])
    assert 'chopper1' in disk_choppers
    chopper1 = disk_choppers['chopper1']
    assert sc.identical(chopper1.axle_position, sc.vector([0, 0, 6], unit='m'))
    assert sc.identical(chopper1.phase, sc.scalar(0.0, unit='rad'))
    assert sc.identical(chopper1.radius, sc.scalar(0.5, unit='m'))
    assert sc.identical(chopper1.frequency, sc.scalar(14.0, unit='Hz'))


def test_convert_raw_to_disk_choppers_no_beam_position():
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    choppers = sc.DataGroup(
        {
            'chopper1': sc.DataGroup(
                {
                    'position': sc.vector([0, 0, 6], unit='m'),
                    'delay': _make_chopper_log(sc.scalar(0, unit='ns')),
                    'radius': sc.scalar(0.5, unit='m'),
                    'rotation_speed_setpoint': _make_chopper_log(
                        sc.scalar(14.0, unit='Hz')
                    ),
                    'rotation_speed': _make_chopper_log(
                        sc.array(dims=['time'], values=[14.1, 13.9, 14.001], unit='Hz')
                    ),
                    'slit_edges': sc.array(
                        dims=['edge'], values=[7.35, 54.08], unit='deg'
                    ),
                }
            )
        }
    )
    wf[RawChoppers[SampleRun]] = choppers
    disk_choppers = wf.compute(DiskChoppers[SampleRun])

    assert disk_choppers['chopper1'].beam_position == sc.scalar(0.0, unit='deg'), (
        "Expected default beam position of 0.0 deg when 'beam_position' is missing"
    )


def test_choppers_with_empty_logs_are_dropped_in_conversion_to_disk_choppers():
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    choppers = sc.DataGroup(
        {
            'chopper1': sc.DataGroup(
                {
                    'position': sc.vector([0, 0, 6], unit='m'),
                    'delay': _make_chopper_log(sc.scalar(0, unit='ns')),
                    'radius': sc.scalar(0.5, unit='m'),
                    'rotation_speed_setpoint': _make_chopper_log(
                        sc.scalar(14.0, unit='Hz')
                    ),
                    'rotation_speed': _make_chopper_log(
                        sc.array(dims=['time'], values=[14.1, 13.9, 14.001], unit='Hz')
                    ),
                    'slit_edges': sc.array(
                        dims=['edge'], values=[7.35, 54.08], unit='deg'
                    ),
                }
            ),
            'chopper2': sc.DataGroup(
                {
                    'position': sc.vector([0, 0, 8], unit='m'),
                    'delay': _make_empty_log(),
                    'radius': sc.scalar(0.5, unit='m'),
                    'rotation_speed_setpoint': _make_empty_log(),
                    'rotation_speed': _make_empty_log(),
                    'slit_edges': sc.array(
                        dims=['edge'], values=[7.35, 54.08], unit='deg'
                    ),
                }
            ),
        }
    )

    wf[RawChoppers[SampleRun]] = choppers
    disk_choppers = wf.compute(DiskChoppers[SampleRun])
    assert 'chopper1' in disk_choppers, "Expected 'chopper1'"
    assert 'chopper2' not in disk_choppers, (
        "Expected 'chopper2' to be dropped due to empty logs"
    )


def test_convert_raw_to_disk_choppers_no_setpoint_fallsback_to_rotation_speed():
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    choppers = sc.DataGroup(
        {
            'chopper1': sc.DataGroup(
                {
                    'position': sc.vector([0, 0, 6], unit='m'),
                    'delay': _make_chopper_log(sc.scalar(0, unit='ns')),
                    'radius': sc.scalar(0.5, unit='m'),
                    'rotation_speed': _make_chopper_log(
                        sc.array(dims=['time'], values=[14.0], unit='Hz')
                    ),
                    'slit_edges': sc.array(
                        dims=['edge'], values=[7.35, 54.08], unit='deg'
                    ),
                    'beam_position': sc.scalar(0.0, unit='deg'),
                }
            )
        }
    )
    wf[RawChoppers[SampleRun]] = choppers
    disk_choppers = wf.compute(DiskChoppers[SampleRun])
    assert 'chopper1' in disk_choppers
    chopper1 = disk_choppers['chopper1']
    assert sc.identical(chopper1.frequency, sc.scalar(14.0, unit='Hz'))


def test_convert_raw_to_disk_choppers_moving_position():
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])

    pos = sc.vector([0, 0, 6], unit="m")

    choppers = sc.DataGroup(
        {
            'chopper1': sc.DataGroup(
                {
                    'position': sc.DataArray(
                        data=sc.concat([pos], dim='time'),
                        coords={
                            'time': sc.datetime('2022-01-01T00:00:00'),
                            'average_value': pos,
                            'minimum_value': pos,
                            'maximum_value': pos,
                        },
                    ),
                    'delay': _make_chopper_log(sc.scalar(0, unit='ns')),
                    'radius': sc.scalar(0.5, unit='m'),
                    'rotation_speed_setpoint': _make_chopper_log(
                        sc.scalar(14.0, unit='Hz')
                    ),
                    'rotation_speed': _make_chopper_log(
                        sc.array(dims=['time'], values=[14.1, 13.9, 14.001], unit='Hz')
                    ),
                    'slit_edges': sc.array(
                        dims=['edge'], values=[7.35, 54.08], unit='deg'
                    ),
                    'beam_position': sc.scalar(0.0, unit='deg'),
                }
            )
        }
    )

    wf[RawChoppers[SampleRun]] = choppers
    disk_choppers = wf.compute(DiskChoppers[SampleRun])
    assert sc.identical(
        disk_choppers['chopper1'].axle_position,
        sc.vector([0, 0, 6], unit='m'),
    ), "Expected position to be taken from the first time point of the log"


def test_load_proton_charge(odin_lego_images: Path) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[Filename[SampleRun]] = odin_lego_images
    pc = wf.compute(ProtonCharge[SampleRun])
    assert "time" in pc.coords
    assert "time" in pc.dims
    assert pc.unit == "uC"


def test_load_proton_charge_label_based_time_interval(odin_lego_images: Path) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[Filename[SampleRun]] = odin_lego_images
    unfiltered = wf.compute(ProtonCharge[SampleRun])
    assert unfiltered.sizes['time'] > 0

    wf[TimeInterval[SampleRun]] = TimeInterval(
        slice(
            sc.datetime("2024-08-14T14:15:36", unit='ns'),
            sc.datetime("2024-08-14T14:15:40", unit='ns'),
        )
    )
    filtered = wf.compute(ProtonCharge[SampleRun])
    assert filtered.sizes['time'] > 0
    assert filtered.sizes['time'] < unfiltered.sizes['time']


def test_load_proton_charge_index_based_time_interval(odin_lego_images: Path) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[Filename[SampleRun]] = odin_lego_images
    wf[TimeInterval[SampleRun]] = TimeInterval(slice(1, 3))
    filtered = wf.compute(ProtonCharge[SampleRun])
    assert filtered.sizes['time'] == 2


TRANS1 = '/entry/instrument/comp1/transformations/trans1'
TRANS2 = '/entry/instrument/comp1/transformations/trans2'


@pytest.fixture
def source_group(
    time_dependent_depends_on: snx.TransformationChain,
) -> workflow.NeXusComponent[snx.NXsource, SampleRun]:
    return workflow.NeXusComponent[snx.NXsource, SampleRun](
        sc.DataGroup(depends_on=time_dependent_depends_on)
    )


def test_transformation_override_replaces_value_in_chain(source_group) -> None:
    chain = workflow.get_transformation_chain(
        source_group, {TRANS2: sc.scalar(5.0, unit='m')}
    )
    assert_identical(chain.transformations[TRANS2].value, sc.scalar(5.0, unit='m'))
    assert_identical(chain.transformations[TRANS1].value, sc.scalar(1.0, unit='m'))


def test_transformation_override_resolves_time_dependence(source_group) -> None:
    chain = workflow.get_transformation_chain(
        source_group, {TRANS2: sc.scalar(5.0, unit='m')}
    )
    transform = workflow.to_transformation(chain, TimeInterval(slice(None, None)))
    assert_identical(
        workflow.compute_position(transform), sc.vector([1.0, 5.0, 0.0], unit='m')
    )


def test_transformation_override_does_not_modify_component(source_group) -> None:
    workflow.get_transformation_chain(source_group, {TRANS1: sc.scalar(5.0, unit='m')})
    assert_identical(
        source_group['depends_on'].transformations[TRANS1].value,
        sc.scalar(1.0, unit='m'),
    )


def test_transformation_override_raises_if_path_not_in_chain(source_group) -> None:
    with pytest.raises(KeyError, match='/not/in/chain'):
        workflow.get_transformation_chain(
            source_group, {'/not/in/chain': sc.scalar(5.0, unit='m')}
        )


@pytest.fixture
def multi_source_group(
    depends_on: snx.TransformationChain,
    time_dependent_depends_on: snx.TransformationChain,
) -> workflow.NeXusMultiComponent[snx.NXsource, SampleRun]:
    # Only 'b' has TRANS2, both have TRANS1.
    return workflow.NeXusMultiComponent[snx.NXsource, SampleRun](
        sc.DataGroup(
            a=sc.DataGroup(depends_on=depends_on),
            b=sc.DataGroup(depends_on=time_dependent_depends_on),
        )
    )


def test_multi_transformation_override_applies_to_all_chains_containing_path(
    multi_source_group,
) -> None:
    chains = workflow.get_multi_transformation_chain(
        multi_source_group, {TRANS1: sc.scalar(5.0, unit='m')}
    )
    for chain in chains.values():
        assert_identical(chain.transformations[TRANS1].value, sc.scalar(5.0, unit='m'))


def test_multi_transformation_override_allows_path_missing_from_some_chains(
    multi_source_group,
) -> None:
    chains = workflow.get_multi_transformation_chain(
        multi_source_group, {TRANS2: sc.scalar(5.0, unit='m')}
    )
    assert TRANS2 not in chains['a'].transformations
    assert_identical(
        chains['b'].transformations[TRANS2].value, sc.scalar(5.0, unit='m')
    )


def test_multi_transformation_override_raises_if_path_not_in_any_chain(
    multi_source_group,
) -> None:
    with pytest.raises(KeyError, match='/not/in/chain'):
        workflow.get_multi_transformation_chain(
            multi_source_group, {'/not/in/chain': sc.scalar(5.0, unit='m')}
        )


def test_multi_transformation_override_does_not_modify_components(
    multi_source_group,
) -> None:
    workflow.get_multi_transformation_chain(
        multi_source_group, {TRANS1: sc.scalar(5.0, unit='m')}
    )
    for component in multi_source_group.values():
        assert_identical(
            component['depends_on'].transformations[TRANS1].value,
            sc.scalar(1.0, unit='m'),
        )


@pytest.mark.parametrize(
    'make_workflow',
    [
        lambda: LoadMonitorWorkflow(run_types=[SampleRun], monitor_types=[Monitor1]),
        lambda: LoadDetectorWorkflow(run_types=[SampleRun]),
        lambda: GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[Monitor1]),
    ],
)
def test_workflows_default_to_no_transformation_overrides(
    make_workflow, source_group, time_dependent_depends_on
) -> None:
    wf = make_workflow()
    wf[workflow.NeXusComponent[snx.NXsource, SampleRun]] = source_group
    chain = wf.compute(workflow.NeXusTransformationChain[snx.NXsource, SampleRun])
    assert_identical(
        chain.transformations[TRANS2].value,
        time_dependent_depends_on.transformations[TRANS2].value,
    )


def test_transformation_overrides_only_apply_to_their_component_type(
    time_dependent_depends_on,
) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    group = sc.DataGroup(depends_on=time_dependent_depends_on)
    wf[workflow.NeXusComponent[snx.NXsource, SampleRun]] = group
    wf[workflow.NeXusComponent[snx.NXsample, SampleRun]] = group
    wf[TransformationOverrides[snx.NXsource, SampleRun]] = {
        TRANS1: sc.scalar(5.0, unit='m')
    }

    source, sample = wf.compute(
        (
            workflow.NeXusTransformationChain[snx.NXsource, SampleRun],
            workflow.NeXusTransformationChain[snx.NXsample, SampleRun],
        )
    ).values()

    assert_identical(source.transformations[TRANS1].value, sc.scalar(5.0, unit='m'))
    assert_identical(sample.transformations[TRANS1].value, sc.scalar(1.0, unit='m'))


def test_provider_of_transformation_overrides_reaches_single_and_multi_chains(
    multi_source_group, source_group
) -> None:
    def overrides(
        value: sc.Variable,
    ) -> TransformationOverrides[snx.NXsource, SampleRun]:
        return TransformationOverrides[snx.NXsource, SampleRun]({TRANS1: value})

    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf.insert(overrides)
    wf[sc.Variable] = sc.scalar(5.0, unit='m')
    wf[workflow.NeXusComponent[snx.NXsource, SampleRun]] = source_group
    wf[workflow.NeXusMultiComponent[snx.NXsource, SampleRun]] = multi_source_group

    single, multi = wf.compute(
        (
            workflow.NeXusTransformationChain[snx.NXsource, SampleRun],
            workflow.NeXusMultiTransformationChain[snx.NXsource, SampleRun],
        )
    ).values()

    expected = sc.scalar(5.0, unit='m')
    assert_identical(single.transformations[TRANS1].value, expected)
    assert_identical(multi['a'].transformations[TRANS1].value, expected)
    assert_identical(multi['b'].transformations[TRANS1].value, expected)


def test_transformation_overrides_apply_to_chopper_positions(
    depends_on, time_dependent_depends_on
) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[workflow.NeXusMultiComponent[snx.NXdisk_chopper, SampleRun]] = sc.DataGroup(
        a=sc.DataGroup(depends_on=depends_on),
        b=sc.DataGroup(depends_on=time_dependent_depends_on),
    )
    # Replaces the time-dependent trans2, so the position of 'b' is static.
    wf[TransformationOverrides[snx.NXdisk_chopper, SampleRun]] = {
        TRANS2: sc.scalar(5.0, unit='m')
    }

    choppers = wf.compute(RawChoppers[SampleRun])

    assert_identical(choppers['a']['position'], sc.vector([1.0, 2.0, 3.0], unit='m'))
    assert_identical(choppers['b']['position'], sc.vector([1.0, 5.0, 0.0], unit='m'))


def test_time_dependent_transformation_override_gives_time_dependent_chopper_position(
    time_dependent_depends_on,
) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[workflow.NeXusMultiComponent[snx.NXdisk_chopper, SampleRun]] = sc.DataGroup(
        b=sc.DataGroup(depends_on=time_dependent_depends_on)
    )
    time = sc.array(dims=['time'], values=[0.0, 1.0, 2.0], unit='s')
    value = sc.DataArray(
        sc.array(dims=['time'], values=[3.0, 2.0, 1.0], unit='m'),
        coords={'time': time},
    )
    wf[TransformationOverrides[snx.NXdisk_chopper, SampleRun]] = {TRANS2: value}

    position = wf.compute(RawChoppers[SampleRun])['b']['position']

    expected = sc.DataArray(
        sc.vectors(
            dims=['time'],
            values=[[1.0, 3.0, 0.0], [1.0, 2.0, 0.0], [1.0, 1.0, 0.0]],
            unit='m',
        ),
        coords={'time': time},
    )
    assert_identical(position, expected)


def _tick_events() -> sc.DataArray:
    """Events of four 14 Hz ticks, in the NXevent_data layout."""
    content = sc.DataArray(
        sc.ones(dims=['event'], shape=[8], unit='counts'),
        coords={
            'event_time_offset': sc.arange('event', 8, unit='ms').to(dtype='int32'),
            'event_id': sc.arange('event', 8, unit=None) % sc.index(6),
        },
    )
    etz = sc.datetime('2026-03-01T12:00:00', unit='ns') + sc.arange(
        'event_time_zero', 4
    ) * sc.scalar(1e9 / 14, unit='ns').to(dtype='int64')
    return sc.DataArray(
        sc.bins(
            begin=sc.array(dims=['event_time_zero'], values=[0, 2, 4, 6], unit=None),
            dim='event',
            data=content,
        ),
        coords={'event_time_zero': etz},
    )


def test_source_pulse_pattern_merges_ticks_of_detector_and_event_monitor() -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[Monitor1])
    events = _tick_events()
    etz = events.coords['event_time_zero']
    wf[SourcePulsePattern[SampleRun]] = SourcePulsePattern(
        rate=sc.scalar(7.0, unit='Hz'), reference=etz[0]
    )
    wf[workflow.LoadedNeXusData[snx.NXdetector, SampleRun]] = events
    wf[workflow.LoadedNeXusData[Monitor1, SampleRun]] = events

    expected = merge_ticks_to_source_pulses(
        events, wf.compute(SourcePulsePattern[SampleRun])
    )
    assert expected.sizes == {'event_time_zero': 2}
    assert_identical(
        wf.compute(workflow.NeXusData[snx.NXdetector, SampleRun]), expected
    )
    assert_identical(wf.compute(workflow.NeXusData[Monitor1, SampleRun]), expected)


def test_source_pulse_pattern_does_not_change_histogram_monitor(
    monitor_histogram_data,
) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[Monitor1])
    wf[SourcePulsePattern[SampleRun]] = SourcePulsePattern(
        rate=sc.scalar(7.0, unit='Hz'),
        reference=sc.datetime('2026-03-01T12:00:00', unit='ns'),
    )
    wf[workflow.LoadedNeXusData[Monitor1, SampleRun]] = monitor_histogram_data
    assert_identical(
        wf.compute(workflow.NeXusData[Monitor1, SampleRun]), monitor_histogram_data
    )


def test_source_pulse_pattern_merges_ticks_of_events_loaded_from_file(
    dream_coda_test_file: Path,
) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[Filename[SampleRun]] = dream_coda_test_file
    wf[NeXusName[snx.NXdetector]] = 'mantle_detector'
    loaded = wf.compute(workflow.LoadedNeXusData[snx.NXdetector, SampleRun])
    reference = loaded.coords['event_time_zero'][0]
    wf[SourcePulsePattern[SampleRun]] = SourcePulsePattern(
        rate=sc.scalar(7.0, unit='Hz'), reference=reference
    )

    detector = wf.compute(RawDetector[SampleRun])

    assert loaded.sizes['event_time_zero'] == 2
    events = detector.bins.concat().value
    assert events.sizes == {'event': loaded.bins.size().sum().value}
    assert sc.all(events.coords['event_time_zero'] == reference).value


def test_injected_nexus_data_is_not_merged(dream_coda_test_file: Path) -> None:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[Filename[SampleRun]] = dream_coda_test_file
    wf[NeXusName[snx.NXdetector]] = 'mantle_detector'
    loaded = wf.compute(workflow.LoadedNeXusData[snx.NXdetector, SampleRun])
    etz = loaded.coords['event_time_zero']
    wf[SourcePulsePattern[SampleRun]] = SourcePulsePattern(
        rate=sc.scalar(7.0, unit='Hz'),
        reference=etz[0] + sc.scalar(1e9 / 14, unit='ns').to(dtype='int64'),
    )
    wf[workflow.NeXusData[snx.NXdetector, SampleRun]] = loaded

    detector = wf.compute(RawDetector[SampleRun])

    assert sc.all(
        detector.bins.concat().value.coords['event_time_zero'] == etz[0]
    ).value


def test_source_pulse_pattern_requires_reference_below_14Hz() -> None:
    with pytest.raises(ValueError, match='reference'):
        SourcePulsePattern(rate=sc.scalar(7.0, unit='Hz'))


@pytest.mark.parametrize(
    'reference',
    [
        sc.scalar(0, unit='ns'),
        sc.datetimes(dims=['x'], values=[0], unit='ns'),
        np.datetime64('2026-03-01T12:00:00', 'ns'),
    ],
)
def test_source_pulse_pattern_raises_if_reference_not_datetime_scalar(
    reference,
) -> None:
    with pytest.raises(ValueError, match='reference'):
        SourcePulsePattern(rate=sc.scalar(7.0, unit='Hz'), reference=reference)


@pytest.mark.parametrize(
    'rate',
    [
        sc.scalar(5.0, unit='Hz'),
        sc.scalar(28.0, unit='Hz'),
        sc.scalar(0.0, unit='Hz'),
        sc.scalar(-7.0, unit='Hz'),
    ],
)
def test_source_pulse_pattern_raises_if_rate_not_14Hz_divided_by_whole_number(
    rate: sc.Variable,
) -> None:
    reference = sc.datetime('2026-03-01T12:00:00', unit='ns')
    with pytest.raises(ValueError, match='rate'):
        SourcePulsePattern(rate=rate, reference=reference)


def test_source_pulse_pattern_raises_if_rate_has_no_frequency_unit() -> None:
    with pytest.raises(sc.UnitError):
        SourcePulsePattern(rate=sc.scalar(7.0, unit='m'))


@pytest.mark.parametrize(
    ('rate', 'ticks_per_pulse'),
    [
        (sc.scalar(14, unit='Hz'), 1),
        (sc.scalar(7.0, unit='Hz'), 2),
        (sc.scalar(14 / 3, unit='Hz'), 3),
        (sc.scalar(1000.0, unit='mHz'), 14),
    ],
)
def test_source_pulse_pattern_ticks_per_pulse(
    rate: sc.Variable, ticks_per_pulse: int
) -> None:
    reference = sc.datetime('2026-03-01T12:00:00', unit='ns')
    pattern = SourcePulsePattern(rate=rate, reference=reference)
    assert pattern.ticks_per_pulse == ticks_per_pulse


def test_source_pulse_pattern_period() -> None:
    assert sc.identical(
        SourcePulsePattern().period.to(unit='s'), sc.scalar(1 / 14, unit='s')
    )
    reference = sc.datetime('2026-03-01T12:00:00', unit='ns')
    assert sc.allclose(
        SourcePulsePattern(rate=sc.scalar(1.0, unit='Hz'), reference=reference).period,
        sc.scalar(1.0, unit='s'),
    )


FIRST_TICK_NS = int(
    sc.datetime('2026-03-01T12:00:00', unit='ns').value.astype(np.int64)
)


# Beam pulses of a 1 Hz source: enough spacings for the pattern to be derived.
LOG_TICKS_1HZ = range(0, 14 * 12, 14)


def _tick_ns(ticks) -> np.ndarray:
    """ETZ in ns since the epoch of the given 14 Hz ticks after ``FIRST_TICK_NS``."""
    return FIRST_TICK_NS + (2 * np.asarray(ticks, dtype=np.int64) * 10**9 + 14) // 28


def _iso(ns: int) -> str:
    """ISO 8601 string of ``ns`` since the epoch, as in NXentry/start_time."""
    return str(np.datetime_as_string(np.datetime64(int(ns), 'ns'), timezone='UTC'))


def _write_nx_class(group: h5py.Group, nx_class: str) -> h5py.Group:
    group.attrs['NX_class'] = nx_class
    return group


def _write_time(group: h5py.Group, name: str, ns: np.ndarray) -> None:
    group[name] = ns
    group[name].attrs.update(units='ns', start='1970-01-01T00:00:00Z')


def _write_source_pulse_file(
    path: Path,
    *,
    log_ns: np.ndarray | None,
    source: bool = True,
    start_time: str | None = None,
) -> Path:
    """NeXus file with one event on each of 28 ticks, and the timing log."""
    with h5py.File(path, 'w') as f:
        entry = _write_nx_class(f.create_group('entry'), 'NXentry')
        if start_time is not None:
            entry['start_time'] = start_time
        instrument = _write_nx_class(entry.create_group('instrument'), 'NXinstrument')
        if source:
            nx_source = _write_nx_class(instrument.create_group('source'), 'NXsource')
            if log_ns is not None:
                log = _write_nx_class(
                    nx_source.create_group(workflow.SOURCE_PULSE_LOG), 'NXlog'
                )
                _write_time(log, 'time', log_ns)
                log['value'] = np.arange(len(log_ns))
        detector = _write_nx_class(instrument.create_group('detector'), 'NXdetector')
        detector['detector_number'] = np.arange(1, 3)
        events = _write_nx_class(detector.create_group('events'), 'NXevent_data')
        _write_time(events, 'event_time_zero', _tick_ns(range(28)))
        events['event_index'] = np.arange(28)
        events['event_id'] = np.ones(28, dtype=np.int32)
        events['event_time_offset'] = np.full(28, 1000, dtype=np.int32)
        events['event_time_offset'].attrs['units'] = 'ns'
    return path


def _source_pulse_workflow(path: Path) -> sl.Pipeline:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[Filename[SampleRun]] = path
    wf[NeXusName[snx.NXdetector]] = 'detector'
    return wf


def test_source_pulse_pattern_is_read_from_file(tmp_path: Path) -> None:
    # The first entry is cached from long before the run, on the same pattern.
    log_ns = _tick_ns([-14 * 3600, *LOG_TICKS_1HZ]) + 11
    wf = _source_pulse_workflow(
        _write_source_pulse_file(tmp_path / 'file.nxs', log_ns=log_ns)
    )

    pattern = wf.compute(SourcePulsePattern[SampleRun])
    data = wf.compute(workflow.NeXusData[snx.NXdetector, SampleRun])

    assert pattern.ticks_per_pulse == 14
    assert data.sizes == {'event_time_zero': 2}
    assert data.bins.size().values.tolist() == [14, 14]
    assert data.coords['event_time_zero'].values.view(np.int64).tolist() == (
        _tick_ns([0, 14]).tolist()
    )


def test_source_pulse_pattern_from_file_at_14Hz_leaves_data_unchanged(
    tmp_path: Path,
) -> None:
    log_ns = _tick_ns(range(12)) + 11
    wf = _source_pulse_workflow(
        _write_source_pulse_file(tmp_path / 'file.nxs', log_ns=log_ns)
    )

    assert wf.compute(SourcePulsePattern[SampleRun]) == SourcePulsePattern()
    assert_identical(
        wf.compute(workflow.NeXusData[snx.NXdetector, SampleRun]),
        wf.compute(workflow.LoadedNeXusData[snx.NXdetector, SampleRun]),
    )


def test_source_pulse_pattern_from_preopened_file(tmp_path: Path) -> None:
    log_ns = _tick_ns(LOG_TICKS_1HZ)
    wf = _source_pulse_workflow(
        _write_source_pulse_file(tmp_path / 'file.nxs', log_ns=log_ns)
    )
    wf[PreopenNeXusFile] = PreopenNeXusFile(True)
    assert wf.compute(SourcePulsePattern[SampleRun]).ticks_per_pulse == 14


@pytest.mark.parametrize(
    ('log_ns', 'source'),
    [(None, True), (None, False), (_tick_ns([0]), True)],
    ids=['no-log', 'no-source', 'one-entry'],
)
def test_source_pulse_pattern_without_log_or_enough_entries_falls_back_silently(
    tmp_path: Path, log_ns: np.ndarray | None, source: bool
) -> None:
    # Older files have no log. Files recorded without beam on target hold only the
    # entry cached by the file writer. Warnings are errors in the tests.
    wf = _source_pulse_workflow(
        _write_source_pulse_file(tmp_path / 'file.nxs', log_ns=log_ns, source=source)
    )
    assert wf.compute(SourcePulsePattern[SampleRun]) == SourcePulsePattern()


def test_source_pulse_pattern_without_beam_during_run_falls_back_silently(
    tmp_path: Path,
) -> None:
    # The cached entries precede the run, so no entry is left.
    log_ns = _tick_ns([-14 * 3600, *LOG_TICKS_1HZ])
    wf = _source_pulse_workflow(
        _write_source_pulse_file(
            tmp_path / 'file.nxs', log_ns=log_ns, start_time=_iso(log_ns[-1] + 1)
        )
    )
    assert wf.compute(SourcePulsePattern[SampleRun]) == SourcePulsePattern()


def test_source_pulse_pattern_ignores_log_entries_before_start_time(
    tmp_path: Path,
) -> None:
    # The cached entry is off the pattern of the run. Including it would leave
    # no majority of spacings equal to their common divisor.
    log_ns = _tick_ns([-14 * 3600 - 5, *LOG_TICKS_1HZ])
    wf = _source_pulse_workflow(
        _write_source_pulse_file(
            tmp_path / 'file.nxs', log_ns=log_ns, start_time=_iso(FIRST_TICK_NS)
        )
    )
    assert wf.compute(SourcePulsePattern[SampleRun]).ticks_per_pulse == 14


def test_source_pulse_pattern_warns_and_falls_back_without_majority(
    tmp_path: Path,
) -> None:
    log_ns = _tick_ns(np.cumsum([0, *np.tile([1, 4, 2], 4)]))
    wf = _source_pulse_workflow(
        _write_source_pulse_file(tmp_path / 'file.nxs', log_ns=log_ns)
    )
    with pytest.warns(UserWarning, match='set SourcePulsePattern explicitly'):
        pattern = wf.compute(SourcePulsePattern[SampleRun])
    assert pattern == SourcePulsePattern()


@pytest.fixture
def pixel_mask_ids(tmp_path: Path) -> dict[Path, list[int]]:
    masks = {
        'foo.h5': [2, 3, 5, 7],
        'bar.h5': [42],
    }
    for fname, masked_ids in masks.items():
        path = tmp_path / fname
        masked = sc.array(dims=['id'], values=masked_ids, dtype='int32')
        sc.io.save_hdf5(masked, path)
    return {tmp_path / fname: ids for fname, ids in masks.items()}


@pytest.fixture
def sample_loki_workflow(loki_tutorial_sample_run_60250: Path) -> sl.Pipeline:
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    wf[Filename[SampleRun]] = loki_tutorial_sample_run_60250
    wf[NeXusName[snx.NXdetector]] = 'larmor_detector'
    return wf


def test_pixel_masks_loaded_from_files_applied_to_empty_detector(
    sample_loki_workflow: sl.Pipeline,
    pixel_mask_ids: dict[Path, list[int]],
) -> None:
    sample_loki_workflow[PixelMaskFilenames] = PixelMaskFilenames(list(pixel_mask_ids))

    detector = sample_loki_workflow.compute(EmptyDetector[SampleRun])
    nums = detector.coords['detector_number'].values
    for mask_file, masked_ids in pixel_mask_ids.items():
        loaded_mask = detector.masks[mask_file.name].values
        expected_mask = np.isin(nums, masked_ids)
        assert (loaded_mask == expected_mask).all()


@pytest.mark.parametrize(
    ('locs', 'id_coord', 'use_provider', 'expect_error'),
    [
        # Default is to look at "detector_number", which we don't have
        # since it is renamed to "foo"
        pytest.param(
            None,
            'foo',
            False,
            (KeyError, 'detector_number'),
            id='error-on-missing-default-loc',
        ),
        # If we explicitly provide a list of locs and there isn't a
        # match in the `.coords`, we should get an error...
        pytest.param(
            [],
            'foo',
            False,
            (ValueError, 'no locations'),
            id='error-on-lack-of-matches',
        ),
        # ... and also when there are too many matches
        pytest.param(
            ['foo', 'bar', 'baz'],
            ['foo', 'bar'],  # This duplicates the `detector_number`
            False,
            (ValueError, re.escape("too many locations (['bar', 'foo'])")),
            id='error-on-too-many-matches',
        ),
        # Otherwise, we should be able to either directly supply
        # `MaskIdCoordLocations` or a provider func for it
        pytest.param(
            ['foo', 'bar', 'baz'],
            'baz',
            False,
            None,
            id='locs-via-direct-provision',
        ),
        pytest.param(
            ['foo', 'bar', 'baz'],
            'baz',
            True,
            None,
            id='locs-via-provider-func',
        ),
    ],
)
def test_apply_pixel_masks_to_different_coords(
    sample_loki_workflow: sl.Pipeline,
    pixel_mask_ids: dict[Path, list[int]],
    locs: Collection[str] | None,
    id_coord: str | Collection[str],
    use_provider: bool,
    expect_error: tuple[type[Exception], str] | None,
) -> None:
    def walk_and_rename(
        data: Any,
        old_key: str,
        new_key: str | Collection[str],
    ) -> Any:
        if isinstance(data, sc.DataArray):
            to_walk: list[MutableMapping[str, Any]] = [data.coords, data.masks]
        elif isinstance(data, sc.Dataset):
            to_walk = [data, data.coords]
        elif isinstance(data, MutableMapping):
            to_walk = [data]
        else:
            return data

        if isinstance(new_key, str):
            new_keys: Collection[str] = (new_key,)
        else:
            new_keys = new_key

        for mapping in to_walk:
            if should_replace := old_key in mapping:
                value = walk_and_rename(mapping.pop(old_key), old_key, new_key)
            for key, value in mapping.items():
                mapping[key] = walk_and_rename(value, old_key, new_key)
            if should_replace:
                for key in new_keys:
                    mapping[key] = value
        return data

    def locs_provider() -> MaskIdCoordLocations:
        return MaskIdCoordLocations(None if locs is None else list(locs))

    wf = sample_loki_workflow.copy()
    DetectorPrecursor = workflow.NeXusComponent[snx.NXdetector, SampleRun]
    detector_precursor = walk_and_rename(
        wf.compute(DetectorPrecursor),
        'detector_number',
        id_coord,
    )

    sample_loki_workflow[DetectorPrecursor] = detector_precursor
    sample_loki_workflow[PixelMaskFilenames] = PixelMaskFilenames(list(pixel_mask_ids))
    if use_provider:
        sample_loki_workflow.insert(locs_provider)
    else:
        sample_loki_workflow[MaskIdCoordLocations] = locs

    if expect_error is not None:
        ErrorType, error_message = expect_error
        with pytest.raises(ErrorType, match=error_message):
            sample_loki_workflow.compute(EmptyDetector[SampleRun])
        return

    assert isinstance(id_coord, str)
    detector = sample_loki_workflow.compute(EmptyDetector[SampleRun])
    nums = detector.coords[id_coord].values
    for mask_file, masked_ids in pixel_mask_ids.items():
        loaded_mask = detector.masks[mask_file.name].values
        expected_mask = np.isin(nums, masked_ids)
        assert (loaded_mask == expected_mask).all()
