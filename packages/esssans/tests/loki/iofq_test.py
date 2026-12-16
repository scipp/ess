# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023 Scipp contributors (https://github.com/scipp)
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import ess.loki.data  # noqa: F401
import h5py
import pytest
import sciline
import scipp as sc
from ess import loki, sans
from ess.sans.conversions import ElasticCoordTransformGraph
from ess.sans.types import (
    BackgroundSubtractedIofQ,
    BackgroundSubtractedIofQxy,
    BeamCenter,
    CorrectedDetector,
    CorrectForGravity,
    Denominator,
    DetectorTerm,
    DimsToKeep,
    Filename,
    IntensityQ,
    IntensityQxQy,
    NormalizedQ,
    Numerator,
    PixelMaskFilenames,
    QBins,
    QxBins,
    QyBins,
    ReturnEvents,
    SampleRun,
    UncertaintyBroadcastMode,
    WavelengthBands,
    WavelengthBins,
)
from scipp.testing import assert_identical

from ess.reduce.nexus.merge import MergedRuns, MergeRules


def test_can_create_pipeline(larmor_workflow):
    pipeline = larmor_workflow()
    pipeline[BeamCenter] = sc.vector([0, 0, 0], unit='m')
    pipeline.get(BackgroundSubtractedIofQ)


def test_can_create_pipeline_with_pixel_masks(larmor_workflow):
    pipeline = larmor_workflow(no_masks=False)
    pipeline[PixelMaskFilenames] = loki.data.loki_tutorial_mask_filenames()
    pipeline[BeamCenter] = sc.vector([0, 0, 0], unit='m')
    pipeline.get(BackgroundSubtractedIofQ)


@pytest.mark.parametrize(
    'uncertainties',
    [UncertaintyBroadcastMode.drop, UncertaintyBroadcastMode.upper_bound],
)
@pytest.mark.parametrize('qxy', [False, True])
def test_pipeline_can_compute_IofQ(larmor_workflow, uncertainties, qxy: bool):
    pipeline = larmor_workflow(no_masks=False)
    pipeline[UncertaintyBroadcastMode] = uncertainties
    pipeline[PixelMaskFilenames] = loki.data.loki_tutorial_mask_filenames()
    pipeline[BeamCenter] = sans.beam_center_from_center_of_mass(pipeline)
    if qxy:
        result = pipeline.compute(BackgroundSubtractedIofQxy)
        assert result.dims == ('Qy', 'Qx')
        assert sc.identical(result.coords['Qx'], pipeline.compute(QxBins))
        assert sc.identical(result.coords['Qy'], pipeline.compute(QyBins))
        assert result.sizes['Qx'] == 90
        assert result.sizes['Qy'] == 77
    else:
        result = pipeline.compute(BackgroundSubtractedIofQ)
        assert result.dims == ('Q',)
        assert sc.identical(result.coords['Q'], pipeline.compute(QBins))
        assert result.sizes['Q'] == 100
    if uncertainties == UncertaintyBroadcastMode.drop:
        test_dir = os.path.dirname(os.path.abspath(__file__))
        name = Path(f'reference_IofQ{"xy" if qxy else ""}_{uncertainties}.hdf5')
        reference = sc.io.load_hdf5(test_dir / name)
        assert_identical(result, reference)


@pytest.mark.parametrize(
    'uncertainties',
    [UncertaintyBroadcastMode.drop, UncertaintyBroadcastMode.upper_bound],
)
@pytest.mark.parametrize(
    'target',
    [
        IntensityQ[SampleRun],
        IntensityQxQy[SampleRun],
        BackgroundSubtractedIofQ,
        BackgroundSubtractedIofQxy,
    ],
)
def test_pipeline_can_compute_IofQ_in_event_mode(
    larmor_workflow, uncertainties, target
):
    pipeline = larmor_workflow()
    pipeline[UncertaintyBroadcastMode] = uncertainties
    pipeline[BeamCenter] = sans.beam_center_from_center_of_mass(pipeline)
    reference = pipeline.compute(target)
    pipeline[ReturnEvents] = True
    result = pipeline.compute(target)
    qxy = target in (IntensityQxQy[SampleRun], BackgroundSubtractedIofQxy)
    assert result.is_binned
    assert result.dims == ('Qy', 'Qx') if qxy else ('Q',)
    assert sc.allclose(
        sc.values(reference.data),
        sc.values(result.hist().data),
        # Could be 1e-11, but currently the workflow defaults to float32 data, as
        # returned by ScippNexus. The background subtraction cancels most of the
        # signal, so a single ulp of the unsubtracted intensity shows up here as a
        # much larger deviation.
        rtol=sc.scalar(1e-7),
        atol=sc.scalar(1e-6),
    )
    if uncertainties == UncertaintyBroadcastMode.drop:
        # Could both be 1e-14 if using float64
        tol = sc.scalar(1e-7 if qxy else 1e-10)
    else:
        # Could be 1e-8 if using float64
        tol = sc.scalar(1e-7 if qxy else 1e-9)
    assert sc.allclose(
        sc.variances(reference).data,
        sc.variances(result.hist()).data,
        rtol=tol,
        atol=tol,
    )


@pytest.mark.parametrize('qxy', [False, True])
def test_pipeline_can_compute_IofQ_in_wavelength_bands(larmor_workflow, qxy: bool):
    pipeline = larmor_workflow()
    pipeline[WavelengthBands] = sc.linspace(
        'wavelength',
        pipeline.compute(WavelengthBins).min(),
        pipeline.compute(WavelengthBins).max(),
        11,
    )
    pipeline[BeamCenter] = _compute_beam_center(pipeline)
    result = pipeline.compute(
        BackgroundSubtractedIofQxy if qxy else BackgroundSubtractedIofQ
    )
    assert result.dims == ('band', 'Qy', 'Qx') if qxy else ('band', 'Q')
    assert result.sizes['band'] == 10


@pytest.mark.parametrize('qxy', [False, True])
def test_pipeline_can_compute_IofQ_in_overlapping_wavelength_bands(
    larmor_workflow, qxy: bool
):
    pipeline = larmor_workflow()
    # Bands have double the width
    edges = pipeline.compute(WavelengthBins)
    edges = sc.linspace('band', edges.min(), edges.max(), 12)
    pipeline[WavelengthBands] = sc.concat(
        [edges[:-2], edges[2::]], dim='wavelength'
    ).transpose()
    pipeline[BeamCenter] = _compute_beam_center(pipeline)
    result = pipeline.compute(
        BackgroundSubtractedIofQxy if qxy else BackgroundSubtractedIofQ
    )
    assert result.dims == ('band', 'Qy', 'Qx') if qxy else ('band', 'Q')
    assert result.sizes['band'] == 10


@pytest.mark.parametrize('qxy', [False, True])
def test_pipeline_can_compute_IofQ_in_layers(larmor_workflow, qxy: bool):
    pipeline = larmor_workflow()
    pipeline[DimsToKeep] = ['layer']
    pipeline[BeamCenter] = _compute_beam_center(pipeline)
    result = pipeline.compute(
        BackgroundSubtractedIofQxy if qxy else BackgroundSubtractedIofQ
    )
    assert result.dims == ('layer', 'Qy', 'Qx') if qxy else ('layer', 'Q')
    assert result.sizes['layer'] == 4


def _compute_beam_center(wf: sciline.Pipeline) -> sc.Variable:
    return sans.beam_center_from_center_of_mass(wf)


def _prepare_for_merge(path: Path) -> None:
    """Add what merging requires, and the registry files do not have.

    The files carry the same placeholder start and end time. Merging requires
    non-overlapping runs, so the times are replaced in place, by a range bracketing
    the pulse times of the file. The replacement has the same (fixed) length as the
    placeholder. The files also lack the build info that identifies their template.
    """
    fmt = '%Y-%m-%dT%H:%M:%S.000Z'
    with h5py.File(path, 'r+') as f:
        pulses = f[
            'entry/instrument/larmor_detector/larmor_detector_events/event_time_zero'
        ][()]
        for key, ns in (('start_time', pulses.min()), ('end_time', pulses.max())):
            shift = -1 if key == 'start_time' else 1
            t = datetime.fromtimestamp(int(ns) // 10**9 + shift, tz=timezone.utc)
            f[f'entry/{key}'][()] = t.strftime(fmt).encode()
        build_info = f['entry'].create_group('ess_nexus_build_info')
        build_info.attrs['NX_class'] = 'NXcollection'
        build_info['config_commit'] = 'same for all runs'


def test_pipeline_IofQ_of_merged_run_files_is_sum_over_runs(larmor_workflow, tmp_path):
    runs = [
        loki.data.loki_tutorial_sample_run_60250(),
        loki.data.loki_tutorial_sample_run_60339(),
    ]
    copies = [Path(shutil.copy(run, tmp_path / Path(run).name)) for run in runs]
    for copy in copies:
        _prepare_for_merge(copy)
    merged = MergedRuns(copies, MergeRules())
    assert not merged.check()

    pipeline = larmor_workflow()
    pipeline[BeamCenter] = _compute_beam_center(pipeline)

    def compute(filename: Path | MergedRuns) -> tuple[sc.Variable, sc.Variable]:
        pipeline[Filename[SampleRun]] = filename
        numerator = pipeline.compute(NormalizedQ[SampleRun, Numerator]).hist().data
        denominator = pipeline.compute(NormalizedQ[SampleRun, Denominator]).data
        return sc.values(numerator), sc.values(denominator)

    (num1, den1), (num2, den2), (num_merged, den_merged) = map(
        compute, [*copies, merged]
    )
    # Variances are not compared: uncertainties of the transmission and empty
    # beam are shared by all runs, and treated as correlated in the merged file.
    assert sc.allclose(num_merged, num1 + num2, rtol=sc.scalar(1e-6))
    assert sc.allclose(den_merged, den1 + den2, rtol=sc.scalar(1e-6), equal_nan=True)


def test_beam_center_from_center_of_mass_is_close_to_verified_result(larmor_workflow):
    pipeline = larmor_workflow(no_masks=False)
    pipeline[PixelMaskFilenames] = loki.data.loki_tutorial_mask_filenames()
    center = sans.beam_center_from_center_of_mass(pipeline)
    reference = sc.vector([-0.0291487, -0.0181614, 4.1161], unit='m')
    assert sc.allclose(center, reference)


def test_beam_center_from_center_of_mass_alternative_is_close_to_verified_result(
    larmor_workflow,
):
    pipeline = larmor_workflow(no_masks=False)
    pipeline[PixelMaskFilenames] = loki.data.loki_tutorial_mask_filenames()
    center = sans.beam_center_finder.beam_center_from_center_of_mass_alternative(
        pipeline
    )
    reference = sc.vector([-0.0248743, -0.0166965, 4.12268], unit='m')
    assert sc.allclose(center, reference)


def test_phi_with_gravity(larmor_workflow):
    pipeline = larmor_workflow()
    pipeline[BeamCenter] = _compute_beam_center(pipeline)
    pipeline[CorrectForGravity] = False
    data_no_grav = pipeline.compute(DetectorTerm[SampleRun, Numerator]).flatten(
        to='pixel'
    )
    graph_no_grav = pipeline.compute(ElasticCoordTransformGraph[SampleRun])
    pipeline[CorrectForGravity] = True
    data_with_grav = (
        pipeline.compute(DetectorTerm[SampleRun, Numerator])
        .flatten(to='pixel')
        .hist(wavelength=sc.linspace('wavelength', 1.0, 12.0, 101, unit='angstrom'))
    )
    graph_with_grav = pipeline.compute(ElasticCoordTransformGraph[SampleRun])

    no_grav = data_no_grav.transform_coords(('two_theta', 'phi'), graph_no_grav)
    phi_no_grav = no_grav.coords['phi']
    with_grav = data_with_grav.transform_coords(('two_theta', 'phi'), graph_with_grav)
    phi_with_grav = with_grav.coords['phi'].mean('wavelength')

    assert not sc.identical(phi_no_grav, phi_with_grav)

    # Exclude pixels near y=0, since phi with gravity could drop below y=0 and give a
    # difference of almost 2*pi.
    y = sc.abs(
        pipeline.compute(CorrectedDetector[SampleRun, Numerator])
        .coords['position']
        .fields.y.flatten(to='pixel')
    )
    not_near_origin = y > sc.scalar(0.05, unit='m')
    phi_no_grav = phi_no_grav[not_near_origin]
    phi_with_grav = phi_with_grav[not_near_origin]
    assert sc.all(
        sc.isclose(phi_no_grav, phi_with_grav, atol=sc.scalar(5.0e-3, unit='rad'))
    )

    # Phi is in [-pi, pi], measured from the X axis.
    pos_x = sc.abs(phi_no_grav) < sc.scalar(90.0, unit='deg').to(unit='rad')
    # Phi is larger with gravity, since it gives the position where it would have
    # been detected without gravity. That is, with gravity all points are pulled
    # "up" in the XY plane, so the angle is larger for positive X and smaller for
    # negative X.
    assert sc.all(phi_no_grav[pos_x] < phi_with_grav[pos_x])
    assert sc.all(phi_no_grav[~pos_x] > phi_with_grav[~pos_x])
