# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
import pathlib

import h5py
import numpy as np
import pandas as pd
import sciline
import scipp as sc
from ess.reduce.nexus.types import DetectorBankSizes, Position, SourcePulsePattern
from ess.reduce.uncertainty import UncertaintyBroadcastMode
from ess.reduce.unwrap import GenericUnwrapWorkflow, WavelengthLutMode
from ess.reduce.workflow import register_workflow
from scippnexus import NXsample

from ..reflectometry import supermirror
from ..reflectometry.load import load_h5
from ..reflectometry.types import (
    BeamDivergenceLimits,
    CoordTransformationGraph,
    CorrectedDetector,
    CorrectionsToApply,
    DetectorLtotal,
    DetectorRotation,
    DetectorSpatialResolution,
    Filename,
    LookupTableRelativeErrorThreshold,
    NeutronSourcePosition,
    NeXusDetectorName,
    RawDetector,
    ReferenceRun,
    RunType,
    SampleRotation,
    SampleRotationOffset,
    SampleRun,
    WavelengthBins,
    YIndexLimits,
    ZIndexLimits,
)
from . import corrections
from .corrections import (
    RunNormalization,
    add_coords_masks_and_apply_corrections,
    insert_run_normalization,
)
from .types import BeamMonitor
from .workflow import DETECTOR_BANK_SIZES
from .workflow import providers as general_providers


def parse_metadata_ascii(lines) -> dict:
    """Parse McStas ASCII metadata sections from a file-like iterator."""
    data = {}
    section = None
    for line in lines:
        if line.startswith('begin'):
            _, _, name = line.partition(' ')
            section = {}
        elif line.startswith('end'):
            data.setdefault(name.strip(), []).append(section)
            section = None
        else:
            if section is not None:
                key, _, value = line.partition(': ')
                section[key.strip()] = value.strip()
    return data


def parse_events_ascii(lines) -> sc.DataArray:
    """Parse McStas ASCII events into a Scipp DataArray."""
    meta = {}
    data = []
    for line in lines:
        if line.startswith('#'):
            key, _, value = line[2:].partition(': ')
            if '=' in value:
                key, _, value = value.partition('=')
            meta[key] = value
        else:
            break

    data = pd.read_csv(lines, comment='#', header=None, delimiter=' ')

    if 'ylabel' in meta:
        labels = meta['ylabel'].strip().split(' ')
        if labels[0] == 'p':
            da = sc.DataArray(
                # The squares on the variances is the correct way
                # to load weighted event data.
                # Consult the McStas documentation
                # (section 2.2.1) https://www.mcstas.org/documentation/manual/
                # for more information.
                sc.array(
                    dims=['events'],
                    values=data[0].to_numpy(),
                    variances=data[0].to_numpy() ** 2,
                ),
                coords={
                    label: sc.array(dims=['events'], values=data[i].to_numpy())
                    for i, label in enumerate(labels)
                    if i != 0
                },
            )
            for k, v in meta.items():
                da.coords[k] = sc.scalar(v)
            return da
    raise ValueError('Could not parse the file as a list of events.')


def parse_events_h5(f, events_to_sample_per_unit_weight=None) -> sc.DataArray:
    """Parse McStas HDF5 events into a Scipp DataArray."""
    if isinstance(f, str):
        with h5py.File(f) as ff:
            return parse_events_h5(ff)

    detector, params = load_h5(
        f,
        'NXentry/NXdetector',
        'NXentry/simulation/Param',
    )

    for v in detector.values():
        if v.attrs['NX_class'].decode() == 'NXdata' and 'events' in v:
            data = v
            events = v['events']
            break
    else:
        raise ValueError('Could not locate event data in file.')

    events = events[()]
    if events_to_sample_per_unit_weight is None:
        da = sc.DataArray(
            # The squares on the variances is the correct way to load
            # weighted event data.
            # Consult the McStas documentation
            # (section 2.2.1) https://www.mcstas.org/documentation/manual/
            # for more information.
            sc.array(dims=['events'], values=events[:, 0], variances=events[:, 0] ** 2),
        )
        for i, label in enumerate(data.attrs["ylabel"].decode().strip().split(' ')):
            if label == 'p':
                continue
            da.coords[label] = sc.array(dims=['events'], values=events[:, i])
    else:
        weights = events[:, 0]
        total_weight = weights.sum()
        nevents_to_sample = round(events_to_sample_per_unit_weight * total_weight)
        inds = np.random.choice(
            np.arange(len(weights)),
            nevents_to_sample,
            p=weights / total_weight,
        )
        da = sc.DataArray(
            sc.ones(dims=['events'], shape=(nevents_to_sample,), with_variances=True),
        )
        for i, label in enumerate(data.attrs["ylabel"].decode().strip().split(' ')):
            if label == 'p':
                continue
            da.coords[label] = sc.array(dims=['events'], values=events[inds, i])

    for name, value in data.attrs.items():
        da.coords[name] = sc.scalar(value.decode())

    for k, v in params.items():
        v = v[0]
        if isinstance(v, bytes):
            v = v.decode()
        da.coords[k] = sc.scalar(v)
    return da


def load_mcstas_provider(
    filename: Filename[RunType],
    sample_rotation_offset: SampleRotationOffset[RunType],
) -> RawDetector[RunType]:
    """See :py:`load_mcstas`."""
    da = load_mcstas(filename)
    da.coords['sample_rotation'] += sample_rotation_offset.to(
        unit=da.coords['sample_rotation'].unit
    )
    return RawDetector[RunType](da)


def load_mcstas(
    filename: str | pathlib.Path | sc.DataArray,
) -> sc.DataArray:
    """
    Load event data from a McStas run and reshape it
    to look like what we would expect if
    we loaded data from a real experiment file.
    """
    if isinstance(filename, sc.DataArray):
        da = filename
    elif h5py.is_hdf5(filename):
        with h5py.File(filename) as f:
            da = parse_events_h5(f)
    else:
        with open(filename) as f:
            da = parse_events_ascii(f)

    da.coords['sample_rotation'] = sc.scalar(
        float(da.coords['omegaa'].value), unit='deg'
    )
    da.coords['detector_rotation'] = 2 * da.coords['sample_rotation'] + sc.scalar(
        1.65, unit='deg'
    )

    nblades = DETECTOR_BANK_SIZES['multiblade_detector']['blade']
    nwires = DETECTOR_BANK_SIZES['multiblade_detector']['wire']
    nstrips = DETECTOR_BANK_SIZES['multiblade_detector']['strip']
    xbins = sc.linspace('x', -0.25, 0.25, nblades * nwires + 1)
    ybins = sc.linspace('y', -0.13, 0.13, nstrips + 1)
    da = da.bin(y=ybins, x=xbins).rename_dims({'y': 'strip'})
    da.coords['strip'] = sc.arange('strip', 0, nstrips)
    da.coords['z_index'] = sc.arange('x', nblades * nwires - 1, -1, -1)

    # Information is not available in the mcstas output files, therefore it's hardcoded
    da.coords['sample_position'] = sc.vector([0.264298, -0.427595, 35.0512], unit='m')
    da.coords['source_position'] = sc.vector([0, 0, 0.0], unit='m')
    da.coords['detector_position'] = sc.vector(
        tuple(map(float, da.coords['position'].value.split(' '))), unit='m'
    )

    rotation_by_detector_rotation = sc.spatial.rotation(
        value=[
            sc.scalar(0.0),
            sc.sin(da.coords['detector_rotation'].to(unit='rad')),
            sc.scalar(0.0),
            sc.cos(da.coords['detector_rotation'].to(unit='rad')),
        ]
    )

    position = sc.spatial.as_vectors(
        x=sc.midpoints(da.coords['x']) * sc.scalar(1.0, unit='m'),
        y=sc.midpoints(da.coords['y']) * sc.scalar(1.0, unit='m'),
        z=sc.scalar(0.0, unit='m'),
    ).transpose(da.dims)
    da.coords['position'] = (
        da.coords['detector_position'] + rotation_by_detector_rotation * position
    )

    da.bins.coords['event_time_zero'] = (
        sc.scalar(0, unit='s') * da.bins.coords['t']
    ).to(unit='ns', dtype='int64') + sc.datetime(0, unit='ns')
    da.bins.coords['event_time_offset'] = (
        (sc.scalar(1, unit='s') * da.bins.coords['t']).to(unit='ns')
        % sc.scalar(1 / 14, unit='s').to(unit='ns')
    ).to(dtype='int32')
    da.bins.coords.pop('t')

    if 'L' in da.bins.coords:
        da.bins.coords['wavelength_from_mcstas'] = sc.scalar(
            1.0, unit='angstrom'
        ) * da.bins.coords.pop('L')

    da.coords["sample_size"] = sc.scalar(1.0, unit='m') * float(
        da.coords['sample_length'].value
    )
    da.coords["beam_size"] = sc.scalar(2.0, unit='mm')

    da = da.fold(
        'x',
        sizes={
            k: v
            for k, v in DETECTOR_BANK_SIZES['multiblade_detector'].items()
            if k in ('blade', 'wire')
        },
    )
    return da


def load_sample_rotation(da: RawDetector[RunType]) -> SampleRotation[RunType]:
    """Extract sample rotation from McStas-derived raw detector data."""
    return da.coords['sample_rotation']


def load_detector_rotation(
    da: RawDetector[RunType],
) -> DetectorRotation[RunType]:
    """Extract detector rotation from McStas-derived raw detector data."""
    return da.coords['detector_rotation']


def load_source_position(
    da: RawDetector[RunType],
) -> NeutronSourcePosition[RunType]:
    """Extract source position from McStas-derived raw detector data."""
    return da.coords['source_position']


def load_sample_position(
    da: RawDetector[RunType],
) -> Position[NXsample, RunType]:
    """Extract sample position from McStas-derived raw detector data."""
    return da.coords['sample_position']


def detector_ltotal_from_raw(
    da: RawDetector[RunType], graph: CoordTransformationGraph[RunType]
) -> DetectorLtotal[RunType]:
    """Compute detector total flight path length from raw data."""
    return da.transform_coords(
        ['Ltotal'],
        graph=graph,
    ).coords['Ltotal']


def use_mcstas_wavelengths_instead_of_estimates_from_time_of_arrival(
    da: RawDetector[RunType],
    ylim: YIndexLimits,
    zlims: ZIndexLimits,
    bdlim: BeamDivergenceLimits,
    wbins: WavelengthBins,
    graph: CoordTransformationGraph[RunType],
    corrections_to_apply: CorrectionsToApply,
) -> CorrectedDetector[RunType]:
    out = add_coords_masks_and_apply_corrections(
        da=da,
        ylim=ylim,
        zlims=zlims,
        bdlim=bdlim,
        wbins=wbins,
        graph={
            **graph,
            "wavelength": lambda wavelength_from_mcstas: wavelength_from_mcstas,
        },
        corrections_to_apply=corrections_to_apply,
    )
    return CorrectedDetector[RunType](out)


providers = (
    load_mcstas_provider,
    load_sample_position,
    load_source_position,
    load_detector_rotation,
    load_sample_rotation,
    detector_ltotal_from_raw,
)


def mcstas_default_parameters() -> dict:
    """Return default parameters for the McStas Estia workflow."""
    return {
        supermirror.MValue: sc.scalar(5, unit=sc.units.dimensionless),
        # The reference sample in the McStas simulation has R=1 everywhere
        supermirror.CriticalEdge: sc.scalar(float('inf'), unit='1/angstrom'),
        supermirror.Alpha: sc.scalar(0.25 / 0.088, unit=sc.units.angstrom),
        DetectorSpatialResolution: 0.0025 * sc.units.m,
        DetectorBankSizes: DETECTOR_BANK_SIZES,
        NeXusDetectorName: "multiblade_detector",
        BeamDivergenceLimits: (
            sc.scalar(-0.75, unit='deg'),
            sc.scalar(0.75, unit='deg'),
        ),
        SampleRotationOffset[RunType]: sc.scalar(0.0, unit='deg'),
        CorrectionsToApply: corrections.default_corrections,
        LookupTableRelativeErrorThreshold: {
            "multiblade_detector": 0.06,
        },
        UncertaintyBroadcastMode: UncertaintyBroadcastMode.drop,
        # McStas simulates a 14 Hz source and writes no timing log.
        SourcePulsePattern[RunType]: SourcePulsePattern(),
    }


def EstiaMcStasWorkflow(
    *,
    run_norm: RunNormalization = RunNormalization.none,
    wavelength_from: WavelengthLutMode = "file",
    **kwargs,
) -> sciline.Pipeline:
    """Workflow for reduction of McStas data for the Estia instrument.

    Parameters
    ----------
    run_norm:
        Normalization procedure to be used. See :class:`RunNormalization`.
    wavelength_from:
        Mode for creating the wavelength lookup table. Possible values are
        'analytical', 'simulation', and 'file'. See
        https://scipp.github.io/ess/reduce/user-guide/unwrap/lut-building-methods.html
    """
    workflow = GenericUnwrapWorkflow(
        run_types=[SampleRun, ReferenceRun],
        monitor_types=[BeamMonitor],
        wavelength_from=wavelength_from,
        **kwargs,
    )
    for provider in (*general_providers, *providers):
        workflow.insert(provider)
    insert_run_normalization(workflow, run_norm)
    for name, param in mcstas_default_parameters().items():
        workflow[name] = param
    return workflow


@register_workflow
def EstiaMcStasUnnormalizedWorkflow() -> sciline.Pipeline:
    """Workflow for Estia McStas data without run normalization."""
    return EstiaMcStasWorkflow(run_norm=RunNormalization.none)


@register_workflow
def EstiaMcStasMonitorHistogramWorkflow() -> sciline.Pipeline:
    """Workflow for Estia McStas data using histogrammed monitor normalization."""
    return EstiaMcStasWorkflow(run_norm=RunNormalization.monitor_histogram)


@register_workflow
def EstiaMcStasMonitorIntegratedWorkflow() -> sciline.Pipeline:
    """Workflow for Estia McStas data using integrated monitor normalization."""
    return EstiaMcStasWorkflow(run_norm=RunNormalization.monitor_integrated)


@register_workflow
def EstiaMcStasProtonChargeWorkflow() -> sciline.Pipeline:
    """Workflow for Estia McStas data using proton charge normalization."""
    return EstiaMcStasWorkflow(run_norm=RunNormalization.proton_charge)


__all__ = [
    'EstiaMcStasMonitorHistogramWorkflow',
    'EstiaMcStasMonitorIntegratedWorkflow',
    'EstiaMcStasProtonChargeWorkflow',
    'EstiaMcStasUnnormalizedWorkflow',
    'EstiaMcStasWorkflow',
    'mcstas_default_parameters',
]
