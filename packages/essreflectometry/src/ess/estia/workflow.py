# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)

import sciline
import scipp as sc
import scippnexus as snx
from ess.reduce.nexus.types import (
    DetectorBankSizes,
    NeXusName,
    TransformationTimeFilter,
)
from ess.reduce.uncertainty import UncertaintyBroadcastMode
from ess.reduce.unwrap import GenericUnwrapWorkflow, WavelengthLutMode
from ess.reduce.workflow import register_workflow

from ..reflectometry import providers as reflectometry_providers
from ..reflectometry.types import (
    CorrectionsToApply,
    DetectorSpatialResolution,
    LookupTableRelativeErrorThreshold,
    NeXusDetectorName,
    ReferenceRun,
    RunType,
    SampleRotationOffset,
    SampleRun,
)
from . import (
    conversions,
    corrections,
    load,
    maskings,
    normalization,
    orso,
)
from .corrections import RunNormalization, insert_run_normalization
from .types import BeamMonitor

DETECTOR_BANK_SIZES = {
    "multiblade_detector": {"strip": 64, "blade": 48, "wire": 32},
}


providers = (
    *reflectometry_providers,
    *conversions.providers,
    *corrections.providers,
    *maskings.providers,
    *normalization.providers,
    *orso.providers,
    *load.providers,
)
"""List of providers for setting up a Sciline pipeline data.

This provides a default Estia workflow including providers for loadings files.
"""


def default_parameters() -> dict:
    """Return default parameters for the NeXus Estia workflow."""
    return {
        NeXusDetectorName: "multiblade_detector",
        NeXusName[BeamMonitor]: "beam_monitor",
        SampleRotationOffset[RunType]: sc.scalar(0.0, unit='deg'),
        CorrectionsToApply: corrections.default_corrections,
        DetectorSpatialResolution: 0.0025 * sc.units.m,
        LookupTableRelativeErrorThreshold: {
            "multiblade_detector": float('inf'),
        },
        UncertaintyBroadcastMode: UncertaintyBroadcastMode.drop,
        DetectorBankSizes: DETECTOR_BANK_SIZES,
    }


def EstiaWorkflow(
    *,
    run_norm: RunNormalization = RunNormalization.proton_charge,
    wavelength_from: WavelengthLutMode = "analytical",
    **kwargs,
) -> sciline.Pipeline:
    """Workflow for reduction of data for the Estia instrument.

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
    for provider in providers:
        workflow.insert(provider)
    insert_run_normalization(workflow, run_norm)
    for name, param in default_parameters().items():
        workflow[name] = param

    workflow[TransformationTimeFilter[snx.NXdetector, RunType]] = (
        # Default to zero detector rotation if the log is empty.
        # In practice it should never be empty, and it cannot be reduced,
        # but this default makes it possible to at least load the data
        # for visualization.
        corrections.assume_time_series_constant_with_zero_default_value_if_empty
    )
    return workflow


@register_workflow
def EstiaUnnormalizedWorkflow() -> sciline.Pipeline:
    """Workflow for Estia NeXus data without run normalization."""
    return EstiaWorkflow(run_norm=RunNormalization.none)


@register_workflow
def EstiaMonitorHistogramWorkflow() -> sciline.Pipeline:
    """Workflow for Estia NeXus data using histogrammed monitor normalization."""
    return EstiaWorkflow(run_norm=RunNormalization.monitor_histogram)


@register_workflow
def EstiaMonitorIntegratedWorkflow() -> sciline.Pipeline:
    """Workflow for Estia NeXus data using integrated monitor normalization."""
    return EstiaWorkflow(run_norm=RunNormalization.monitor_integrated)


@register_workflow
def EstiaProtonChargeWorkflow() -> sciline.Pipeline:
    """Workflow for Estia NeXus data using proton charge normalization."""
    return EstiaWorkflow(run_norm=RunNormalization.proton_charge)


__all__ = [
    'EstiaMonitorHistogramWorkflow',
    'EstiaMonitorIntegratedWorkflow',
    'EstiaProtonChargeWorkflow',
    'EstiaUnnormalizedWorkflow',
    'EstiaWorkflow',
    'default_parameters',
]
