# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024 Scipp contributors (https://github.com/scipp)
from collections.abc import Hashable, Iterable

import pandas as pd
import sciline
import scipp as sc

from ess.reduce.unwrap import GenericUnwrapWorkflow, WavelengthLutMode

from . import conversions, i_of_q, masking, normalization
from .types import (
    BackgroundRun,
    CorrectForGravity,
    Denominator,
    DetectorBankSizes,
    DimsToKeep,
    EmptyBeamRun,
    Filename,
    Incident,
    NormalizedQ,
    NormalizedQxQy,
    Numerator,
    SampleRun,
    TransformationPath,
    Transmission,
    TransmissionRun,
    WavelengthBands,
    WavelengthMask,
)


def merge_contributions(*data: sc.DataArray) -> sc.DataArray:
    if len(data) == 1:
        return data[0]
    reducer = sc.reduce(data)
    return reducer.bins.concat() if data[0].is_binned else reducer.sum()


def _set_runs(
    pipeline: sciline.Pipeline, runs: Iterable[str], key: Hashable, axis_name: str
) -> sciline.Pipeline:
    pipeline = pipeline.copy()
    runs = pd.DataFrame({Filename[key]: runs}).rename_axis(axis_name)
    for part in (Numerator, Denominator):
        for qtype in (NormalizedQ, NormalizedQxQy):
            pipeline[qtype[key, part]] = (
                pipeline[qtype[key, part]]
                .map(runs)
                .reduce(index=axis_name, func=merge_contributions)
            )
    return pipeline


def with_sample_runs(
    workflow: sciline.Pipeline, runs: Iterable[str]
) -> sciline.Pipeline:
    """
    Return modified workflow with sample run filenames set.

    Parameters
    ----------
    workflow:
        Workflow to modify.
    runs:
        List or tuple of sample run filenames to set.
    """
    return _set_runs(workflow, runs, SampleRun, 'sample_run')


def with_background_runs(
    workflow: sciline.Pipeline, runs: Iterable[str]
) -> sciline.Pipeline:
    """
    Return modified workflow with background run filenames set.

    Parameters
    ----------
    workflow:
        Workflow to modify.
    runs:
        List or tuple of background run filenames to set.
    """
    return _set_runs(workflow, runs, BackgroundRun, 'background_run')


providers = (
    *conversions.providers,
    *i_of_q.providers,
    *masking.providers,
    *normalization.providers,
)
"""
List of providers for setting up a Sciline pipeline.

This provides a default workflow, including a beam-center estimation based on a
center-of-mass approach. Providers for loadings files are not included. Combine with
the providers for a specific instrument, such as :py:data:`esssans.sans2d.providers`
to setup a complete workflow.
"""


def SansWorkflow(
    wavelength_from: WavelengthLutMode = "analytical",
) -> sciline.Pipeline:
    """
    Common base for SANS workflows.

    Parameters
    ----------
    wavelength_from:
        Mode for creating the wavelength lookup table. Possible values are
        'analytical', 'simulation', and 'file'. See
        https://scipp.github.io/ess/reduce/user-guide/unwrap/lut-building-methods.html

    Returns
    -------
    :
        SANS workflow as a sciline.Pipeline
    """
    workflow = GenericUnwrapWorkflow(
        run_types=(
            SampleRun,
            EmptyBeamRun,
            BackgroundRun,
            TransmissionRun[SampleRun],
            TransmissionRun[BackgroundRun],
        ),
        monitor_types=(Incident, Transmission),
        wavelength_from=wavelength_from,
    )
    for provider in providers:
        workflow.insert(provider)
    workflow[CorrectForGravity] = CorrectForGravity(False)
    workflow[DetectorBankSizes] = DetectorBankSizes({})
    workflow[DimsToKeep] = DimsToKeep(())
    workflow[TransformationPath] = TransformationPath('transform')
    workflow[WavelengthBands] = WavelengthBands(None)
    workflow[WavelengthMask] = WavelengthMask(None)
    return workflow
