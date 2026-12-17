# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sciline
import scipp as sc
import scipp.testing
from ess import loki
from ess.sans import iofq_over_banks
from ess.sans.types import (
    BackgroundRun,
    BackgroundSubtractedIofQ,
    BeamCenter,
    BinnedQ,
    CorrectForGravity,
    Denominator,
    DimsToKeep,
    DirectBeam,
    EmptyBeamRun,
    Filename,
    IntensityQ,
    NeutronSourcePosition,
    NeXusDetectorName,
    Numerator,
    QBins,
    ReducedQ,
    ReturnEvents,
    SampleRun,
    TransmissionRun,
    UncertaintyBroadcastMode,
    WavelengthBins,
    WavelengthMask,
)
from scippnexus import NXmoderator, NXsample

from ess.reduce.nexus.types import NeXusTransformation, Position
from ess.reduce.nexus.workflow import compute_position

BANKS = ('loki_detector_0', 'loki_detector_1')
OUTPUTS = (IntensityQ[SampleRun], IntensityQ[BackgroundRun], BackgroundSubtractedIofQ)
# Values are float32; the references sum over banks in another order.
RTOL = sc.scalar(1e-5)


def assert_close(
    actual: sc.DataArray, expected: sc.DataArray, *, scale: float = 0.0
) -> None:
    """Equal up to ``RTOL`` relative to each value, or relative to ``scale``."""
    atol = RTOL.value * scale * sc.scalar(1.0, unit=expected.unit)
    sc.testing.assert_allclose(actual, expected, rtol=RTOL, atol=atol, equal_nan=True)


def assert_has_finite_non_zero_values(da: sc.DataArray) -> None:
    assert (np.isfinite(da.values) & (da.values != 0)).any()


def make_workflow(file: Path, *, background: bool) -> sciline.Pipeline:
    """LoKI's workflow with ``file`` as every run, with or without a background run."""
    workflow = loki.LokiWorkflow()
    runs = [SampleRun, TransmissionRun[SampleRun], EmptyBeamRun]
    if background:
        runs += [BackgroundRun, TransmissionRun[BackgroundRun]]
    for run in runs:
        workflow[Filename[run]] = str(file)
    workflow[WavelengthBins] = sc.linspace('wavelength', 3.0, 10.0, 36, unit='angstrom')
    workflow[QBins] = sc.linspace('Q', 0.01, 0.3, 101, unit='1/angstrom')
    workflow[CorrectForGravity] = True
    workflow[UncertaintyBroadcastMode] = UncertaintyBroadcastMode.upper_bound
    workflow[ReturnEvents] = False
    workflow[DirectBeam] = None
    workflow[BeamCenter] = sc.vector([0.01, -0.02, 5.0], unit='m')
    return workflow


@pytest.fixture(scope='module')
def workflow(loki_coda_file: Path) -> sciline.Pipeline:
    return make_workflow(loki_coda_file, background=True)


@pytest.fixture(scope='module')
def sample_only(loki_coda_file: Path) -> sciline.Pipeline:
    return make_workflow(loki_coda_file, background=False)


@pytest.fixture(scope='module')
def plain(workflow: sciline.Pipeline) -> dict[str, dict]:
    """Per bank, values from the workflow with ``NeXusDetectorName`` set."""
    keys = (
        *(
            ReducedQ[run, part]
            for run in (SampleRun, BackgroundRun)
            for part in (Numerator, Denominator)
        ),
        *OUTPUTS,
    )
    results = {}
    for bank in BANKS:
        bank_workflow = workflow.copy()
        bank_workflow[NeXusDetectorName] = bank
        results[bank] = bank_workflow.compute(keys)
    return results


@pytest.fixture(scope='module')
def one_bank(workflow: sciline.Pipeline) -> dict:
    return iofq_over_banks(workflow, BANKS[:1], outputs=OUTPUTS).run({})


@pytest.fixture(scope='module')
def two_banks(workflow: sciline.Pipeline) -> dict:
    return iofq_over_banks(workflow, BANKS, outputs=OUTPUTS).run({})


def iofq_from_sums(
    plain: dict[str, dict], run: type, scale: dict[str, float] | None = None
) -> sc.DataArray:
    """Sum of the numerators over the sum of the denominators, each denominator
    multiplied by its bank's ``scale``."""
    scale = scale or {}
    numerator = sc.reduce(
        [plain[bank][ReducedQ[run, Numerator]].hist() for bank in BANKS]
    ).sum()
    denominator = sc.reduce(
        [
            plain[bank][ReducedQ[run, Denominator]] * scale.get(bank, 1.0)
            for bank in BANKS
        ]
    ).sum()
    return numerator / denominator


def test_one_bank_gives_what_the_workflow_of_that_bank_gives(
    one_bank: dict, plain: dict[str, dict]
) -> None:
    for key in OUTPUTS:
        assert sc.identical(one_bank[key], plain[BANKS[0]][key], equal_nan=True)
    assert_has_finite_non_zero_values(one_bank[IntensityQ[SampleRun]])


def test_several_banks_give_the_sum_of_numerators_over_the_sum_of_denominators(
    two_banks: dict, plain: dict[str, dict]
) -> None:
    sample = iofq_from_sums(plain, SampleRun)
    background = iofq_from_sums(plain, BackgroundRun)
    # The reference adds the variance of the monitor term once per bank.
    assert_close(sc.values(two_banks[IntensityQ[SampleRun]]), sc.values(sample))
    assert_close(sc.values(two_banks[IntensityQ[BackgroundRun]]), sc.values(background))
    # Rounding is relative to the intensities, not to their difference.
    assert_close(
        sc.values(two_banks[BackgroundSubtractedIofQ]),
        sc.values(sample - background),
        scale=sc.nanmax(abs(sample.data)).value,
    )
    assert_has_finite_non_zero_values(two_banks[IntensityQ[SampleRun]])


def test_a_value_given_per_call_gives_what_the_workflow_value_gives(
    workflow: sciline.Pipeline, loki_coda_file: Path, one_bank: dict
) -> None:
    merged = iofq_over_banks(
        workflow, BANKS[:1], inputs=(Filename[SampleRun],), outputs=OUTPUTS
    )
    for _ in range(2):
        result = merged.run({Filename[SampleRun]: str(loki_coda_file)})
        for key in OUTPUTS:
            assert sc.identical(result[key], one_bank[key], equal_nan=True)


def with_counted_positions(
    workflow: sciline.Pipeline,
) -> tuple[sciline.Pipeline, Counter[str]]:
    """A copy of ``workflow``, and the number of computations of the positions of
    sample and source of the sample run.

    The banks read the position of the sample. The banks and the monitor term read
    that of the source.
    """
    calls: Counter[str] = Counter()

    def sample_position(
        transformation: NeXusTransformation[NXsample, SampleRun],
    ) -> Position[NXsample, SampleRun]:
        calls['sample'] += 1
        return compute_position(transformation)

    def source_position(
        transformation: NeXusTransformation[NXmoderator, SampleRun],
    ) -> NeutronSourcePosition[SampleRun]:
        calls['source'] += 1
        return compute_position(transformation)

    counted = workflow.copy()
    counted.insert(sample_position)
    counted.insert(source_position)
    return counted, calls


def test_a_value_of_the_run_that_banks_or_monitors_read_is_computed_once(
    sample_only: sciline.Pipeline,
) -> None:
    counted, calls = with_counted_positions(sample_only)
    banks = ('loki_detector_0', 'loki_detector_1', 'loki_detector_2')
    merged = iofq_over_banks(counted, banks, outputs=(IntensityQ[SampleRun],))

    merged.run({})
    merged.run({})

    assert calls == {'sample': 1, 'source': 1}


def test_a_value_of_the_run_that_banks_or_monitors_read_is_computed_once_per_call(
    sample_only: sciline.Pipeline, loki_coda_file: Path
) -> None:
    counted, calls = with_counted_positions(sample_only)
    banks = ('loki_detector_0', 'loki_detector_1', 'loki_detector_2')
    merged = iofq_over_banks(
        counted, banks, inputs=(Filename[SampleRun],), outputs=(IntensityQ[SampleRun],)
    )

    merged.run({Filename[SampleRun]: str(loki_coda_file)})

    assert calls == {'sample': 1, 'source': 1}


class RecordingScheduler:
    """Computes as ``NaiveScheduler`` does and records the keys requested."""

    def __init__(self) -> None:
        self.requested: set[Any] = set()

    def get(self, graph: Any, keys: list[Any], reporter: Any = None) -> tuple[Any, ...]:
        self.requested.update(keys)
        return sciline.scheduler.NaiveScheduler().get(graph, keys, reporter)


def test_the_scheduler_given_computes_the_run_the_banks_and_the_outputs(
    sample_only: sciline.Pipeline,
) -> None:
    scheduler = RecordingScheduler()
    merged = iofq_over_banks(
        sample_only, BANKS[:1], outputs=(IntensityQ[SampleRun],), scheduler=scheduler
    )

    merged.run({})

    assert {
        Position[NXsample, SampleRun],
        BinnedQ[SampleRun, Denominator],
        IntensityQ[SampleRun],
    } <= scheduler.requested


def test_calls_do_not_change_the_values_held_between_calls(
    workflow: sciline.Pipeline, loki_coda_file: Path
) -> None:
    # With one wavelength bin, esssans reduces the numerator to a view of it.
    one_bin = workflow.copy()
    one_bin[WavelengthBins] = sc.linspace('wavelength', 3.0, 10.0, 2, unit='angstrom')
    merged = iofq_over_banks(
        one_bin, BANKS[:1], inputs=(Filename[SampleRun],), outputs=OUTPUTS
    )

    first, second = (
        merged.run({Filename[SampleRun]: str(loki_coda_file)}) for _ in range(2)
    )

    for key in OUTPUTS:
        assert sc.identical(first[key], second[key], equal_nan=True)


def test_each_bank_uses_the_direct_beam_of_a_provider_that_reads_the_bank(
    workflow: sciline.Pipeline, plain: dict[str, dict]
) -> None:
    scale = {BANKS[0]: 2.0, BANKS[1]: 5.0}
    edges = workflow.compute(WavelengthBins)

    def direct_beam(bank: NeXusDetectorName) -> DirectBeam:
        return DirectBeam(
            sc.DataArray(
                sc.full(sizes={'wavelength': edges.size - 1}, value=scale[bank]),
                coords={'wavelength': edges},
            )
        )

    per_bank = workflow.copy()
    per_bank.insert(direct_beam)
    result = iofq_over_banks(per_bank, BANKS, outputs=(IntensityQ[SampleRun],)).run({})

    assert_close(
        sc.values(result[IntensityQ[SampleRun]]),
        sc.values(iofq_from_sums(plain, SampleRun, scale)),
    )


def test_return_events_gives_events_whose_histogram_is_the_result_without_them(
    workflow: sciline.Pipeline, two_banks: dict
) -> None:
    events = workflow.copy()
    events[ReturnEvents] = True
    runs = (IntensityQ[SampleRun], IntensityQ[BackgroundRun])

    result = iofq_over_banks(events, BANKS, outputs=runs).run({})

    for key in runs:
        assert result[key].is_binned
        assert_close(result[key].hist(), two_banks[key])


def wavelength_mask(start: float, stop: float) -> sc.DataArray:
    return sc.DataArray(
        sc.array(dims=['wavelength'], values=[True]),
        coords={
            'wavelength': sc.array(
                dims=['wavelength'], values=[start, stop], unit='angstrom'
            )
        },
    )


def test_a_wavelength_mask_with_events_gives_what_the_workflow_of_the_bank_gives(
    sample_only: sciline.Pipeline,
) -> None:
    masked = sample_only.copy()
    masked[ReturnEvents] = True
    masked[WavelengthMask] = wavelength_mask(5.3, 6.7)
    plain = masked.copy()
    plain[NeXusDetectorName] = BANKS[0]
    key = IntensityQ[SampleRun]

    result = iofq_over_banks(masked, BANKS[:1], outputs=(key,)).run({})

    assert sc.identical(result[key].hist(), plain.compute(key).hist(), equal_nan=True)


@pytest.mark.parametrize(
    ('key', 'value', 'match'),
    [
        (WavelengthMask, wavelength_mask(5.0, 6.0), 'Set ReturnEvents to True'),
        (DimsToKeep, ('layer',), 'set DimsToKeep to'),
    ],
)
def test_what_the_sum_over_banks_cannot_honour_raises_when_called(
    sample_only: sciline.Pipeline, key: Any, value: Any, match: str
) -> None:
    workflow = sample_only.copy()
    workflow[key] = value
    merged = iofq_over_banks(workflow, BANKS[:1], outputs=(IntensityQ[SampleRun],))
    with pytest.raises(ValueError, match=match):
        merged.run({})


def test_outputs_of_the_sample_run_need_no_background_run(
    sample_only: sciline.Pipeline, one_bank: dict
) -> None:
    merged = iofq_over_banks(sample_only, BANKS[:1], outputs=(IntensityQ[SampleRun],))

    result = merged.run({})

    assert sc.identical(
        result[IntensityQ[SampleRun]], one_bank[IntensityQ[SampleRun]], equal_nan=True
    )
