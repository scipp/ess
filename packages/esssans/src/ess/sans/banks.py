# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""
One I(Q) over several detector banks.

The workflow of each bank runs up to ``BinnedQ[run, part]``, the numerator and
denominator in Q and wavelength. These are summed over the banks, and the rest of
the workflow computes the outputs once, from the sums. The sums are taken before the
monitor term because that term is the same for all banks: it is multiplied in once,
so its variance enters once and not once per bank.

The numerator of a bank is events binned in Q. Unless ``ReturnEvents`` is true, it
is histogrammed in wavelength before it is summed, so that the events of all banks
are not held at once. The histogram is computed in the graph, by a provider that the
workflow gains, so that ``WavelengthBins`` may be one of the inputs.
"""

from collections.abc import Sequence

import sciline
import scipp as sc

from ess.reduce.banks import BankMerge
from ess.reduce.streaming import Accumulator

from .conversions import mask_wavelength_q
from .types import (
    BackgroundRun,
    BackgroundSubtractedIofQ,
    BinnedQ,
    Denominator,
    DimsToKeep,
    NormalizedQ,
    Numerator,
    ReturnEvents,
    RunType,
    SampleRun,
    WavelengthBins,
    WavelengthMask,
)
from .workflow import merge_contributions

Key = sciline.typing.Key


class _NumeratorContribution(sciline.Scope[RunType, sc.DataArray], sc.DataArray):
    """
    ``BinnedQ[RunType, Numerator]`` of one bank, histogrammed in wavelength unless
    ``ReturnEvents`` is true.
    """


def _numerator_contribution(
    binned: BinnedQ[RunType, Numerator],
    return_events: ReturnEvents,
    wavelength_bins: WavelengthBins,
    mask: WavelengthMask,
    dims_to_keep: DimsToKeep,
) -> _NumeratorContribution[RunType]:
    if dims_to_keep:
        raise ValueError(
            f'iofq_over_banks: DimsToKeep is {list(dims_to_keep)}, but the dims of '
            'different banks would be added together; set DimsToKeep to ().'
        )
    if mask is not None and not return_events:
        raise ValueError(
            'iofq_over_banks: a WavelengthMask needs ReturnEvents: esssans masks a '
            'histogram bin if one of its edges is in a masked range, but the '
            'denominator by the midpoint of the bin. Set ReturnEvents to True, or '
            'set WavelengthMask to None.'
        )
    if return_events:
        return _NumeratorContribution[RunType](binned)
    return _NumeratorContribution[RunType](binned.hist(wavelength=wavelength_bins))


def _mask_wavelength_q_of_contributions(
    da: _NumeratorContribution[RunType], mask: WavelengthMask
) -> NormalizedQ[RunType, Numerator]:
    """:py:func:`ess.sans.conversions.mask_wavelength_q` of the summed numerator."""
    return mask_wavelength_q(BinnedQ[RunType, Numerator](da), mask)


class _ContributionSum(Accumulator[sc.DataArray]):
    """
    Sums histograms and concatenates the events of event data.

    The contributions are merged once, when the value is read, so that events are
    copied once and not once per bank. The value is not a copy: providers do not
    modify their inputs, and a pushed contribution is not used elsewhere.
    """

    def __init__(self) -> None:
        super().__init__(preprocess=None)
        self._values: list[sc.DataArray] = []

    @property
    def is_empty(self) -> bool:
        return not self._values

    def _do_push(self, value: sc.DataArray) -> None:
        self._values.append(value)

    def _get_value(self) -> sc.DataArray:
        return merge_contributions(*self._values)

    def clear(self) -> None:
        self._values = []


def iofq_over_banks(
    workflow: sciline.Pipeline,
    banks: Sequence[str],
    *,
    inputs: Sequence[Key] = (),
    outputs: Sequence[Key] = (BackgroundSubtractedIofQ,),
    scheduler: sciline.scheduler.Scheduler | None = None,
) -> BankMerge:
    """
    Returns an object that computes ``outputs`` from the sums over ``banks``.

    Example::

        merged = iofq_over_banks(
            workflow,
            ['loki_detector_0', 'loki_detector_1'],
            inputs=(Filename[SampleRun],),
            outputs=(IntensityQ[SampleRun],),
        )
        merged.run({Filename[SampleRun]: path})[IntensityQ[SampleRun]]

    A value that differs between banks, such as the direct beam, is given by a
    provider that reads ``NeXusDetectorName``::

        def direct_beam(bank: NeXusDetectorName) -> DirectBeam:
            return DirectBeam(curves[bank])

        workflow.insert(direct_beam)

    Building the object computes what the outputs need that does not depend on the
    bank and depends on no key of ``inputs``, such as the monitor term of a run whose
    ``Filename`` is not in ``inputs``. So an error such as a missing file is raised
    when building, not when calling :py:meth:`ess.reduce.banks.BankMerge.run`. What
    depends on the bank, such as its events and geometry, is read on every call.

    Limits:

    - ``WavelengthMask`` needs ``ReturnEvents``. A histogram would be masked by the
      edges of its bins, and the denominator by their midpoints.
    - ``DimsToKeep`` must be empty, since the dims of different banks would be
      added together.
    - With ``UncertaintyBroadcastMode.upper_bound``, the variance of a direct beam is
      scaled per bank. For a curve that banks share, the sum over banks is not an
      upper bound.
    - The sum mixes the Q resolutions of the banks.
    - I(Qx, Qy) is not computed.

    Parameters
    ----------
    workflow:
        esssans workflow with all parameters set except ``NeXusDetectorName`` and
        ``inputs``. Later changes to it do not affect the result.
    banks:
        Values of ``NeXusDetectorName``, one per bank.
    inputs:
        Keys whose values each call gives. Keys that no output uses are dropped.
    outputs:
        Keys to compute. Sample and background run are computed only as far as
        these need them.
    scheduler:
        Scheduler of the stages. If not given, one that calls the providers one
        after another: esssans' loaders run Python code and slow each other down
        on several threads, and scipp uses several threads within an operation.

    Returns
    -------
    :
        Object whose :py:meth:`ess.reduce.banks.BankMerge.run` computes the outputs
        from the values of the inputs.

    Raises
    ------
    TypeError
        If ``banks`` is a string.
    ValueError
        If ``banks`` is empty or has duplicates, if an input depends on the bank, or
        if an output depends on the bank other than through the sums, such as
        ``IntensityQxQy``. ``run`` raises ``ValueError`` if ``WavelengthMask`` is set
        but ``ReturnEvents`` is false, or if ``DimsToKeep`` is not empty.
    """
    if scheduler is None:
        scheduler = sciline.scheduler.NaiveScheduler()
    workflow = workflow.copy()
    workflow.insert(_numerator_contribution)
    # Replaces esssans' provider of NormalizedQ[run, Numerator], so that the rest of
    # the workflow reads the summed contributions instead of BinnedQ of one bank.
    workflow.insert(_mask_wavelength_q_of_contributions)
    accumulators = {
        key: _ContributionSum()
        for run in (SampleRun, BackgroundRun)
        for key in (_NumeratorContribution[run], BinnedQ[run, Denominator])
    }
    return BankMerge(
        workflow,
        banks,
        inputs=inputs,
        outputs=outputs,
        accumulators=accumulators,
        scheduler=scheduler,
    )
