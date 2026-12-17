# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""
Results over several detector banks, from a workflow that processes one bank.

A workflow processes the bank that ``NeXusDetectorName`` selects. A result over
several banks, such as one I(Q) over the banks of LoKI, is computed by a loop over
the banks outside the graph: the workflow of each bank runs up to *merge keys*,
where the values of the banks are accumulated, and the rest of the workflow runs
once, from the accumulated values. See ADR 0003 of essreduce.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import sciline

from .nexus.types import NeXusDetectorName
from .streaming import Accumulator, StreamProcessor

if TYPE_CHECKING:
    import graphviz

Key = sciline.typing.Key


class BankMerge:
    """
    Computes outputs from values accumulated over detector banks.

    The workflow runs once per bank, with the bank's name as ``NeXusDetectorName``,
    up to the keys of ``accumulators``. What the outputs need beyond these keys is
    computed once, from the accumulated values. A technique provides a function that
    chooses the merge keys and their accumulators, such as
    :py:func:`ess.sans.iofq_over_banks`.

    The object has the interface of :py:class:`sciline.Stage`. When it is built, it
    computes what the outputs need that depends on neither the bank nor ``inputs``.
    It is not changed by :py:meth:`run`, which may be called from several threads at
    once. To change a parameter, set it on the workflow and build a new object.

    Inside, it is a :py:class:`ess.reduce.streaming.StreamProcessor` with
    ``NeXusDetectorName`` as dynamic key and ``inputs`` as context keys.

    Example::

        merged = BankMerge(
            workflow,
            banks=('bank_0', 'bank_1'),
            inputs=(Filename[SampleRun],),
            outputs=(Result,),
            accumulators={Counts: EternalAccumulator()},
        )
        merged.run({Filename[SampleRun]: 'run.nxs'})[Result]
    """

    def __init__(
        self,
        workflow: sciline.Pipeline,
        banks: Sequence[str],
        *,
        inputs: Sequence[Key] = (),
        outputs: Sequence[Key],
        accumulators: Mapping[Key, Accumulator | Callable[..., Accumulator]],
        scheduler: sciline.scheduler.Scheduler | None = None,
    ) -> None:
        """
        Parameters
        ----------
        workflow:
            Workflow of one bank, with all parameters set that the outputs need,
            except ``NeXusDetectorName`` and ``inputs``. Later changes to it do not
            affect this object.
        banks:
            Values of ``NeXusDetectorName``, one per bank.
        inputs:
            Keys whose values each call of :py:meth:`run` gives. Those the outputs
            do not need are dropped, as by :py:class:`sciline.Stage`. An input must
            not depend on the bank, also where the workflow would compute it.
        outputs:
            Keys that :py:meth:`run` computes.
        accumulators:
            Merge keys and their accumulators, see
            :py:class:`ess.reduce.streaming.StreamProcessor`. Merge keys that the
            outputs do not need are not computed.
        scheduler:
            Scheduler of the stages, see :py:class:`sciline.Stage`. If not given,
            sciline's default. A technique may choose another default, as
            :py:func:`ess.sans.iofq_over_banks` does.

        Raises
        ------
        TypeError
            If ``banks`` is a string.
        ValueError
            If ``banks`` is empty or has duplicates, if an input depends on the bank,
            if an output depends on the bank other than through a merge key, or if
            a merge key that the outputs need does not depend on the bank.
        """
        if isinstance(banks, str):
            raise TypeError(f'banks is the string {banks!r}; give [{banks!r}].')
        if not banks:
            raise ValueError('banks is empty; give at least one bank.')
        if len(set(banks)) != len(banks):
            raise ValueError(f'banks has duplicates: {list(banks)}.')
        self._banks = tuple(banks)
        self._outputs = tuple(outputs)
        used = sciline.Stage(
            workflow, inputs=(*inputs, NeXusDetectorName), outputs=self._outputs
        ).inputs
        self._inputs = tuple(key for key in used if key != NeXusDetectorName)
        self._processor = StreamProcessor(
            workflow,
            dynamic_keys=(NeXusDetectorName,),
            context_keys=self._inputs,
            target_keys=self._outputs,
            accumulators=dict(accumulators),
            scheduler=scheduler,
        )

    @property
    def banks(self) -> tuple[str, ...]:
        """Names of the banks, in the order in which they are accumulated."""
        return self._banks

    @property
    def inputs(self) -> tuple[Key, ...]:
        """Keys whose values each call of :py:meth:`run` gives: those given as
        inputs that the outputs need, in the order given."""
        return self._inputs

    @property
    def outputs(self) -> tuple[Key, ...]:
        """Keys that :py:meth:`run` computes."""
        return self._outputs

    def run(self, values: Mapping[Key, Any]) -> dict[Key, Any]:
        """
        Compute the outputs from the values of the inputs, over all banks.

        Parameters
        ----------
        values:
            A value for each key of :py:attr:`inputs`, and nothing else.

        Returns
        -------
        :
            The value of each output key.

        Raises
        ------
        ValueError
            If the keys of ``values`` are not exactly the inputs.
        """
        if set(values) != set(self._inputs):
            raise ValueError(f'Expected values for {self._inputs}, got {tuple(values)}')
        processor = self._processor.copy()
        processor.set_context(dict(values))
        for bank in self._banks:
            processor.accumulate({NeXusDetectorName: bank})
        return processor.finalize()

    def visualize(self, **kwargs: Any) -> 'graphviz.Digraph':
        """
        Draw the workflow of one bank, styled by when each value is computed.

        Parameters
        ----------
        kwargs:
            Keyword arguments of
            :py:meth:`ess.reduce.streaming.StreamProcessor.visualize`.
        """
        return self._processor.visualize(**kwargs)
