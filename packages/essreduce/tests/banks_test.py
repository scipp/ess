# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import NewType

import pytest
import sciline

from ess.reduce.banks import BankMerge
from ess.reduce.nexus.types import NeXusDetectorName
from ess.reduce.streaming import EternalAccumulator

Run = NewType('Run', float)
"""Given per call, as a run file would be."""
Gain = NewType('Gain', float)
Monitor = NewType('Monitor', float)
Counts = NewType('Counts', float)
Result = NewType('Result', float)
Unused = NewType('Unused', float)

COUNTS = {'bank_0': 1.0, 'bank_1': 10.0, 'bank_2': 100.0}


@pytest.fixture
def calls() -> Counter[str]:
    return Counter()


@pytest.fixture
def workflow(calls: Counter[str]) -> sciline.Pipeline:
    def gain() -> Gain:
        calls['gain'] += 1
        return Gain(2.0)

    def monitor(run: Run) -> Monitor:
        calls['monitor'] += 1
        return Monitor(run)

    def counts(bank: NeXusDetectorName, run: Run, gain: Gain) -> Counts:
        return Counts(COUNTS[bank] * run * gain)

    def result(counts: Counts, monitor: Monitor) -> Result:
        return Result(counts / monitor)

    return sciline.Pipeline((gain, monitor, counts, result))


def merge(workflow: sciline.Pipeline, banks: tuple[str, ...], **kwargs) -> BankMerge:
    return BankMerge(
        workflow,
        banks,
        inputs=(Run,),
        outputs=(Result,),
        accumulators={Counts: EternalAccumulator()},
        **kwargs,
    )


def test_outputs_are_computed_from_the_sum_over_banks(
    workflow: sciline.Pipeline,
) -> None:
    result = merge(workflow, ('bank_0', 'bank_2')).run({Run: 3.0})

    assert result == {Result: (1.0 + 100.0) * 3.0 * 2.0 / 3.0}


def test_one_bank_gives_what_the_workflow_of_that_bank_gives(
    workflow: sciline.Pipeline,
) -> None:
    result = merge(workflow, ('bank_1',)).run({Run: 3.0})

    workflow[NeXusDetectorName] = 'bank_1'
    workflow[Run] = 3.0
    assert result == {Result: workflow.compute(Result)}


def test_calls_do_not_accumulate_across_calls(workflow: sciline.Pipeline) -> None:
    merged = merge(workflow, tuple(COUNTS))
    first = merged.run({Run: 3.0})

    assert merged.run({Run: 5.0}) == {Result: 111.0 * 5.0 * 2.0 / 5.0}
    assert merged.run({Run: 3.0}) == first


def test_concurrent_calls_give_the_results_of_calls_one_after_another(
    workflow: sciline.Pipeline,
) -> None:
    merged = merge(workflow, tuple(COUNTS))
    runs = [float(i) for i in range(1, 21)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda run: merged.run({Run: run}), runs))

    assert results == [merged.run({Run: run}) for run in runs]


def test_what_depends_on_neither_bank_nor_inputs_is_computed_when_built(
    workflow: sciline.Pipeline, calls: Counter[str]
) -> None:
    merged = merge(workflow, tuple(COUNTS))
    assert calls['gain'] == 1
    merged.run({Run: 3.0})
    merged.run({Run: 4.0})

    assert calls['gain'] == 1


def test_what_depends_on_inputs_but_not_bank_is_computed_once_per_call(
    workflow: sciline.Pipeline, calls: Counter[str]
) -> None:
    merged = merge(workflow, tuple(COUNTS))
    merged.run({Run: 3.0})
    merged.run({Run: 4.0})

    assert calls['monitor'] == 2


def test_inputs_that_the_outputs_do_not_need_are_dropped(
    workflow: sciline.Pipeline,
) -> None:
    merged = BankMerge(
        workflow,
        ('bank_0',),
        inputs=(Unused, Run),
        outputs=(Result,),
        accumulators={Counts: EternalAccumulator()},
    )

    assert merged.inputs == (Run,)
    assert merged.outputs == (Result,)
    assert merged.banks == ('bank_0',)


def test_run_raises_unless_given_exactly_the_inputs(
    workflow: sciline.Pipeline,
) -> None:
    merged = merge(workflow, ('bank_0',))

    with pytest.raises(ValueError, match='Expected values for'):
        merged.run({})
    with pytest.raises(ValueError, match='Expected values for'):
        merged.run({Run: 3.0, Unused: 1.0})


def test_output_depending_on_bank_other_than_through_merge_key_raises(
    workflow: sciline.Pipeline,
) -> None:
    with pytest.raises(ValueError, match='other than through an accumulator'):
        BankMerge(
            workflow,
            ('bank_0',),
            inputs=(Run,),
            outputs=(Result,),
            accumulators={},
        )


def test_input_that_depends_on_the_bank_raises(workflow: sciline.Pipeline) -> None:
    with pytest.raises(ValueError, match='depends on other dynamic/context keys'):
        BankMerge(
            workflow,
            ('bank_0',),
            inputs=(Run, Counts),
            outputs=(Result,),
            accumulators={},
        )


@pytest.mark.parametrize(
    ('banks', 'error', 'match'),
    [
        ('bank_0', TypeError, 'string'),
        ((), ValueError, 'empty'),
        (('bank_0', 'bank_0'), ValueError, 'duplicates'),
    ],
)
def test_banks_that_are_a_string_empty_or_repeated_raise(
    workflow: sciline.Pipeline, banks: object, error: type, match: str
) -> None:
    with pytest.raises(error, match=match):
        merge(workflow, banks)


def test_computes_with_the_scheduler_given(workflow: sciline.Pipeline) -> None:
    class RecordingScheduler:
        def __init__(self) -> None:
            self.computed: set[object] = set()

        def get(self, graph, keys, reporter=None) -> tuple:
            self.computed.update(keys)
            return sciline.scheduler.NaiveScheduler().get(graph, keys, reporter)

    scheduler = RecordingScheduler()
    merge(workflow, ('bank_0',), scheduler=scheduler).run({Run: 3.0})

    assert {Gain, Monitor, Counts, Result} <= scheduler.computed


def test_visualize_draws_the_workflow_of_one_bank(workflow: sciline.Pipeline) -> None:
    pytest.importorskip('graphviz')
    graph = merge(workflow, ('bank_0',)).visualize()

    assert 'Counts' in graph.source
