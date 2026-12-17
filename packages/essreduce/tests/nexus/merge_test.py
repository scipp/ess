# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import contextlib
import shutil
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import scipp as sc
import scippnexus as snx

from ess.reduce.nexus import load_data
from ess.reduce.nexus.merge import (
    Issue,
    MergedRuns,
    MergeError,
    MergeRules,
    Rule,
)
from ess.reduce.nexus.types import (
    Filename,
    IncidentMonitor,
    NeXusDetectorName,
    NeXusName,
    PreopenNeXusFile,
    RawDetector,
    RawMonitor,
    SampleRun,
    SourcePulsePattern,
)
from ess.reduce.nexus.workflow import SOURCE_PULSE_LOG, GenericNeXusWorkflow

DETECTOR = '/entry/instrument/detector'
EVENTS = f'{DETECTOR}/data'
MONITOR = '/entry/instrument/monitor/data'
TEMPERATURE = '/entry/sample/temperature'
TARGET = '/entry/instrument/motor/target_value'
BUILD_INFO = '/entry/ess_nexus_build_info'
TEMPLATE = '/entry/template_information'
SAMPLE_NAME = '/entry/sample/name'
SECOND = 10**9
TwoRuns = Callable[..., list[Path]]
TARGET_TIME = SECOND // 2
"""When the motor got its target, before all runs."""


def _group(parent: h5py.Group, name: str, nx_class: str) -> h5py.Group:
    group = parent.create_group(name)
    group.attrs['NX_class'] = nx_class
    return group


def _stream(group: h5py.Group, name: str, data: list, dtype: str) -> h5py.Dataset:
    """
    A dataset like those the file writer appends to while a run is going on.

    Compressed, unlike in files of the file writer, to test that the merge keeps
    the storage layout and filters.
    """
    numeric = np.dtype(dtype).kind in 'iuf'
    data = np.asarray(data, dtype=dtype)
    return group.create_dataset(
        name,
        data=data,
        maxshape=(None, *data.shape[1:]),
        chunks=(4, *data.shape[1:]),
        compression='gzip',
        compression_opts=7,
        shuffle=True,
        fletcher32=True,
        fillvalue=-1 if numeric else None,
    )


def _log(
    parent: h5py.Group, name: str, times: list[int], values: list[float], unit: str
) -> h5py.Group:
    """An NXlog as the file writer writes it, with an alarm series of one row."""
    log = _group(parent, name, 'NXlog')
    _stream(log, 'time', times, 'uint64').attrs['units'] = 'ns'
    _stream(log, 'value', values, 'float64').attrs['units'] = unit
    _stream(log, 'alarm_time', times[:1], 'uint64').attrs['units'] = 'ns'
    _stream(log, 'alarm_severity', [0], 'int16')
    _stream(log, 'alarm_message', [b''], 'S200')
    _stream(log, 'cue_timestamp_zero', times[-1:], 'uint64')
    _stream(log, 'cue_index', [len(times) - 1], 'int64')
    log['minimum_value'] = np.min(values)
    log['maximum_value'] = np.max(values)
    log['average_value'] = np.mean(values)
    return log


def _add_build_info(entry: h5py.Group, commit: str = '7e5582f0') -> None:
    """What identifies the template of the file, which merging requires."""
    info = _group(entry, 'ess_nexus_build_info', 'NXcollection')
    info['compiler_version'] = '0.9.0'
    info['config_commit'] = commit


def _add_template(commit: str) -> Callable[[h5py.File], None]:
    """What identifies the template in some files, in addition to the build info."""

    def add(f: h5py.File) -> None:
        group = _group(f['entry'], 'template_information', 'NXcollection')
        group['commit_sha'] = commit

    return add


def make_run(
    path: Path,
    *,
    index: int,
    pulses: list[list[int]],
    temperature: list[float],
    target: float = 1.5,
    pixels: int = 4,
    title: str = 'a measurement',
    sample_name: str = 'water',
    temperature_unit: str = 'K',
    config_commit: str = '7e5582f0',
) -> Path:
    """
    A NeXus file of run ``index``, with one event per pixel id in ``pulses``, and
    a monitor histogram per pulse.

    The run starts at second ``t0 = 10 * index + 1`` and ends 8 s later. Its
    pulses and temperature readings are 1 s apart from ``t0``. The motor log holds
    the target from before the run, as in every run.
    """
    t0 = 10 * index + 1
    with h5py.File(path, 'w') as f:
        f.attrs['file_name'] = str(path)
        f.attrs['file_time'] = f'2026-10-26T01:00:{t0:02}Z'
        entry = _group(f, 'entry', 'NXentry')
        entry['start_time'] = f'2026-10-26T01:00:{t0:02}.000Z'
        entry['end_time'] = f'2026-10-26T01:00:{t0 + 8:02}.000Z'
        entry['entry_identifier'] = str(100 + index)
        entry['title'] = title
        _add_build_info(entry, config_commit)
        instrument = _group(entry, 'instrument', 'NXinstrument')
        detector = _group(instrument, 'detector', 'NXdetector')
        detector['detector_number'] = np.arange(pixels, dtype='int32')
        data = _group(detector, 'data', 'NXevent_data')
        ids = [i for pulse in pulses for i in pulse]
        _stream(data, 'event_id', ids, 'int32')
        _stream(data, 'event_time_offset', [1000] * len(ids), 'int32').attrs[
            'units'
        ] = 'ns'
        pulse_times = [(t0 + i) * SECOND for i in range(len(pulses))]
        _stream(data, 'event_time_zero', pulse_times, 'uint64').attrs['units'] = 'ns'
        _stream(data, 'event_index', np.cumsum([0, *map(len, pulses)])[:-1], 'int64')
        _stream(data, 'cue_index', [len(ids)], 'int64')
        monitor = _group(instrument, 'monitor', 'NXmonitor')
        histograms = _group(monitor, 'data', 'NXdata')
        histograms.attrs['signal'] = 'signal'
        histograms.attrs['axes'] = ['time', 'frame_time']
        _stream(histograms, 'time', pulse_times, 'uint64').attrs['units'] = 'ns'
        _stream(histograms, 'signal', [[len(p), 1] for p in pulses], 'int32')
        histograms['frame_time'] = np.array([0, 10, 20], dtype='int32')
        histograms['frame_time'].attrs['units'] = 'ns'
        motor = _group(instrument, 'motor', 'NXpositioner')
        _log(motor, 'target_value', [TARGET_TIME], [target], 'mm')
        transformations = _group(detector, 'transformations', 'NXtransformations')
        transformations['x'] = motor['target_value']['value']  # hard link
        transformations['y'] = h5py.SoftLink(f'{TARGET}/value')
        sample = _group(entry, 'sample', 'NXsample')
        sample['name'] = sample_name
        times = [(t0 + i) * SECOND for i in range(len(temperature))]
        log = _log(sample, 'temperature', times, temperature, temperature_unit)
        sample['temperature_value'] = log['value']  # hard link
    return path


def modify(path: Path, change: Callable[[h5py.File], object]) -> Path:
    with h5py.File(path, 'r+') as f:
        change(f)
    return path


def checked(files: list[Path], rules: MergeRules) -> MergedRuns:
    """Runs after running all checks."""
    runs = MergedRuns(files, rules)
    runs.check()
    return runs


RULES = MergeRules(
    rules=(
        Rule(paths=('/entry/instrument/*/target_value',), error=sc.scalar(0.0)),
        Rule(
            paths=(TEMPERATURE,),
            warn=sc.scalar(0.1, unit='K'),
            error=sc.scalar(500.0, unit='mK'),
        ),
    )
)


@pytest.fixture
def runs(tmp_path: Path) -> list[Path]:
    # Out of order: the merge sorts the runs by their start time.
    return [
        make_run(tmp_path / 'b.nxs', index=1, pulses=[[0, 1, 1]], temperature=[10.05]),
        make_run(
            tmp_path / 'a.nxs',
            index=0,
            pulses=[[3], [], [2, 2]],
            temperature=[10.0, 10.02],
        ),
    ]


@pytest.fixture
def two_runs(tmp_path: Path) -> TwoRuns:
    """
    Make runs a and b, each with a pulse of one event and a temperature reading
    of 10 K. Run b takes the arguments of :func:`make_run` that are given.
    """

    def make(**b: Any) -> list[Path]:
        a = {'index': 0, 'pulses': [[0]], 'temperature': [10.0]}
        return [
            make_run(tmp_path / 'a.nxs', **a),
            make_run(tmp_path / 'b.nxs', **(a | {'index': 1} | b)),
        ]

    return make


@pytest.fixture
def merged(runs: list[Path], tmp_path: Path) -> Path:
    return checked(runs, RULES).write(tmp_path / 'merged.nxs')


def _error_paths(runs: list[Path], rules: MergeRules = RULES) -> set[str]:
    return {issue.path for issue in checked(runs, rules).errors}


def test_check_of_compatible_runs_finds_no_issues(runs: list[Path]) -> None:
    merged = MergedRuns(runs, RULES)
    assert merged.check() == ()
    assert [p.name for p in merged.files] == ['a.nxs', 'b.nxs']
    assert all(p.is_absolute() for p in merged.files)


def test_write_concatenates_events_in_order_of_start_time(merged: Path) -> None:
    with h5py.File(merged) as f:
        assert list(f[f'{EVENTS}/event_id']) == [3, 2, 2, 0, 1, 1]
        assert list(f[f'{EVENTS}/event_index']) == [0, 1, 1, 3]
        assert list(f[f'{EVENTS}/cue_index']) == [3, 6]
    with snx.File(merged) as f:
        events = f[EVENTS][()]
    assert sc.identical(
        events.bins.size().data,
        sc.array(dims=['event_time_zero'], values=[1, 0, 2, 3], unit=None),
    )


def test_write_concatenates_monitor_histograms(merged: Path) -> None:
    with snx.File(merged) as f:
        monitor = f[MONITOR][()]
    assert sc.identical(
        monitor.coords['time'],
        sc.array(
            dims=['time'],
            values=[1 * SECOND, 2 * SECOND, 3 * SECOND, 11 * SECOND],
            unit='ns',
        ),
    )
    assert sc.identical(
        monitor.data,
        sc.array(
            dims=['time', 'frame_time'],
            values=[[1, 1], [0, 1], [2, 1], [3, 1]],
            unit=None,
            dtype='int32',
        ),
    )


def test_write_concatenates_logs_and_updates_their_summaries(merged: Path) -> None:
    with h5py.File(merged) as f:
        log = f[TEMPERATURE]
        assert list(log['value']) == [10.0, 10.02, 10.05]
        assert list(log['time']) == [1 * SECOND, 2 * SECOND, 11 * SECOND]
        assert list(log['alarm_time']) == [1 * SECOND, 11 * SECOND]
        assert list(log['cue_index']) == [1, 2]
        assert log['minimum_value'][()] == 10.0
        assert log['maximum_value'][()] == 10.05
        assert log['average_value'][()] == pytest.approx(10.023333)


def test_write_drops_rows_that_repeat_the_previous_run(merged: Path) -> None:
    with h5py.File(merged) as f:
        log = f[TARGET]
        assert list(log['time']) == [TARGET_TIME]
        assert list(log['value']) == [1.5]
        assert list(log['alarm_time']) == [TARGET_TIME]
        assert list(log['alarm_message']) == [b'']
        # The cue of the second run points to the row identical to its dropped row
        assert list(log['cue_index']) == [0, 0]
    # A static transformation, as the workflows require of a depends_on chain
    with snx.File(merged) as f:
        assert f[TARGET][()].sizes == {'time': 1}


def test_write_drops_several_rows_that_repeat_the_previous_run(
    tmp_path: Path,
) -> None:
    runs = [
        make_run(
            tmp_path / 'a.nxs', index=0, pulses=[[0]], temperature=[10.0, 10.1, 10.2]
        ),
        # Starts with the readings at 2 s and 3 s, from before it started at 11 s
        make_run(tmp_path / 'b.nxs', index=1, pulses=[[0]], temperature=[0, 0, 10.3]),
    ]

    def repeat_end_of_run_a(f: h5py.File) -> None:
        f[f'{TEMPERATURE}/time'][:2] = [2 * SECOND, 3 * SECOND]
        f[f'{TEMPERATURE}/value'][:2] = [10.1, 10.2]

    modify(runs[1], repeat_end_of_run_a)
    merged = checked(runs, RULES).write(tmp_path / 'merged.nxs')
    with h5py.File(merged) as f:
        assert list(f[f'{TEMPERATURE}/value']) == [10.0, 10.1, 10.2, 10.3]
        # Last row of each run
        assert list(f[f'{TEMPERATURE}/cue_index']) == [2, 3]


def test_write_appends_hard_linked_dataset_once(merged: Path) -> None:
    with h5py.File(merged) as f:
        assert f['/entry/sample/temperature_value'] == f[f'{TEMPERATURE}/value']
        assert list(f[f'{TEMPERATURE}/value']) == [10.0, 10.02, 10.05]
        assert f[f'{DETECTOR}/transformations/x'] == f[f'{TARGET}/value']
        link = f[f'{DETECTOR}/transformations'].get('y', getlink=True)
        assert isinstance(link, h5py.SoftLink)


def test_write_keeps_attributes_and_storage_layout(
    runs: list[Path], merged: Path
) -> None:
    with h5py.File(runs[0]) as run, h5py.File(merged) as f:
        assert f[TEMPERATURE].attrs['NX_class'] == 'NXlog'
        assert f[f'{TEMPERATURE}/value'].attrs['units'] == 'K'
        for path in (f'{EVENTS}/event_id', f'{TEMPERATURE}/value'):
            assert f[path].compression == 'gzip'
            assert f[path].maxshape == (None,)
            # Chunks, filters, and fill value
            assert f[path].id.get_create_plist() == run[path].id.get_create_plist()


def test_write_records_the_runs_and_the_merged_file(merged: Path) -> None:
    with h5py.File(merged) as f:
        assert f.attrs['file_name'] == str(merged)
        assert f.attrs['file_time'] != '2026-10-26T01:00:01Z'
        entry = f['entry']
        assert entry['start_time'].asstr()[()] == '2026-10-26T01:00:01.000Z'
        assert entry['end_time'].asstr()[()] == '2026-10-26T01:00:19.000Z'
        runs = entry['merged_runs']
        assert runs.attrs['NX_class'] == 'NXcollection'
        assert runs['run_0/file_name'].asstr()[()] == 'a.nxs'
        assert runs['run_1/file_name'].asstr()[()] == 'b.nxs'
        assert runs['run_0/entry_identifier'].asstr()[()] == '100'
        assert runs['run_1/end_time'].asstr()[()] == '2026-10-26T01:00:19.000Z'


def test_write_merges_three_runs(tmp_path: Path) -> None:
    runs = [
        make_run(tmp_path / f'{i}.nxs', index=i, pulses=[[0], [1, 2]], temperature=[1])
        for i in range(3)
    ]
    merged = checked(runs, MergeRules()).write(tmp_path / 'merged.nxs')
    with h5py.File(merged) as f:
        assert list(f[f'{EVENTS}/event_id']) == [0, 1, 2] * 3
        assert list(f[f'{EVENTS}/event_index']) == [0, 1, 3, 4, 6, 7]
        assert list(f[f'{TEMPERATURE}/cue_index']) == [0, 1, 2]


def test_write_leaves_no_file_if_writing_fails(
    runs: list[Path], tmp_path: Path
) -> None:
    def break_first_chunk(f: h5py.File) -> None:
        f[f'{EVENTS}/event_id'].id.write_direct_chunk((0,), b'not compressed')

    # Found only when writing, as the checks do not read the events.
    modify(runs[0], break_first_chunk)
    merged = checked(runs, RULES)
    assert merged.issues == ()
    with pytest.raises(OSError, match='read'):
        merged.write(tmp_path / 'merged.nxs')
    assert sorted(p.name for p in tmp_path.iterdir()) == ['a.nxs', 'b.nxs']


def test_runs_with_errors_are_neither_written_nor_read(
    two_runs: TwoRuns, tmp_path: Path
) -> None:
    runs = two_runs(temperature=[11.0])
    match = f'{TEMPERATURE}: spread 1 K exceeds'
    with pytest.raises(MergeError, match=match):
        MergedRuns(runs, RULES).write(tmp_path / 'merged.nxs')
    assert not (tmp_path / 'merged.nxs').exists()
    # Checked when first used, whether or not the workflow reads the log
    with pytest.raises(MergeError, match=match):
        MergedRuns(runs, RULES).root


def test_write_refuses_if_a_file_changed(runs: list[Path], tmp_path: Path) -> None:
    merged = checked(runs, RULES)
    other = tmp_path / 'other.nxs'
    make_run(other, index=1, pulses=[[0, 1, 1, 2]], temperature=[10.05])
    other.replace(runs[0])
    with pytest.raises(RuntimeError, match='changed'):
        merged.write(tmp_path / 'merged.nxs')


def test_write_refuses_to_overwrite(runs: list[Path], tmp_path: Path) -> None:
    (tmp_path / 'merged.nxs').touch()
    with pytest.raises(FileExistsError):
        checked(runs, RULES).write(tmp_path / 'merged.nxs')


def _datasets(path: Path) -> dict[str, np.ndarray]:
    datasets = {}
    with h5py.File(path) as f:
        f.visititems(
            lambda name, node: (
                datasets.__setitem__(name, node[()])
                if isinstance(node, h5py.Dataset)
                else None
            )
        )
    return datasets


def _assert_same_datasets(a: Path, b: Path) -> None:
    expected, actual = _datasets(a), _datasets(b)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert np.array_equal(actual[name], value), name


@pytest.fixture
def later(tmp_path: Path) -> Path:
    return make_run(tmp_path / 'c.nxs', index=2, pulses=[[0]], temperature=[10.0])


def test_merged_file_merged_with_a_later_run_is_like_merging_all_runs(
    runs: list[Path], merged: Path, later: Path, tmp_path: Path
) -> None:
    all_at_once = checked([*runs, later], RULES).write(tmp_path / 'all.nxs')
    checked_runs = checked([merged, later], RULES)
    assert checked_runs.issues == ()
    _assert_same_datasets(all_at_once, checked_runs.write(tmp_path / 'again.nxs'))
    with h5py.File(tmp_path / 'again.nxs') as f:
        runs = f['entry/merged_runs']
        names = [runs[f'run_{i}/file_name'].asstr()[()] for i in range(len(runs))]
        assert names == ['a.nxs', 'b.nxs', 'c.nxs']


def test_merged_file_merged_with_an_earlier_run_is_like_merging_all_runs(
    runs: list[Path], later: Path, tmp_path: Path
) -> None:
    all_at_once = checked([*runs, later], RULES).write(tmp_path / 'all.nxs')
    b, a = runs
    merged = checked([b, later], RULES).write(tmp_path / 'bc.nxs')
    again = checked([merged, a], RULES).write(tmp_path / 'again.nxs')
    _assert_same_datasets(all_at_once, again)


def test_overlapping_runs_are_an_error(two_runs: TwoRuns) -> None:
    runs = two_runs(index=0)
    errors = checked(runs, RULES).errors
    assert any('starts before the end' in error.message for error in errors)
    with pytest.raises(MergeError, match='starts before the end'):
        MergedRuns(runs, RULES).root


def _delete(path: str) -> Callable[[h5py.File], object]:
    return lambda f: f.__delitem__(path)


def _replace_dtype(f: h5py.File) -> None:
    detector = f[DETECTOR]
    del detector['detector_number']
    detector['detector_number'] = np.arange(4, dtype='int64')


def _replace_hard_link(f: h5py.File) -> None:
    transformations = f[f'{DETECTOR}/transformations']
    del transformations['x']
    transformations.create_dataset('x', data=f[f'{TARGET}/value'][()], maxshape=(None,))


def _retarget_soft_link(f: h5py.File) -> None:
    transformations = f[f'{DETECTOR}/transformations']
    del transformations['y']
    transformations['y'] = h5py.SoftLink(f'{TEMPERATURE}/value')


@pytest.mark.parametrize(
    ('change', 'paths'),
    [
        (_delete(f'{DETECTOR}/detector_number'), {f'{DETECTOR}/detector_number'}),
        (_replace_dtype, {f'{DETECTOR}/detector_number'}),
        (lambda f: f['/'].attrs.create('x', 1), {'/'}),
        (_replace_hard_link, {f'{TARGET}/value', f'{DETECTOR}/transformations/x'}),
        (_retarget_soft_link, {f'{DETECTOR}/transformations/y'}),
    ],
    ids=['missing', 'dtype', 'root attribute', 'hard link', 'soft link'],
)
def test_layout_difference_is_an_error(
    runs: list[Path], change: Callable[[h5py.File], object], paths: set[str]
) -> None:
    modify(runs[0], change)
    # Of an object with several paths, under the path read first
    assert _error_paths(runs) & paths
    # Root attributes raise when first used, the others when read
    with pytest.raises(MergeError) as error:
        _content(MergedRuns(runs, RULES).root)
    assert {issue.path for issue in error.value.errors} <= paths


def test_run_without_build_info_is_an_error(runs: list[Path]) -> None:
    modify(runs[0], _delete(BUILD_INFO))
    modify(runs[0], _add_template('961a9781'))  # does not replace it
    errors = checked(runs, RULES).errors
    assert [e.message for e in errors if e.path == 'b.nxs'] == [
        f'has no {BUILD_INFO}, which the merge needs: it compares the attributes of '
        'the first run only, trusting that runs with the same template have the '
        'same attributes'
    ]
    with pytest.raises(MergeError, match=f'b.nxs: has no {BUILD_INFO}'):
        MergedRuns(runs, RULES).root


def _check_different_templates(runs: list[Path], group: str, name: str) -> None:
    assert _error_paths(runs) == {f'{group}/{name}'}
    # Checked when first used, whether or not the workflow reads it
    with pytest.raises(MergeError, match=f'{group}/{name}: values differ'):
        MergedRuns(runs, RULES).root
    rules = MergeRules(rules=RULES.rules, ignore=(group,))
    assert checked(runs, rules).issues == ()
    assert MergedRuns(runs, rules).issues == ()


def test_different_build_infos_are_an_error_unless_ignored(two_runs: TwoRuns) -> None:
    runs = two_runs(config_commit='x')
    _check_different_templates(runs, BUILD_INFO, 'config_commit')


def test_different_template_information_is_an_error_unless_ignored(
    runs: list[Path],
) -> None:
    for run, commit in zip(runs, ('961a9781', '5bd8dcc4'), strict=True):
        modify(run, _add_template(commit))
    _check_different_templates(runs, TEMPLATE, 'commit_sha')


def test_template_information_of_only_one_run_is_an_error(runs: list[Path]) -> None:
    modify(runs[0], _add_template('961a9781'))
    assert TEMPLATE in _error_paths(runs)
    with pytest.raises(MergeError, match=f'{TEMPLATE}: missing in a.nxs'):
        MergedRuns(runs, RULES).root


def test_attributes_of_later_runs_are_trusted_to_be_those_of_the_first(
    runs: list[Path], tmp_path: Path
) -> None:
    # Run b (runs[0]) has the template of run a, so its attributes are not read.
    modify(runs[0], lambda f: f[TEMPERATURE].attrs.create('x', 1))
    modify(runs[0], lambda f: f[f'{TEMPERATURE}/value'].attrs.create('units', 'mK'))
    checked_runs = checked(runs, RULES)
    assert checked_runs.issues == ()
    merged = MergedRuns(runs, RULES)
    with h5py.File(checked_runs.write(tmp_path / 'merged.nxs')) as written:
        _assert_same_content(written, merged)
        assert 'x' not in merged.root[TEMPERATURE].attrs
        assert merged.root[f'{TEMPERATURE}/value'].attrs['units'] == 'K'
    assert merged.issues == ()


def _content(group: Any, prefix: str = '') -> dict[str, object]:
    """The values and attributes under ``group``, of a file or of merged runs."""
    content: dict[str, object] = {f'{prefix}@{k}': v for k, v in group.attrs.items()}
    for name, node in group.items():
        path = f'{prefix}/{name}'
        if not hasattr(node, 'shape'):  # a group
            content |= _content(node, path)
        else:
            content[path] = node[()]
            content |= {f'{path}@{k}': v for k, v in node.attrs.items()}
    return content


def _assert_same_content(written: h5py.File, merged: MergedRuns) -> None:
    expected = _content(written)
    actual = _content(merged.root)
    # The merged runs are not in a file of their own.
    assert actual.keys() == expected.keys() - {'@file_name', '@file_time'}
    for path, value in actual.items():
        assert np.array_equal(value, expected[path]), path


def _repeat_rows(runs: list[Path]) -> MergeRules:
    """Run b starts with the last reading of run a."""

    def repeat(f: h5py.File) -> None:
        f[f'{TEMPERATURE}/time'][0] = 2 * SECOND
        f[f'{TEMPERATURE}/value'][0] = 10.02

    modify(runs[0], repeat)
    return RULES


def _pad_with_cue_into_padding(runs: list[Path]) -> MergeRules:
    modify(runs[1], _pad_series(1, 1))
    modify(runs[1], lambda f: f[f'{TEMPERATURE}/cue_index'].__setitem__(0, 3))
    modify(runs[0], _pad_series(0, 2))
    modify(runs[0], _pad_alarms)
    return STRIP


@pytest.mark.parametrize(
    'prepare',
    [lambda runs: RULES, _repeat_rows, _pad_with_cue_into_padding],
    ids=['plain', 'repeated rows', 'padding'],
)
def test_merged_runs_read_like_written_file(
    runs: list[Path],
    tmp_path: Path,
    prepare: Callable[[list[Path]], MergeRules],
) -> None:
    rules = prepare(runs)
    checked_runs = checked(runs, rules)
    assert not checked_runs.errors
    merged = MergedRuns(runs, rules)
    with h5py.File(checked_runs.write(tmp_path / 'merged.nxs')) as written:
        _assert_same_content(written, merged)
    assert set(merged.issues) == set(checked_runs.issues)


def test_three_merged_runs_read_like_written_file(
    runs: list[Path], later: Path, tmp_path: Path
) -> None:
    checked_runs = checked([*runs, later], RULES)
    merged = MergedRuns([*runs, later], RULES)
    with h5py.File(checked_runs.write(tmp_path / 'merged.nxs')) as written:
        _assert_same_content(written, merged)


def test_merged_runs_load_like_written_file(merged: Path, runs: list[Path]) -> None:
    opened = MergedRuns(runs, RULES)
    for component in ('detector', 'monitor'):
        assert sc.identical(
            load_data(opened, component_name=component),
            load_data(merged, component_name=component),
        )


@pytest.fixture(scope='module')
def loki_run(
    loki_tutorial_sample_run_60250: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """A copy of a LoKI run, with the build info that merging requires."""
    path = tmp_path_factory.mktemp('loki') / loki_tutorial_sample_run_60250.name
    shutil.copyfile(loki_tutorial_sample_run_60250, path)
    return modify(path, lambda f: _add_build_info(f['entry']))


@pytest.mark.parametrize('preopen', [True, False])
def test_workflow_loads_merged_runs_like_the_file(
    loki_run: Path, preopen: bool
) -> None:
    def load(filename: Path | MergedRuns) -> sc.DataGroup:
        wf = GenericNeXusWorkflow(
            run_types=[SampleRun], monitor_types=[IncidentMonitor]
        )
        wf[Filename[SampleRun]] = filename
        wf[PreopenNeXusFile] = preopen
        wf[NeXusDetectorName] = 'larmor_detector'
        wf[NeXusName[IncidentMonitor]] = 'monitor_1'
        return sc.DataGroup(
            detector=wf.compute(RawDetector[SampleRun]),
            monitor=wf.compute(RawMonitor[SampleRun, IncidentMonitor]),
        )

    merged = MergedRuns([loki_run], MergeRules())
    assert sc.identical(load(merged), load(loki_run))


def test_merge_error_is_not_caught_by_a_provider_that_falls_back_to_a_default(
    runs: list[Path],
) -> None:
    # load_source_pulse_pattern returns a default if reading the log of the
    # source raises KeyError or ValueError. Run b (runs[0]) has a reading before
    # the last of run a.
    for run, times in zip(runs, ([SECOND], [SECOND, 2 * SECOND]), strict=True):
        modify(
            run,
            lambda f, times=times: _log(
                _group(f['entry/instrument'], 'source', 'NXsource'),
                SOURCE_PULSE_LOG,
                times,
                [0.0] * len(times),
                'counts',
            ),
        )
    wf = GenericNeXusWorkflow(run_types=[SampleRun], monitor_types=[])
    merged = MergedRuns(runs, MergeRules())
    wf[Filename[SampleRun]] = merged
    with pytest.raises(MergeError, match=f'{SOURCE_PULSE_LOG}: time of b.nxs overlaps'):
        wf.compute(SourcePulsePattern[SampleRun])


@pytest.fixture
def different_samples(two_runs: TwoRuns) -> list[Path]:
    return two_runs(sample_name='heavy water')


def test_difference_raises_when_read_and_from_then_on_when_opened(
    different_samples: list[Path],
) -> None:
    merged = MergedRuns(different_samples, RULES)
    name = merged.root[SAMPLE_NAME]  # the values are compared when read
    for _ in range(2):  # a failed check fails again
        with pytest.raises(MergeError, match=f'{SAMPLE_NAME}: values differ'):
            name[()]
    for _ in range(2):
        with pytest.raises(MergeError, match=SAMPLE_NAME):
            merged.root
    assert [error.path for error in merged.errors] == [SAMPLE_NAME]


def test_closed_runs_open_again_when_used(runs: list[Path]) -> None:
    merged = MergedRuns(runs, RULES)
    merged.close()  # not opened yet
    expected = merged.root[f'{EVENTS}/event_id'][()]
    merged.close()
    with h5py.File(runs[0], 'r+'):  # HDF5 refuses this if it is open for reading
        pass
    assert np.array_equal(merged.root[f'{EVENTS}/event_id'][()], expected)


def test_difference_raises_in_each_thread_that_reads_it_first(
    different_samples: list[Path],
) -> None:
    merged = MergedRuns(different_samples, RULES)
    name = merged.root[SAMPLE_NAME]
    threads = 8
    barrier = threading.Barrier(threads)

    def read() -> None:
        barrier.wait()
        name[()]

    with ThreadPoolExecutor(threads) as pool:
        futures = [pool.submit(read) for _ in range(threads)]
    for future in futures:
        with pytest.raises(MergeError, match=f'{SAMPLE_NAME}: values differ'):
            future.result()
    assert [error.path for error in merged.errors] == [SAMPLE_NAME]


def test_difference_that_is_not_read_is_not_reported(
    different_samples: list[Path],
) -> None:
    merged = MergedRuns(different_samples, RULES)
    load_data(merged, component_name='detector')
    assert merged.errors == ()


def test_padding_raises_when_the_log_is_read(runs: list[Path]) -> None:
    modify(runs[0], _pad_series(0, 1))
    merged = MergedRuns(runs, MergeRules())
    with pytest.raises(MergeError, match='time 0'):
        merged.root[f'{TEMPERATURE}/value']


def test_concurrent_reads_give_the_same_arrays(runs: list[Path]) -> None:
    paths = [
        f'{EVENTS}/event_id',
        f'{EVENTS}/event_index',
        f'{MONITOR}/signal',
        f'{TEMPERATURE}/value',
        f'{TEMPERATURE}/cue_index',
        f'{TEMPERATURE}/minimum_value',
        f'{DETECTOR}/detector_number',
        '/entry/end_time',
    ]
    root = MergedRuns(runs, RULES).root
    expected = [root[path][()] for path in paths]
    merged = MergedRuns(runs, RULES)  # opened by whichever thread is first
    with ThreadPoolExecutor(8) as pool:
        for _ in range(10):
            actual = list(pool.map(lambda path: merged.root[path][()], paths * 4))
            for a, b in zip(actual, expected * 4, strict=True):
                assert np.array_equal(a, b)


def test_relative_external_link_resolves(
    runs: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with h5py.File(tmp_path / 'extra.h5', 'w') as extra:
        extra['x'] = 7
    for run in runs:
        modify(
            run,
            lambda f: f.__setitem__('/entry/x', h5py.ExternalLink('extra.h5', '/x')),
        )
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert MergedRuns(runs, RULES).root['/entry/x'][()] == 7


def test_hard_links_resolve_to_the_same_content(merged: Path, runs: list[Path]) -> None:
    opened = MergedRuns(runs, RULES).root
    with h5py.File(merged) as written:
        for path, alias in [
            (f'{TEMPERATURE}/value', '/entry/sample/temperature_value'),
            (f'{TARGET}/value', f'{DETECTOR}/transformations/x'),
        ]:
            assert np.array_equal(opened[alias][()], opened[path][()])
            assert np.array_equal(opened[alias][()], written[alias][()])
            assert opened[alias].name == alias


def test_scippnexus_loads_a_stream_of_one_row_as_a_scalar(
    merged: Path, runs: list[Path]
) -> None:
    # A hard link to the value of the motor log, which holds one row: as a field
    # of NXtransformations scippnexus squeezes it to a 0-d variable.
    path = f'{DETECTOR}/transformations/x'
    definitions = snx.base_definitions()
    opened = snx.Group(MergedRuns(runs, RULES).root, definitions=definitions)
    with snx.File(merged, definitions=definitions) as written:
        expected = written[path][()]
    assert expected.ndim == 0
    assert sc.identical(opened[path][()], expected)


def test_soft_link_resolves_to_its_target(runs: list[Path]) -> None:
    merged = MergedRuns(runs, RULES).root
    link = merged[f'{DETECTOR}/transformations/y']
    assert link.name == f'{DETECTOR}/transformations/y'
    assert np.array_equal(link[()], merged[f'{TARGET}/value'][()])


def test_titles_may_differ_and_are_kept_for_each_run(
    two_runs: TwoRuns, tmp_path: Path
) -> None:
    runs = two_runs(title='another measurement')
    checked_runs = checked(runs, RULES)
    assert checked_runs.issues == ()
    with h5py.File(checked_runs.write(tmp_path / 'merged.nxs')) as written:
        for f in (written, MergedRuns(runs, RULES).root):
            entry = f['entry']
            assert entry['title'].asstr()[()] == 'a measurement'
            titles = [entry[f'merged_runs/run_{i}/title'].asstr()[()] for i in range(2)]
            assert titles == ['a measurement', 'another measurement']


def test_merges_runs_that_are_open_without_a_lock(
    runs: list[Path], tmp_path: Path
) -> None:
    # HDF5 refuses to open a file with other lock flags than it is open with. This
    # takes the same fallback as a file on a read-only file system, without one.
    with h5py.File(runs[0], locking=False):
        with pytest.raises(OSError, match="flag values don't match"):
            h5py.File(runs[0])
        checked_runs = checked(runs, RULES)
        checked_runs.write(tmp_path / 'merged.nxs')
        _content(MergedRuns(runs, RULES).root)
    assert checked_runs.issues == ()


def test_merged_runs_list_the_runs(runs: list[Path]) -> None:
    merged = MergedRuns(runs, RULES)
    assert merged.files == tuple(sorted(run.resolve() for run in runs))
    assert '/entry/merged_runs' in merged.root
    assert merged.root['/entry/merged_runs/run_1/file_name'].asstr()[()] == 'b.nxs'
    assert merged.root['/entry/end_time'].asstr()[()] == '2026-10-26T01:00:19.000Z'


def test_root_attributes_of_merged_runs_are_read_only(runs: list[Path]) -> None:
    merged = MergedRuns(runs, RULES).root
    with pytest.raises(TypeError):
        merged.attrs['x'] = 1
    assert 'x' not in merged.attrs


def test_listing_of_a_group_is_not_changed_by_the_caller(runs: list[Path]) -> None:
    merged = MergedRuns(runs, RULES).root
    names = list(merged['entry'])
    with contextlib.suppress(AttributeError):  # if immutable
        merged['entry'].keys().clear()
    assert list(merged['entry']) == names


STREAMS = [
    f'{EVENTS}/event_id',
    f'{EVENTS}/event_index',
    f'{EVENTS}/cue_index',
    f'{MONITOR}/signal',
    f'{TEMPERATURE}/time',
    f'{TEMPERATURE}/value',
    f'{TEMPERATURE}/cue_index',
    f'{TEMPERATURE}/alarm_message',
    f'{TARGET}/value',
    f'{TARGET}/cue_index',
]
SLICES = [
    np.s_[()],
    np.s_[...],
    np.s_[:],
    np.s_[1:],
    np.s_[:-1],
    np.s_[1:4],
    np.s_[-2:],
    np.s_[::2],
    np.s_[1::3],
    np.s_[2:2],
    np.s_[4:1],
    np.s_[10:],
]


@pytest.mark.parametrize('path', STREAMS)
def test_selections_of_stream_read_like_written_file(
    runs: list[Path], later: Path, tmp_path: Path, path: str
) -> None:
    # Of the temperature, run a has padding at both ends, all rows of run b
    # repeat run a and are dropped, and run c has one row.
    _repeat_rows(runs)
    rules = _pad_with_cue_into_padding(runs)
    files = [*runs, later]
    merged = MergedRuns(files, rules).root
    with h5py.File(checked(files, rules).write(tmp_path / 'merged.nxs')) as written:
        expected, actual = written[path], merged[path]
        two_d = (
            [np.s_[1:, 1], np.s_[:, :1], np.s_[..., 0]] if expected.ndim == 2 else []
        )
        for index in [*SLICES, *two_d, *range(-len(expected), len(expected))]:
            np.testing.assert_array_equal(
                actual[index], expected[index], err_msg=f'{index}'
            )
            if expected.dtype.kind == 'S':
                np.testing.assert_array_equal(
                    actual.asstr()[index], expected.asstr()[index], err_msg=f'{index}'
                )
            if not isinstance(index, int):
                dest = np.zeros_like(expected[index])
                actual.read_direct(dest, source_sel=index)
                np.testing.assert_array_equal(dest, expected[index], err_msg=f'{index}')


@pytest.mark.parametrize('index', [np.s_[::-1], np.s_[3:0:-1]])
def test_negative_step_on_stream_raises_like_h5py(
    runs: list[Path], merged: Path, index: slice
) -> None:
    path = f'{EVENTS}/event_id'
    opened = MergedRuns(runs, RULES).root
    with h5py.File(merged) as written:
        for dataset in (written[path], opened[path]):
            with pytest.raises(ValueError, match='Step must be >= 1'):
                dataset[index]
            with pytest.raises(ValueError, match='Step must be >= 1'):
                dataset.read_direct(np.zeros(3, dtype='int32'), source_sel=index)


@pytest.mark.parametrize(
    'index',
    [np.array([0, 2]), np.array([True, False, True, False, False, False]), [0, 2]],
    ids=['integers', 'booleans', 'list'],
)
def test_array_index_on_stream_raises_type_error(
    runs: list[Path], index: object
) -> None:
    merged = MergedRuns(runs, RULES).root
    with pytest.raises(TypeError, match='cannot be indexed'):
        merged[f'{EVENTS}/event_id'][index]


@pytest.mark.parametrize(
    'change',
    [
        _delete(f'{EVENTS}/event_time_offset'),
        lambda f: _replace_with_fixed_size(f, f'{EVENTS}/event_time_offset'),
    ],
    ids=['missing', 'fixed size'],
)
def test_index_into_field_missing_in_a_later_run_raises_when_read(
    runs: list[Path], change: Callable[[h5py.File], object]
) -> None:
    modify(runs[0], change)  # run b, the later run
    merged = MergedRuns(runs, RULES).root
    with pytest.raises(MergeError, match='event_time_offset'):
        merged[f'{EVENTS}/event_index']


def _replace_with_fixed_size(f: h5py.File, path: str) -> None:
    data = f[path][()]
    del f[path]
    f[path] = data


def test_index_into_field_missing_in_all_runs_is_an_error(runs: list[Path]) -> None:
    for run in runs:
        modify(run, _delete(f'{EVENTS}/event_time_offset'))
    assert _error_paths(runs) == {f'{EVENTS}/event_index', f'{EVENTS}/cue_index'}


FIXED = '/entry/instrument/motor/fixed'
ALIAS = f'{DETECTOR}/fixed'
"""A hard link to :data:`FIXED`, before it in the order of a walk of the file."""


@pytest.mark.parametrize(
    'ignore', [(FIXED,), (ALIAS,), (FIXED, ALIAS)], ids=['fixed', 'alias', 'both']
)
@pytest.mark.parametrize('first', [FIXED, ALIAS], ids=['fixed first', 'alias first'])
def test_hard_linked_dataset_may_differ_only_if_all_its_paths_are_ignored(
    runs: list[Path], ignore: tuple[str, ...], first: str
) -> None:
    for value, run in enumerate(runs):

        def add(f: h5py.File, value: int = value) -> None:
            f[FIXED] = np.array([value])
            f[ALIAS] = f[FIXED]

        modify(run, add)
    rules = MergeRules(rules=RULES.rules, ignore=ignore)
    expected = [] if len(ignore) == 2 else ['values differ between a.nxs and b.nxs']
    assert [error.message for error in checked(runs, rules).errors] == expected
    merged = MergedRuns(runs, rules)
    for path in (first, ({FIXED, ALIAS} - {first}).pop()):
        with contextlib.suppress(MergeError):
            merged.root[path][()]
    assert [error.message for error in merged.errors] == expected


def test_differing_fixed_size_dataset_is_an_error_unless_ignored(
    two_runs: TwoRuns,
) -> None:
    # Of the same template: values written for each run are compared all the same
    runs = two_runs(sample_name='heavy water')
    (error,) = checked(runs, RULES).errors
    assert error.path == SAMPLE_NAME
    rules = MergeRules(rules=RULES.rules, ignore=(SAMPLE_NAME,))
    assert checked(runs, rules).issues == ()


def test_differing_shape_of_fixed_size_dataset_is_an_error(two_runs: TwoRuns) -> None:
    runs = two_runs(pixels=5)
    (error,) = checked(runs, RULES).errors
    assert error.path == f'{DETECTOR}/detector_number'


def test_ignore_covers_the_contents_of_a_group(runs: list[Path]) -> None:
    def add_user(name: str, extra: bool) -> Callable[[h5py.File], None]:
        def add(f: h5py.File) -> None:
            user = _group(f['entry'], 'user', 'NXuser')
            user['name'] = name
            if extra:
                user['email'] = f'{name}@ess.eu'

        return add

    modify(runs[0], add_user('Bob', extra=True))
    modify(runs[1], add_user('Ada', extra=False))
    assert _error_paths(runs) == {'/entry/user/name', '/entry/user/email'}
    rules = MergeRules(rules=RULES.rules, ignore=('/entry/user',))
    assert checked(runs, rules).issues == ()


def test_per_run_field_may_differ_in_shape(runs: list[Path]) -> None:
    modify(runs[0], lambda f: f['entry'].create_dataset('scripts', data=['a']))
    modify(runs[1], lambda f: f['entry'].create_dataset('scripts', data=['a', 'b']))
    assert checked(runs, RULES).issues == ()


def test_padding_rows_with_time_zero_are_an_error_unless_stripped(
    runs: list[Path],
) -> None:
    modify(runs[0], _pad_series(0, 1))
    (error,) = checked(runs, RULES).errors
    assert error.path == TEMPERATURE
    assert 'time 0' in error.message
    assert checked(runs, STRIP).errors == ()


STRIP = MergeRules(rules=RULES.rules, strip_padding=True)


def _pad_series(front: int, back: int) -> Callable[[h5py.File], None]:
    """Pad the time and value of the temperature log with rows of zeros."""

    def pad(f: h5py.File) -> None:
        for name in ('time', 'value'):
            dataset = f[f'{TEMPERATURE}/{name}']
            data = dataset[()]
            dataset.resize(len(data) + front + back, axis=0)
            dataset[:] = [*[0] * front, *data, *[0] * back]

    return pad


@pytest.mark.parametrize(('front', 'back'), [(0, 2), (3, 0), (1, 1)])
def test_write_strips_padding_at_the_ends_of_a_series(
    runs: list[Path], tmp_path: Path, front: int, back: int
) -> None:
    modify(runs[0], _pad_series(front, back))
    modify(runs[1], _pad_series(back, front))
    checked_runs = checked(runs, STRIP)
    assert {issue.severity for issue in checked_runs.issues} == {'info'}
    assert all('stripped' in issue.message for issue in checked_runs.issues)
    with h5py.File(checked_runs.write(tmp_path / 'merged.nxs')) as f:
        log = f[TEMPERATURE]
        assert list(log['time']) == [SECOND, 2 * SECOND, 11 * SECOND]
        assert list(log['value']) == [10.0, 10.02, 10.05]


def _pad_alarms(f: h5py.File) -> None:
    """Pad the alarm series of the temperature log with a row of zeros."""
    for name, zero in (
        ('alarm_time', 0),
        ('alarm_severity', 0),
        ('alarm_message', b''),
    ):
        dataset = f[f'{TEMPERATURE}/{name}']
        dataset.resize(dataset.shape[0] + 1, axis=0)
        dataset[-1] = zero


def test_write_strips_all_fields_of_each_series(
    runs: list[Path], tmp_path: Path
) -> None:
    for run in runs:
        modify(run, _pad_series(1, 1))
        modify(run, _pad_alarms)
    with h5py.File(checked(runs, STRIP).write(tmp_path / 'merged.nxs')) as f:
        log = f[TEMPERATURE]
        assert len(log['time']) == len(log['value']) == 3
        # One alarm row per run, as written by make_run
        assert list(log['alarm_time']) == [SECOND, 11 * SECOND]
        assert list(log['alarm_severity']) == [0, 0]
        assert list(log['alarm_message']) == [b'', b'']


@pytest.mark.parametrize('rules', [RULES, STRIP], ids=['keep', 'strip'])
def test_series_fields_of_different_length_are_an_error(
    runs: list[Path], rules: MergeRules
) -> None:
    def drop_last_row(f: h5py.File) -> None:
        dataset = f[f'{TEMPERATURE}/value']
        dataset.resize(dataset.shape[0] - 1, axis=0)

    modify(runs[1], drop_last_row)
    (error,) = checked(runs, rules).errors
    assert error.path == TEMPERATURE
    assert 'value in a.nxs has 1 rows, but time has 2' in error.message


def test_cue_index_of_padding_row_points_to_last_row_that_is_not(
    runs: list[Path], tmp_path: Path
) -> None:
    modify(runs[1], _pad_series(0, 1))  # run a has two readings, then the padding
    modify(runs[1], lambda f: f[f'{TEMPERATURE}/cue_index'].__setitem__(0, 2))
    with h5py.File(checked(runs, STRIP).write(tmp_path / 'merged.nxs')) as f:
        assert list(f[f'{TEMPERATURE}/cue_index']) == [1, 2]


def test_padding_with_data_is_an_error_even_if_stripping(runs: list[Path]) -> None:
    def pad_with_data(f: h5py.File) -> None:
        _pad_series(0, 1)(f)
        f[f'{TEMPERATURE}/value'][-1] = 7.0

    modify(runs[0], pad_with_data)
    (error,) = checked(runs, STRIP).errors
    assert error.path == TEMPERATURE
    assert 'data in rows with time 0' in error.message


def test_row_with_time_zero_inside_a_series_is_an_error_even_if_stripping(
    runs: list[Path],
) -> None:
    modify(runs[1], _pad_series(0, 1))
    modify(
        runs[1],
        lambda f: f[f'{TEMPERATURE}/time'].__setitem__(
            slice(None), [SECOND, 0, 2 * SECOND]
        ),
    )
    (error,) = checked(runs, STRIP).errors
    assert error.path == TEMPERATURE
    assert 'between others' in error.message


def test_single_file_is_copied_with_padding_stripped(
    runs: list[Path], tmp_path: Path
) -> None:
    modify(runs[1], _pad_series(1, 2))
    checked_runs = checked(runs[1:], STRIP)
    with h5py.File(checked_runs.write(tmp_path / 'stripped.nxs')) as f:
        assert list(f[f'{TEMPERATURE}/time']) == [SECOND, 2 * SECOND]
        assert list(f[f'{TEMPERATURE}/value']) == [10.0, 10.02]
        assert list(f[f'{EVENTS}/event_id']) == [3, 2, 2]
        assert list(f['entry/merged_runs']) == ['run_0']


def test_stripped_copies_merge_like_the_padded_runs(
    runs: list[Path], tmp_path: Path
) -> None:
    for run in runs:
        modify(run, _pad_series(1, 1))
    all_at_once = checked(runs, STRIP).write(tmp_path / 'all.nxs')
    stripped = [
        checked([run], STRIP).write(tmp_path / f'stripped-{run.name}') for run in runs
    ]
    checked_runs = checked(stripped, RULES)
    assert checked_runs.errors == ()
    _assert_same_datasets(all_at_once, checked_runs.write(tmp_path / 'again.nxs'))


def test_log_row_not_later_than_previous_run_is_an_error(runs: list[Path]) -> None:
    # Run b (runs[0]) has one reading, at 11 s. Move it before the end of run a.
    modify(runs[0], lambda f: f[f'{TEMPERATURE}/time'].__setitem__(0, SECOND))
    (error,) = checked(runs, RULES).errors
    assert error.path == TEMPERATURE
    assert 'overlaps' in error.message


def test_unsorted_log_within_a_run_is_appended_as_it_is(
    runs: list[Path], tmp_path: Path
) -> None:
    # Run a (runs[1]) has readings at 1 s and 2 s.
    modify(runs[1], lambda f: f[f'{TEMPERATURE}/time'].__setitem__(0, 3 * SECOND))
    checked_runs = checked(runs, RULES)
    assert checked_runs.issues == ()
    with h5py.File(checked_runs.write(tmp_path / 'merged.nxs')) as f:
        assert list(f[f'{TEMPERATURE}/time']) == [3 * SECOND, 2 * SECOND, 11 * SECOND]
        assert list(f[f'{TEMPERATURE}/value']) == [10.0, 10.02, 10.05]


def test_log_row_interleaved_with_previous_run_is_an_error(runs: list[Path]) -> None:
    # Run b (runs[0]) has one reading, at 11 s. Add one before the end of run a.
    def add_early_row(f: h5py.File) -> None:
        for name, early in (('time', SECOND), ('value', 10.05)):
            dataset = f[f'{TEMPERATURE}/{name}']
            dataset.resize(2, axis=0)
            dataset[1] = early

    modify(runs[0], add_early_row)
    (error,) = checked(runs, RULES).errors
    assert error.path == TEMPERATURE
    assert 'overlaps' in error.message


def test_unsorted_pulses_within_a_run_are_fine(runs: list[Path]) -> None:
    # Run a (runs[1]) has pulses at 1 s, 2 s, and 3 s.
    modify(runs[1], lambda f: f[f'{EVENTS}/event_time_zero'].__setitem__(0, 3 * SECOND))
    assert checked(runs, RULES).issues == ()


@pytest.mark.parametrize('times', [f'{EVENTS}/event_time_zero', f'{MONITOR}/time'])
def test_overlapping_pulses_are_an_error(runs: list[Path], times: str) -> None:
    # Run b (runs[0]) has a pulse at 11 s. Move it before the last pulse of run a.
    modify(runs[0], lambda f: f[times].__setitem__(0, 3 * SECOND))
    (error,) = checked(runs, RULES).errors
    assert error.path == times.rsplit('/', 1)[0]
    assert 'overlap' in error.message


def test_log_nested_in_group_labelled_as_log_is_an_error(runs: list[Path]) -> None:
    for run in runs:
        with h5py.File(run, 'r+') as f:
            parent = _group(f['/entry/instrument'], 'window_guard', 'NXlog')
            _log(parent, 'value', [SECOND], [1.0], 'mm')
    assert _error_paths(runs) == {'/entry/instrument/window_guard/value'}


def test_log_with_scalar_value_is_an_error(runs: list[Path]) -> None:
    for run in runs:
        with h5py.File(run, 'r+') as f:
            _group(f['/entry/instrument'], 'static', 'NXlog')['value'] = 3.0
    assert _error_paths(runs) == {'/entry/instrument/static/value'}


def _make_value_scalar(f: h5py.File) -> None:
    del f[f'{TEMPERATURE}/value']
    f[f'{TEMPERATURE}/value'] = 10.0


def _make_value_a_group(f: h5py.File) -> None:
    del f[f'{TEMPERATURE}/value']
    _group(f[TEMPERATURE], 'value', 'NXlog')


@pytest.mark.parametrize('changed_run', [0, 1])
@pytest.mark.parametrize(
    'change',
    [
        *(
            _delete(f'{TEMPERATURE}/{name}')
            for name in ('value', 'time', 'alarm_time', 'alarm_severity')
        ),
        _make_value_scalar,
        _make_value_a_group,
    ],
)
def test_difference_in_fields_of_log_is_an_error(
    runs: list[Path], change: Callable[[h5py.File], object], changed_run: int
) -> None:
    modify(runs[changed_run], change)
    errors = _error_paths(runs)
    assert errors
    assert all(path.startswith('/entry/sample/temperature') for path in errors)


@pytest.mark.parametrize('changed_run', [0, 1])
def test_index_field_missing_in_one_run_is_an_error(
    runs: list[Path], changed_run: int
) -> None:
    path = f'{MONITOR}/cue_index'
    for run in runs:
        with h5py.File(run, 'r+') as f:
            _stream(f[MONITOR], 'cue_index', [], 'int64')
    modify(runs[changed_run], _delete(path))
    assert _error_paths(runs) == {path}


def test_log_field_missing_in_a_later_run_is_an_error(runs: list[Path]) -> None:
    # Run b (runs[0]) is the later run.
    modify(runs[0], _delete(f'{TEMPERATURE}/alarm_severity'))
    assert _error_paths(runs) == {f'{TEMPERATURE}/alarm_severity'}
    with pytest.raises(MergeError, match=r'alarm_severity: missing in b\.nxs'):
        MergedRuns(runs, RULES).root


def test_log_field_without_the_time_field_of_its_series_is_an_error(
    runs: list[Path],
) -> None:
    for run in runs:
        modify(run, _delete(f'{TEMPERATURE}/time'))
        modify(run, _delete(f'{TEMPERATURE}/cue_index'))  # which would index time
    assert _error_paths(runs) == {f'{TEMPERATURE}/value'}
    merged = MergedRuns(runs, RULES).root
    with pytest.raises(
        MergeError, match=f'{TEMPERATURE}/value: has a row per row of time'
    ):
        merged[f'{TEMPERATURE}/value']


def test_unknown_field_of_log_is_an_error(runs: list[Path]) -> None:
    for run in runs:
        modify(run, lambda f: _stream(f[TEMPERATURE], 'flux', [1], 'int64'))
    assert _error_paths(runs) == {f'{TEMPERATURE}/flux'}


@pytest.mark.parametrize(('size', 'refused'), [(1, True), (0, False)])
def test_index_field_of_unknown_group_is_an_error_unless_empty(
    runs: list[Path], size: int, refused: bool
) -> None:
    path = '/entry/instrument/monitor_events/event_index'
    for run in runs:
        modify(
            run,
            lambda f: _stream(
                _group(f['entry/instrument'], 'monitor_events', 'NXdata'),
                'event_index',
                [0] * size,
                'int64',
            ),
        )
    assert _error_paths(runs) == ({path} if refused else set())


@pytest.mark.parametrize(('size', 'refused'), [(1, True), (0, False)])
def test_index_into_events_of_fixed_size_is_an_error_unless_empty(
    runs: list[Path], tmp_path: Path, size: int, refused: bool
) -> None:
    # Files that were cut down for tests have events of fixed size, and empty cues.
    def fix_size(f: h5py.File) -> None:
        events = f[EVENTS]
        for name in ('event_id', 'event_time_offset', 'event_time_zero', 'event_index'):
            values = events[name][()]
            del events[name]
            events[name] = values
        events['cue_index'].resize((size,))

    modify(runs[0], fix_size)
    merged = checked(runs[:1], RULES)
    assert {error.path for error in merged.errors} == (
        {f'{EVENTS}/cue_index'} if refused else set()
    )
    if not refused:
        with h5py.File(merged.write(tmp_path / 'merged.nxs')) as written:
            _assert_same_content(written, MergedRuns(runs[:1], RULES))


def test_spread_beyond_error_tolerance_is_an_error(tmp_path: Path) -> None:
    runs = [
        make_run(tmp_path / 'a.nxs', index=0, pulses=[[0]], temperature=[10.0]),
        make_run(tmp_path / 'b.nxs', index=1, pulses=[[0]], temperature=[10.0]),
        make_run(tmp_path / 'c.nxs', index=2, pulses=[[0]], temperature=[10.6]),
    ]
    (issue,) = checked(runs, RULES).issues
    assert (issue.severity, issue.path) == ('error', TEMPERATURE)


def test_spread_within_a_single_run_counts(tmp_path: Path) -> None:
    runs = [
        make_run(tmp_path / 'a.nxs', index=0, pulses=[[0]], temperature=[10.0, 10.2]),
        make_run(tmp_path / 'b.nxs', index=1, pulses=[[0]], temperature=[10.1]),
    ]
    (issue,) = checked(runs, RULES).issues
    assert (issue.severity, issue.path) == ('warning', TEMPERATURE)


def test_zero_tolerance_requires_identical_values(two_runs: TwoRuns) -> None:
    runs = two_runs(target=1.6)
    (issue,) = checked(runs, RULES).issues
    assert (issue.severity, issue.path) == ('error', TARGET)


def test_nan_in_checked_log_is_an_error(two_runs: TwoRuns) -> None:
    runs = two_runs(temperature=[np.nan])
    (issue,) = checked(runs, RULES).issues
    assert (issue.severity, issue.path) == ('error', TEMPERATURE)
    assert 'NaN' in issue.message


@pytest.mark.parametrize(
    'tolerance',
    [sc.scalar(1.0, unit='m'), sc.scalar(1.0)],
    ids=['other dimension', 'dimensionless'],
)
def test_tolerance_in_incompatible_unit_is_an_error(
    runs: list[Path], tolerance: sc.Variable
) -> None:
    rules = MergeRules(rules=(Rule(paths=(TEMPERATURE,), warn=tolerance),))
    (issue,) = checked(runs, rules).issues
    assert (issue.severity, issue.path) == ('error', TEMPERATURE)
    assert 'cannot convert' in issue.message


def test_tolerance_is_converted_to_unit_of_log(tmp_path: Path) -> None:
    runs = [
        make_run(
            tmp_path / f'{i}.nxs',
            index=i,
            pulses=[[0]],
            temperature=[10_000.0 + 200 * i],
            temperature_unit='mK',
        )
        for i in range(2)
    ]
    (issue,) = checked(runs, RULES).issues  # 200 mK, warn at 0.1 K
    assert (issue.severity, issue.path) == ('warning', TEMPERATURE)


def test_changing_log_without_rule_is_reported(runs: list[Path]) -> None:
    (issue,) = checked(runs, MergeRules()).issues
    assert (issue.severity, issue.path) == ('info', TEMPERATURE)


def test_rule_that_matches_no_log_is_a_warning(runs: list[Path]) -> None:
    rules = MergeRules(rules=(*RULES.rules, Rule(paths=('/x',), error=sc.scalar(0.0))))
    expected = (Issue('warning', '/x', 'rule matches no NXlog'),)
    assert checked(runs, rules).issues == expected
    assert MergedRuns(runs, rules).issues == expected


def test_rules_from_toml(tmp_path: Path) -> None:
    path = tmp_path / 'rules.toml'
    path.write_text(
        """
ignore = ["/entry/experiment_description"]

[[rule]]
paths = ["/entry/instrument/*/target_value"]
error = 0

[[rule]]
paths = ["/entry/sample/temperature"]
warn = "0.1K"
error = "5e-1 K"
"""
    )
    rules = MergeRules.from_toml(path)
    assert rules.ignore == ('/entry/experiment_description',)
    assert not rules.strip_padding
    target, temperature = rules.rules
    assert rules.rule_for(TARGET) is target
    assert rules.rule_for(TEMPERATURE) is temperature
    assert sc.identical(target.error, sc.scalar(0.0))
    assert target.warn is None
    assert sc.identical(temperature.warn, sc.scalar(0.1, unit='K'))
    assert sc.identical(temperature.error, sc.scalar(0.5, unit='K'))


@pytest.mark.parametrize(
    ('content', 'match'),
    [
        ('[[rule]]\npaths = ["/a"]\neror = 0\n', 'eror'),
        ('[[rule]]\nerror = 0\n', 'rule 0 .* paths'),
        ('[[rule]]\npaths = "/a"\nerror = 0\n', 'rule 0 .* paths'),
        ('ignore = "/a"\n', 'ignore'),
        ('[[rule]]\npaths = ["/a"]\nerror = "K"\n', 'rule 0 .* tolerance'),
        ('[[rule]]\npaths = ["/a"]\nerror = "1 blorbs"\n', 'rule 0'),
        ('[[rule]]\npaths = ["/a"]\n', 'rule 0 .* neither'),
    ],
    ids=[
        'unknown key',
        'no paths',
        'paths not a list',
        'ignore not a list',
        'no number',
        'unknown unit',
        'no tolerance',
    ],
)
def test_rules_from_toml_refuses_invalid_rules(
    tmp_path: Path, content: str, match: str
) -> None:
    path = tmp_path / 'rules.toml'
    path.write_text(content)
    with pytest.raises(ValueError, match=match):
        MergeRules.from_toml(path)


def test_strip_padding_from_toml(tmp_path: Path) -> None:
    path = tmp_path / 'rules.toml'
    path.write_text('strip_padding = true\n')
    assert MergeRules.from_toml(path).strip_padding
    path.write_text('strip_padding = "yes"\n')
    with pytest.raises(ValueError, match='strip_padding'):
        MergeRules.from_toml(path)


def test_rule_refuses_tolerance_without_unit() -> None:
    with pytest.raises(ValueError, match='without unit'):
        Rule(paths=('/a',), error=sc.scalar(0.0, unit=None))
