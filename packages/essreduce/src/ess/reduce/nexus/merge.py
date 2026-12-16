# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Merge the NeXus files of consecutive runs into a file that looks like one run.

A single file is accepted as well, which gives a copy with the padding stripped.
A merged file can be merged again, with more runs or with other merged files.

A dataset whose first dimension is unlimited holds data streamed during the run,
such as the fields of NXlog and NXevent_data groups, and of the NXdata groups of
monitors in histogram mode, with a histogram per row. The merge concatenates it
along that dimension, in the order of the runs' start times. Every other dataset
and attribute must be identical in all runs, except

- the per-run fields of NXentry (``start_time``, ``end_time``, ...), whose values
  for each run are kept in ``<entry>/merged_runs``, which lists the runs of a
  merged input in place of the input;
- ``minimum_value``, ``maximum_value``, and ``average_value`` of an NXlog, which
  are recomputed from the merged values;
- the paths that :attr:`MergeRules.ignore` matches.

The file writer allocates more rows than it fills and leaves the rest with
time 0. Those rows are an error, unless :attr:`MergeRules.strip_padding` is set,
which drops them from the start and the end of a series.

The file writer starts each series of an NXlog with the values from shortly
before the run. Those rows repeat the last rows of the previous run if it ended
shortly before. The merge drops them, so a log of a device that did not move
keeps a single value, as in a single run.

:class:`MergeRules` also says how much the values of an NXlog may vary over all
runs: the merge is meant for runs whose device settings are the same.

To write a merged file, make a plan, which checks everything up front, look at
its issues, then write the file:

.. code-block:: python

    plan = plan_merge(files, MergeRules.from_toml(rules_file))
    for issue in plan.issues:
        print(issue)
    plan.write(output)

The merged file is the first file with the data of the other runs appended, so
it keeps the attributes, links, chunking, and compression of the first file.

To feed the merged runs into a workflow without copying their data, open them.
The workflow reads the data from the files of the runs:

.. code-block:: python

    with open_merged(files, MergeRules.from_toml(rules_file)) as runs:
        wf[Filename[SampleRun]] = runs
        result = wf.compute(...)
    for issue in runs.issues:
        print(issue)

:func:`open_merged` checks the order of the runs and the NXlogs that the rules
match. Everything else is checked when the workflow first reads it, with the
checks of :func:`plan_merge`, so what the workflow does not read is not checked.
A failed check raises :class:`MergeError` in the workflow, and again when the
runs are closed, in case the workflow caught it.
"""

from __future__ import annotations

import os
import posixpath
import re
import shutil
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from functools import cache, partial
from itertools import count, pairwise
from pathlib import Path
from typing import Any, Literal, Self, TypeVar

import h5py
import numpy as np
import scipp as sc
import tomllib

_PER_RUN_ENTRY_FIELDS = (
    'start_time',
    'end_time',
    'entry_identifier',
    'entry_identifier_uuid',
    'scripts',
)
_PER_RUN_ROOT_ATTRS = ('file_name', 'file_time')
_MERGED_RUNS = 'merged_runs'
_LOG_SUMMARIES = {
    'minimum_value': np.min,
    'maximum_value': np.max,
    'average_value': np.mean,
}
_LOG_SERIES = {
    'time': ('value',),
    'alarm_time': ('alarm_message', 'alarm_severity'),
    'connection_status_time': ('connection_status',),
}
"""
The time fields of the series in an NXlog, mapped to the fields with a row per time.
"""
_INDEX_FIELDS = {
    ('NXevent_data', 'event_index'): 'event_time_offset',
    ('NXevent_data', 'cue_index'): 'event_time_offset',
    ('NXlog', 'cue_index'): 'time',
}
"""Fields that index into a sibling field, mapped to the name of that sibling."""
_INDEX_NAMES = {name for _, name in _INDEX_FIELDS}
_LOG_STREAMS = {
    *_LOG_SERIES,
    *(name for fields in _LOG_SERIES.values() for name in fields),
    'cue_timestamp_zero',
    'cue_index',
}
"""The extendable fields of an NXlog that the merge knows how to append."""
_COUNT_TIMES = {'NXevent_data': 'event_time_zero', 'NXdata': 'time'}
"""
The time field of groups of neutron counts, with a row per pulse, or per message
of histograms such as those of monitors in histogram mode.
"""
_BLOCK_BYTES = 64 * 1024**2
"""Most bytes of a dataset held in memory at once when appending a run."""
_TOLERANCE = re.compile(r'\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(.*?)\s*')


@dataclass(frozen=True, kw_only=True)
class Rule:
    """
    Tolerances on the spread (maximum minus minimum) of the values of NXlogs.

    The spread is taken over the values of all runs, so a single run whose
    values vary too much fails the check as well. A tolerance is converted to
    the unit of the log. Scipp does not convert between units with an offset,
    such as K and degC, even though a spread is a difference: write the
    tolerance of such a log in the log's unit.
    """

    paths: tuple[str, ...]
    """
    Glob patterns (:func:`fnmatch.fnmatchcase`) on absolute paths of NXlog groups,
    such as ``'/entry/instrument/*/target_value'``. ``*`` also matches ``/``.
    """
    warn: sc.Variable | None = None
    """A larger spread is a warning."""
    error: sc.Variable | None = None
    """A larger spread is an error. Zero, in any unit, requires identical values."""

    def __post_init__(self) -> None:
        if isinstance(self.paths, str) or not self.paths:
            raise ValueError(
                f'paths of a rule must be a tuple of patterns: {self.paths}'
            )
        if self.warn is None and self.error is None:
            raise ValueError(f'rule for {self.paths} sets neither warn nor error')
        for tolerance in (self.warn, self.error):
            if tolerance is None:
                continue
            # A unit-less tolerance would silently take the log's unit, which
            # file producers change, e.g., from mm to m.
            if tolerance.unit is None:
                raise ValueError(f'rule for {self.paths} has a tolerance without unit')
            if tolerance.value < 0:
                raise ValueError(f'rule for {self.paths} has a negative tolerance')

    def matches(self, path: str) -> bool:
        return any(fnmatchcase(path, pattern) for pattern in self.paths)


@dataclass(frozen=True, kw_only=True)
class MergeRules:
    """Which differences between runs prevent merging them."""

    rules: tuple[Rule, ...] = ()
    """
    Checks of NXlogs; the first rule that matches a log applies. Logs that no
    rule matches are not checked.
    """
    ignore: tuple[str, ...] = ()
    """
    Glob patterns on absolute paths of groups and datasets whose values,
    attributes, and contents may differ between runs. The merged file has those
    of the first run. Extendable datasets in them are appended all the same.
    """

    strip_padding: bool = False
    """
    Drop the rows of the series of NXlogs that the file writer padded with time 0,
    which it does by allocating more rows than it fills. The padding must be a
    block at the start or the end of a series, and zero in all fields of the
    series. By default, such rows are an error.
    """

    def __post_init__(self) -> None:
        if isinstance(self.ignore, str):
            raise ValueError(f'ignore must be a tuple of patterns: {self.ignore}')

    @classmethod
    def from_toml(cls, path: Path | str) -> MergeRules:
        """
        Rules from a TOML file.

        A tolerance is a string with a unit, such as ``'0.5 K'``, converted to the
        unit of the log's values. A number is dimensionless, except that ``0``
        requires identical values in any unit:

        .. code-block:: toml

            ignore = ["/entry/experiment_description"]
            strip_padding = true

            [[rule]]
            paths = ["/entry/instrument/*/target_value"]
            error = 0

            [[rule]]
            paths = ["/entry/sample/temperature"]
            warn = "0.1 K"
            error = "0.5 K"

        Parameters
        ----------
        path:
            The TOML file.

        Returns
        -------
        :
            The rules in the file.
        """
        with Path(path).open('rb') as f:
            content = tomllib.load(f)
        _refuse_unknown_keys(content, {'ignore', 'rule', 'strip_padding'}, f'{path}')
        rules = []
        for i, rule in enumerate(content.get('rule', [])):
            where = f'rule {i} in {path}'
            _refuse_unknown_keys(rule, {'paths', 'warn', 'error'}, where)
            try:
                rules.append(
                    Rule(
                        paths=_patterns(rule.get('paths'), 'paths'),
                        warn=_parse_tolerance(rule.get('warn')),
                        error=_parse_tolerance(rule.get('error')),
                    )
                )
            except (ValueError, sc.UnitError) as err:
                raise ValueError(f'{where}: {err}') from err
        try:
            ignore = _patterns(content.get('ignore', []), 'ignore')
        except ValueError as err:
            raise ValueError(f'{path}: {err}') from err
        strip_padding = content.get('strip_padding', cls.strip_padding)
        if not isinstance(strip_padding, bool):
            raise ValueError(
                f'{path}: strip_padding must be true or false, got {strip_padding!r}'
            )
        return cls(rules=tuple(rules), ignore=ignore, strip_padding=strip_padding)

    def rule_for(self, path: str) -> Rule | None:
        return next((rule for rule in self.rules if rule.matches(path)), None)

    def ignores(self, path: str) -> bool:
        """Whether ``path`` or a group that contains it is ignored."""
        return any(
            fnmatchcase(group, pattern)
            for group in _self_and_ancestors(path)
            for pattern in self.ignore
        )


def _refuse_unknown_keys(table: dict[str, Any], known: set[str], where: str) -> None:
    if unknown := table.keys() - known:
        raise ValueError(f'unknown keys {sorted(unknown)} in {where}')


def _patterns(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(p, str) for p in value):
        raise ValueError(f'{name} must be a list of strings, got {value!r}')
    return tuple(value)


def _parse_tolerance(value: Any) -> sc.Variable | None:
    if value is None:
        return None
    if isinstance(value, str):
        match = _TOLERANCE.fullmatch(value)
        if match is None:
            raise ValueError(
                f'cannot parse tolerance {value!r}, expected a number and a unit, '
                'such as "0.5 K"'
            )
        number, unit = match.groups()
        return sc.scalar(float(number), unit=unit)
    if isinstance(value, int | float) and not isinstance(value, bool):
        return sc.scalar(float(value))
    raise ValueError(f'a tolerance is a number or a string, got {value!r}')


def _self_and_ancestors(path: str) -> list[str]:
    """``'/a/b'`` gives ``['/a', '/a/b']``, and ``'/'`` gives ``['/']``."""
    parts = path.strip('/').split('/')
    return ['/' + '/'.join(parts[: i + 1]) for i in range(len(parts))]


@dataclass(frozen=True)
class Issue:
    """A finding about the runs to merge."""

    severity: Literal['info', 'warning', 'error']
    path: str
    """Path in the files, a file name, or the patterns of a rule."""
    message: str

    def __str__(self) -> str:
        return f'{self.severity}: {self.path}: {self.message}'


@dataclass(frozen=True)
class MergePlan:
    """
    Runs to merge, what the checks found, and which rows of each run go into the
    merged file. Holds no data of the runs.

    Make one with :func:`plan_merge`.
    """

    files: tuple[Path, ...]
    """The files of the runs, absolute, in the order of their start times."""
    issues: tuple[Issue, ...]
    stamps: tuple[tuple[int, int], ...] = field(repr=False)
    """Size and modification time of each file, to detect a changed file."""
    _streams: tuple[_Stream, ...] = field(repr=False)
    """The extendable datasets and the rows of each run they get, empty if the plan
    has errors."""

    @property
    def errors(self) -> tuple[Issue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == 'error')

    def write(self, output: Path | str) -> Path:
        """
        Write the merged file.

        The file is written under a temporary name next to ``output`` and renamed
        when complete, so ``output`` never holds a partial file. A partial file
        would look valid: it starts as a copy of the first run's file, so
        reducing it would silently give wrong results.

        Parameters
        ----------
        output:
            Path of the merged file. Must not exist.

        Returns
        -------
        :
            ``output``.

        Raises
        ------
        ValueError
            If the plan has errors.
        RuntimeError
            If a file changed since the plan was made.
        FileExistsError
            If ``output`` exists.
        """
        output = Path(output).resolve()
        self._check_mergeable()
        if output.exists():
            raise FileExistsError(output)
        partial = output.with_name(f'{output.name}.partial')
        try:
            shutil.copyfile(self.files[0], partial)
            with ExitStack() as stack:
                sources = [stack.enter_context(h5py.File(p, 'r')) for p in self.files]
                merged = stack.enter_context(h5py.File(partial, 'r+'))
                for stream in self._streams:
                    _write(merged[stream.paths[0]], stream, sources)
                _update_logs(merged, sources, self._streams)
                _update_entry(merged, sources, self.files)
                _update_root(merged, output)
            partial.replace(output)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        return output

    def open(self) -> h5py.File:
        """
        Open the merged runs without copying their data.

        The extendable datasets of the merged file are HDF5 virtual datasets that
        read the kept rows from the files of the runs. Only the metadata and the
        fields that index into a sibling, such as ``event_index``, are copied, to
        a temporary file that is removed when the merged file is closed.
        Everything that reads HDF5 files through h5py, such as ScippNexus and the
        workflows, sees the same content as in the file of :meth:`write`, except
        for ``file_name`` in the root attributes, which is removed. The workflows
        take the file in place of a file name.

        The files of the runs must stay in place and unchanged while the merged
        file is open: HDF5 reads a missing part of a virtual dataset as its fill
        value, without an error.

        A file opened here cannot be merged again, as its virtual datasets cannot
        be resized. Merge the runs it holds instead.

        Returns
        -------
        :
            The merged file, open read-only. Close it, or use it as a context
            manager, to remove its temporary file.

        Raises
        ------
        ValueError
            If the plan has errors.
        RuntimeError
            If a file changed since the plan was made.
        """
        self._check_mergeable()
        # HDF5 opens the sources of a virtual dataset with the driver of its file.
        # A file in memory would read the whole file of each run into memory on
        # every read (core driver), or read fill values (BytesIO), so the merged
        # file is a temporary file on disk.
        fd, name = tempfile.mkstemp(suffix='.nxs', prefix='merged-')
        os.close(fd)
        try:
            with ExitStack() as stack:
                merged = stack.enter_context(h5py.File(name, 'w'))
                sources = [stack.enter_context(h5py.File(p, 'r')) for p in self.files]
                first = _Run(self.files[0], sources[0])
                _read_layout(first)
                _write_virtual(merged, sources, first.layout, self._streams)
                _update_logs(merged, sources, self._streams)
                _update_entry(merged, sources, self.files)
                _update_root(merged, None)
            # HDF5 opens the sources in the mode of the file, so reopening it
            # read-only keeps the files of the runs read-only.
            return _TemporaryFile(name)
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise

    def _check_mergeable(self) -> None:
        if self.errors:
            raise ValueError(
                'cannot merge, the plan has errors:\n'
                + '\n'.join(map(str, self.errors))
            )
        if _stamps(self.files) != self.stamps:
            raise RuntimeError('input files changed since the plan was made')


class _TemporaryFile(h5py.File):
    """A file open read-only that is removed when closed."""

    def __init__(self, name: str) -> None:
        super().__init__(name, 'r')
        self._temporary = Path(name)

    def close(self) -> None:
        super().close()
        self._temporary.unlink(missing_ok=True)


def plan_merge(files: Sequence[Path | str], rules: MergeRules) -> MergePlan:
    """
    Check whether the runs in ``files`` can be merged.

    Reads metadata, NXlogs, and pulse times only, not events.

    Parameters
    ----------
    files:
        The NeXus files of the runs, in any order.
    rules:
        Which differences between the runs prevent merging them.

    Returns
    -------
    :
        The runs in the order of their start times, and the issues found.
    """
    with ExitStack() as stack:
        runs = _open_runs(files, stack)
        for run in runs:
            _read_layout(run)
        rows: dict[tuple[str, str], list[_Rows]] = {}
        issues = [
            *_check_order(runs),
            *_check_layout(runs, rules),
            *_check_streams(runs),
            *_check_pulses(runs),
            *_check_logs(runs, rules, rows),
        ]
        errors = any(issue.severity == 'error' for issue in issues)
        streams = (
            ()
            if errors
            else tuple(
                _plan_stream(runs, paths, rows, rules.strip_padding)
                for paths in _streams(runs[0].layout).values()
            )
        )
    paths = tuple(run.path for run in runs)
    return MergePlan(
        files=paths, issues=tuple(issues), stamps=_stamps(paths), _streams=streams
    )


class MergeError(Exception):
    """
    The runs differ in a way that prevents merging them.

    Raised by :func:`open_merged`, while a workflow reads :class:`MergedRuns`, and
    when they are closed. Not a ``ValueError`` or ``KeyError``, as code that reads
    NeXus files catches those to carry on without the object it tried to read:
    ScippNexus while following ``depends_on`` chains, and workflow providers that
    fall back to defaults, such as for the pulse period of the source. That would
    hide the error.
    """

    def __init__(self, errors: Sequence[Issue]) -> None:
        super().__init__('cannot merge:\n' + '\n'.join(map(str, errors)))
        self.errors = tuple(errors)


def open_merged(files: Sequence[Path | str], rules: MergeRules) -> MergedRuns:
    """
    Open the runs in ``files`` as one merged run, without copying their data.

    Checks the order of the runs and the NXlogs that ``rules`` match, as these
    rules hold whether or not a workflow reads those logs. Everything else is
    checked with the checks of :func:`plan_merge` when it is first read, so only
    what is read is checked.

    Parameters
    ----------
    files:
        The NeXus files of the runs, in any order. They must stay unchanged while
        the merged runs are open.
    rules:
        Which differences between the runs prevent merging them.

    Returns
    -------
    :
        The merged runs, read-only. Workflows take them in place of a file name.
        Close them, or use them as a context manager.

    Raises
    ------
    MergeError
        If the runs overlap in time, or a log that a rule matches violates it.
    """
    with ExitStack() as stack:
        runs = _open_runs(files, stack)
        scratch = stack.enter_context(
            h5py.File(uuid.uuid4().hex, 'w', driver='core', backing_store=False)
        )
        merged = MergedRuns(_Merge(runs, rules, scratch))
        stack.pop_all()
    return merged


def _open_runs(files: Sequence[Path | str], stack: ExitStack) -> list[_Run]:
    """Open the files of the runs, read-only, in the order of their start times."""
    if not files:
        raise ValueError('merging needs at least one file')
    opened = [
        (Path(p).resolve(), stack.enter_context(h5py.File(p, 'r'))) for p in files
    ]
    opened.sort(key=lambda run: _entry_time(run[1], 'start_time'))
    return [_Run(path, file) for path, file in opened]


def _stamps(files: Sequence[Path]) -> tuple[tuple[int, int], ...]:
    return tuple((p.stat().st_size, p.stat().st_mtime_ns) for p in files)


def _entry(file: h5py.File) -> h5py.Group:
    entries = [
        g for g in file.values() if _decode(g.attrs.get('NX_class')) == 'NXentry'
    ]
    if len(entries) != 1:
        raise ValueError(f'{file.filename} has {len(entries)} NXentry groups, not 1')
    return entries[0]


def _entry_time(file: h5py.File, name: str) -> datetime:
    return datetime.fromisoformat(_entry(file)[name].asstr()[()])


@dataclass(frozen=True, eq=False)
class _Object:
    """A group, dataset, or named datatype of a file, as the checks see it."""

    canonical: str
    """The first path of the object that was read; the others are hard links to it."""
    attrs: dict[str, Any]

    @property
    def nx_class(self) -> str | None:
        return _decode(self.attrs.get('NX_class'))


@dataclass(frozen=True, eq=False)
class _Group(_Object):
    pass


@dataclass(frozen=True, eq=False)
class _Dataset(_Object):
    type: bytes
    """The datatype, encoded by HDF5."""
    shape: tuple[int, ...] | None
    extendable: bool
    """Whether the first dimension is unlimited."""


_Node = _Object | h5py.SoftLink | h5py.ExternalLink


@dataclass(frozen=True)
class _Run:
    """The file of a run, open, and the records of its objects read so far."""

    path: Path
    file: h5py.File
    layout: dict[str, _Node] = field(default_factory=dict)
    """
    Records by path, of all paths after :func:`_read_layout`. A path through a
    soft or external link, or through a group listed under another path, is not
    in the layout.
    """
    objects: dict[int, _Object] = field(default_factory=dict)
    """Records by address in the file, which hard links share."""


def _read_layout(run: _Run) -> None:
    """
    Read every path of ``run`` into its layout.

    A group reached by several hard links is listed once with its contents.
    Walks with the low-level API of h5py, as the high-level API costs several
    times more per object, which adds up in files with thousands of objects.
    """

    def walk(group: h5py.h5g.GroupID, prefix: str) -> None:
        for name in group:
            path = f'{prefix}/{name.decode()}'
            if isinstance(oid := _read_link(run, group, name, path), h5py.h5g.GroupID):
                walk(oid, path)

    _read_node(run, '/')
    walk(h5py.h5g.open(run.file.id, b'/'), '')


def _read_node(run: _Run, path: str) -> _Node | None:
    """
    The record at ``path`` in ``run``, read into its layout on first use.

    None if there is no object at ``path``. Links on the way to ``path`` are
    followed, so ``path`` should be a path of the layout, for its record to be
    under that path.
    """
    if (node := run.layout.get(path)) is not None:
        return node
    if path == '/':
        root = h5py.h5o.open(run.file.id, b'/')
        node = run.layout['/'] = _read_object(root, '/')
        run.objects[h5py.h5o.get_info(root).addr] = node
        return node
    parent, name = path.rsplit('/', 1)
    group = _open_group(run, parent or '/')
    if group is None or not group.links.exists(name.encode()):
        return None
    _read_link(run, group, name.encode(), path)
    return run.layout[path]


def _read_children(run: _Run, path: str) -> list[str] | None:
    """
    The names in the group at ``path`` in ``run``, whose records are read into its
    layout. None if there is no group at ``path``.
    """
    if (group := _open_group(run, path)) is None:
        return None
    prefix = path.rstrip('/')
    names = []
    for name in group:
        names.append(decoded := name.decode())
        if (child := f'{prefix}/{decoded}') not in run.layout:
            _read_link(run, group, name, child)
    return names


def _open_group(run: _Run, path: str) -> h5py.h5g.GroupID | None:
    try:
        return h5py.h5g.open(run.file.id, path.encode())
    except (KeyError, ValueError):  # missing, or not a group
        return None


def _read_link(
    run: _Run, group: h5py.h5g.GroupID, name: bytes, path: str
) -> h5py.h5o.ObjectID | None:
    """
    Read the record of the link ``name`` in ``group``, whose path is ``path``, into
    the layout of ``run``: the link if it is soft or external, the object it
    points to otherwise.

    Returns the object if it was not read before, under another path.
    """
    link = group.links.get_info(name)
    oid = None
    if link.type != h5py.h5l.TYPE_HARD:
        node = h5py.Group(group).get(name, getlink=True)
    elif (node := run.objects.get(link.u)) is None:
        oid = h5py.h5o.open(group, name)
        node = run.objects[link.u] = _read_object(oid, path)
    run.layout[path] = node
    return oid


def _read_object(oid: h5py.h5o.ObjectID, path: str) -> _Object:
    attrs = _read_attrs(oid)
    if isinstance(oid, h5py.h5d.DatasetID):
        space = oid.get_space()
        maxshape = space.get_simple_extent_dims(True)
        return _Dataset(
            canonical=path,
            attrs=attrs,
            type=oid.get_type().encode(),
            shape=space.get_simple_extent_dims(),
            extendable=bool(maxshape) and maxshape[0] == h5py.h5s.UNLIMITED,
        )
    if isinstance(oid, h5py.h5g.GroupID):
        return _Group(canonical=path, attrs=attrs)
    return _Object(canonical=path, attrs=attrs)


def _read_attrs(oid: h5py.h5o.ObjectID) -> dict[str, Any]:
    """
    The attributes of an object, with the values that ``obj.attrs`` gives.

    Reads with the low-level API of h5py, which costs about half as much per
    attribute, and the checks read every attribute of every file.
    """
    attrs = {}
    for index in range(h5py.h5a.get_num_attrs(oid)):
        attr = h5py.h5a.open(oid, index=index)
        attrs[attr.name.decode()] = _attr_value(attr)
    return attrs


def _attr_value(attr: h5py.h5a.AttrID) -> Any:
    """The value of an attribute, read as by ``h5py.AttributeManager``."""
    dtype, shape = attr.dtype, attr.shape
    if shape is None:
        return h5py.Empty(dtype)
    mtype = h5py.h5t.py_create(dtype)
    if dtype.subdtype is not None:  # numpy has no array dtype at the top level
        dtype, subshape = dtype.subdtype
        shape += subshape
    value = np.zeros(shape, dtype=dtype)
    attr.read(value, mtype=mtype)
    string = h5py.check_string_dtype(dtype)
    if string is not None and string.length is None:
        if value.ndim == 0:
            return value[()].decode('utf-8', 'surrogateescape')
        value = np.array(
            [b.decode('utf-8', 'surrogateescape') for b in value.flat], dtype=dtype
        ).reshape(value.shape)
    return value[()] if value.ndim == 0 else value


def _resolve(run: _Run, path: str) -> _Object | None:
    """The object at ``path`` in ``run``, following links, None if there is none."""
    node = run.layout.get(path)
    if isinstance(node, _Object):
        return node
    # A link, or a path that is not in the layout
    obj = run.file.get(path)
    return None if obj is None else _read_object(obj.id, path)


def _read(file: h5py.File, path: str) -> Any:
    """The value of the dataset at ``path``, as ``file[path][()]`` with less cost."""
    return h5py.Dataset(h5py.h5d.open(file.id, path.encode()))[()]


def _nx_class(node: _Node | None) -> str | None:
    return node.nx_class if isinstance(node, _Object) else None


def _parent_class(run: _Run, path: str) -> str | None:
    return _nx_class(_resolve(run, _parent(path)))


def _parent(path: str) -> str:
    return path.rsplit('/', 1)[0] or '/'


def _join(group: str, name: str) -> str:
    return f'{group.rstrip("/")}/{name}'


def _canonical(node: _Node, path: str) -> str:
    return node.canonical if isinstance(node, _Object) else path


def _is_extendable(node: _Node | None) -> bool:
    return isinstance(node, _Dataset) and node.extendable


def _length(run: _Run, path: str) -> int:
    return _resolve(run, path).shape[0]


def _streams(layout: dict[str, _Node]) -> dict[_Dataset, list[str]]:
    """The extendable datasets of a layout, each with all its paths."""
    streams: dict[_Dataset, list[str]] = {}
    for path, node in layout.items():
        if _is_extendable(node):
            streams.setdefault(node, []).append(path)
    return streams


def _check_order(runs: list[_Run]) -> Iterator[Issue]:
    for a, b in pairwise(runs):
        if _entry_time(a.file, 'end_time') > _entry_time(b.file, 'start_time'):
            yield Issue('error', b.path.name, f'starts before the end of {a.path.name}')


def _check_layout(runs: list[_Run], rules: MergeRules) -> Iterator[Issue]:
    first, *others = runs
    entry = _entry(first.file).name
    may_differ = cache(partial(_may_differ, first, entry, rules))
    reference_value = cache(partial(_read, first.file))
    for other in others:
        names = (first.path.name, other.path.name)
        for path in sorted(first.layout.keys() | other.layout.keys()):
            yield from _compare_path(
                path,
                first.layout.get(path),
                other.layout.get(path),
                names=names,
                may_differ=may_differ(path),
                values=lambda: (reference_value(path), _read(other.file, path)),  # noqa: B023
            )


def _may_differ(first: _Run, entry: str, rules: MergeRules, path: str) -> bool:
    """
    Whether ``path`` may differ between runs: the per-run fields of ``entry``,
    the summaries of NXlogs, and ignored paths, each with its contents.
    """
    return rules.ignores(path) or any(
        _is_per_run(first, entry, group) for group in _self_and_ancestors(path)
    )


def _is_per_run(first: _Run, entry: str, path: str) -> bool:
    parent, name = path.rsplit('/', 1)
    if parent == entry:
        return name in _PER_RUN_ENTRY_FIELDS or name == _MERGED_RUNS
    return name in _LOG_SUMMARIES and _parent_class(first, path) == 'NXlog'


def _compare_path(
    path: str,
    a: _Node | None,
    b: _Node | None,
    *,
    names: tuple[str, str],
    may_differ: bool,
    values: Callable[[], tuple[Any, Any]] | None,
) -> Iterator[Issue]:
    """
    The differences between the records ``a`` and ``b`` of ``path`` in the first
    run and another, named ``names``, that prevent merging.

    An object reached by several hard links is compared under its canonical path;
    its other paths must be hard links to the same path in both runs.
    ``values`` reads the values of fixed-size datasets ``a`` and ``b``. If it is
    None, they are not compared.
    """
    where = ' and '.join(names)
    if a is None or b is None:
        present = a if b is None else b
        if present is not None and (not may_differ or _is_extendable(present)):
            yield Issue('error', path, f'missing in {names[1 if b is None else 0]}')
    elif may_differ:
        # Only what appending needs: an extendable dataset in both.
        if _is_extendable(a) or _is_extendable(b):
            yield from _compare_kind(path, a, b, where=where)
    elif _canonical(a, path) != _canonical(b, path):
        yield Issue('error', path, f'hard links differ between {where}')
    elif _canonical(a, path) == path:
        issues = list(_compare_kind(path, a, b, where=where))
        yield from issues
        if not issues and values is not None and _compares_values(path, a, False):
            yield from _compare_values(path, *values(), where=where)
        if isinstance(a, _Object) and type(a) is type(b):
            yield from _compare_attrs(path, a, b, where=where)


def _compares_values(path: str, node: _Node | None, may_differ: bool) -> bool:
    """Whether the values at ``path`` must be identical in all runs."""
    return (
        not may_differ
        and isinstance(node, _Dataset)
        and not node.extendable
        and node.canonical == path
    )


def _compare_kind(path: str, a: _Node, b: _Node, *, where: str) -> Iterator[Issue]:
    """The differences in kind, link target, dtype, and shape of ``a`` and ``b``."""
    if type(a) is not type(b):
        yield Issue('error', path, f'kind of object differs between {where}')
    elif isinstance(a, h5py.SoftLink):
        if a.path != b.path:
            yield Issue('error', path, f'soft link targets differ between {where}')
    elif isinstance(a, h5py.ExternalLink):
        if (a.filename, a.path) != (b.filename, b.path):
            yield Issue('error', path, f'external link targets differ between {where}')
    elif isinstance(a, _Dataset):
        if not _same_type(a.type, b.type):
            dtypes = [h5py.h5t.decode(t).dtype for t in (a.type, b.type)]
            yield Issue(
                'error', path, f'dtypes {dtypes[0]} and {dtypes[1]} of {where} differ'
            )
        elif a.extendable != b.extendable:
            yield Issue(
                'error', path, f'only one of {where} has an unlimited dimension'
            )
        elif a.extendable:
            if a.shape[1:] != b.shape[1:]:
                yield Issue('error', path, f'shapes {a.shape} and {b.shape} of {where}')
        elif a.shape != b.shape:
            yield Issue('error', path, f'shapes {a.shape} and {b.shape} of {where}')


def _same_type(a: bytes, b: bytes) -> bool:
    """Whether HDF5 deems the encoded types equal, which their encodings may not be."""
    return a == b or h5py.h5t.decode(a) == h5py.h5t.decode(b)


def _compare_values(path: str, a: Any, b: Any, *, where: str) -> Iterator[Issue]:
    if not _equal(a, b):
        yield Issue('error', path, f'values differ between {where}')


def _compare_attrs(path: str, a: _Object, b: _Object, *, where: str) -> Iterator[Issue]:
    per_run = _PER_RUN_ROOT_ATTRS if path == '/' else ()
    names_a = a.attrs.keys() - per_run
    names_b = b.attrs.keys() - per_run
    if names_a != names_b:
        yield Issue('error', path, f'attribute names differ between {where}')
    for name in sorted(names_a & names_b):
        if not _equal(a.attrs[name], b.attrs[name]):
            yield Issue('error', path, f'attribute {name!r} differs between {where}')


def _equal(a: Any, b: Any) -> bool:
    if type(a) is str and type(b) is str:  # most attributes, compared faster
        return a == b
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in 'fc'))


def _check_streams(runs: list[_Run]) -> Iterator[Issue]:
    for paths in _streams(runs[0].layout).values():
        for path in paths:
            yield from _check_stream(runs, path)


def _check_stream(runs: list[_Run], path: str) -> Iterator[Issue]:
    """Refuse an extendable dataset that the merge does not know how to append."""
    name = path.rsplit('/', 1)[1]
    nx_class = _parent_class(runs[0], path)
    if nx_class == 'NXlog' and name not in _LOG_STREAMS:
        yield Issue('error', path, 'unknown field of an NXlog')
    elif (
        name in _INDEX_NAMES
        and (nx_class, name) not in _INDEX_FIELDS
        and any(_length(run, path) for run in runs)
    ):
        yield Issue('error', path, f'cannot offset {name} in a {nx_class}')


def _check_pulses(runs: list[_Run]) -> Iterator[Issue]:
    for path, node in runs[0].layout.items():
        if (time_name := _COUNT_TIMES.get(_nx_class(node))) is not None:
            yield from _check_pulses_of(runs, path, time_name)


def _check_pulses_of(runs: list[_Run], path: str, time_name: str) -> Iterator[Issue]:
    """
    Refuse runs whose pulses in the group at ``path`` overlap, as the merged file
    could count neutrons twice.

    Messages from Kafka arrive out of order, so the pulses of a run are not
    sorted. The earliest pulse of a run must be later than the latest pulse of
    the runs before. The same holds for the rows of histograms (``NXdata``).
    """
    if not _is_extendable(_resolve(runs[0], f'{path}/{time_name}')):
        return
    latest = None
    for run in runs:
        if (pulses := run.file.get(f'{path}/{time_name}')) is None:
            return  # reported by the checks of the layout
        times = pulses[()]
        if times.size == 0:
            continue
        if latest is not None and times.min() <= latest:
            yield Issue(
                'error', path, f'{time_name} in {run.path.name} overlaps previous runs'
            )
            return
        latest = times.max() if latest is None else max(latest, times.max())


def _check_logs(
    runs: list[_Run], rules: MergeRules, rows: dict[tuple[str, str], list[_Rows]]
) -> Iterator[Issue]:
    """
    The issues of the NXlogs of the runs.

    Records the rows of each valid series in ``rows``, by the path of the log and
    the name of the time field of the series.
    """
    used: set[int] = set()  # ids, a Rule is not hashable
    seen: set[h5py.Dataset] = set()  # logs whose fields are hard-linked are alike
    for path, node in runs[0].layout.items():
        if _nx_class(node) != 'NXlog':
            continue
        rule = rules.rule_for(path)
        if rule is not None:
            used.add(id(rule))
        log = runs[0].file[path]
        key = log.get('value', log.get('time'))
        if key is None or key in seen:
            continue
        seen.add(key)
        yield from _check_log(runs, path, rule, rules.strip_padding, rows)
    yield from _unused_rules(rules, used)


def _unused_rules(rules: MergeRules, used: set[int]) -> Iterator[Issue]:
    """Warn about the rules whose ids are not in ``used``."""
    for rule in rules.rules:
        if id(rule) not in used:
            yield Issue('warning', ', '.join(rule.paths), 'rule matches no NXlog')


def _check_log(
    runs: list[_Run],
    path: str,
    rule: Rule | None,
    strip_padding: bool,
    rows: dict[tuple[str, str], list[_Rows]],
) -> list[Issue]:
    """
    The issues of the NXlog at ``path``.

    Records the rows of each valid series in ``rows``, by ``path`` and the name
    of the time field of the series.
    """
    if any(_resolve(run, path) is None for run in runs):
        return []  # reported by the checks of the layout
    log = runs[0].file[path]
    series = {
        time_name: _read_series(runs, path, time_name)
        for time_name in _LOG_SERIES
        if time_name in log
    }
    issues = [
        issue
        for time_name, fields in series.items()
        for issue in _check_log_series(
            runs, path, time_name, fields, strip_padding, rows
        )
    ]
    if any(issue.severity == 'error' for issue in issues) or 'value' not in log:
        return issues
    if 'time' in series:
        values = [fields['value'] for fields in series['time']]
        valid = [run.valid for run in rows[path, 'time']]
    else:
        values = [run.file[f'{path}/value'] for run in runs]
        valid = [range(v.shape[0]) for v in values]
    units = [_unit(_resolve(run, f'{path}/value')) for run in runs]
    return [*issues, *_check_log_values(path, values, valid, units, rule)]


def _check_log_series(
    runs: list[_Run],
    log: str,
    time_name: str,
    fields: list[dict[str, np.ndarray]],
    strip_padding: bool,
    rows: dict[tuple[str, str], list[_Rows]],
) -> list[Issue]:
    """
    The issues of a series of a log, whose fields in each run are ``fields``.
    Records the rows of the series in ``rows`` if it is valid.
    """
    try:
        series = _series_rows(runs, fields, time_name, strip_padding)
    except ValueError as err:
        return [Issue('error', log, str(err))]
    rows[log, time_name] = series
    return [
        Issue('info', log, f'{time_name} in {run.path.name}: stripped {stripped} rows')
        for run, run_rows in zip(runs, series, strict=True)
        if (stripped := run_rows.length - len(run_rows.valid)) > 0
    ]


@dataclass(frozen=True)
class _Rows:
    """The rows of a series of one run that go into the merged file."""

    length: int
    """All rows of the series, padding included."""
    valid: range
    """The rows that are not padding."""
    keep: range
    """The valid rows without the leading rows that repeat the previous run."""


def _read_series(
    runs: list[_Run], log: str, time_name: str
) -> list[dict[str, np.ndarray]]:
    """The fields of a series of a log, time first, in each run."""
    group = runs[0].file[log]
    names = [name for name in (time_name, *_LOG_SERIES[time_name]) if name in group]
    return [{name: _read(run.file, f'{log}/{name}') for name in names} for run in runs]


def _valid_rows(
    fields: dict[str, np.ndarray], time_name: str, run: str, *, strip_padding: bool
) -> range:
    """The rows of a series that are not padding by the file writer."""
    times = fields[time_name]
    for name, array in fields.items():
        if (rows := array.shape[0]) != len(times):
            raise ValueError(
                f'{name} in {run} has {rows} rows, but {time_name} has {len(times)}'
            )
    if not np.any(times == 0):
        return range(len(times))
    if not strip_padding:
        raise ValueError(
            f'{time_name} in {run} has rows with time 0, possibly padding by the '
            'file writer'
        )
    (written,) = np.nonzero(times)
    valid = range(written[0], written[-1] + 1) if written.size else range(0)
    if np.any(times[valid.start : valid.stop] == 0):
        raise ValueError(f'{time_name} in {run} has rows with time 0 between others')
    for name, array in fields.items():
        zero = np.zeros((), array.dtype)
        if np.any(array[: valid.start] != zero) or np.any(array[valid.stop :] != zero):
            raise ValueError(f'{name} in {run} has data in rows with time 0')
    return valid


def _series_rows(
    runs: list[_Run],
    series: list[dict[str, np.ndarray]],
    time_name: str,
    strip_padding: bool,
) -> list[_Rows]:
    """
    The rows of a series of each run that go into the merged file.

    ``series`` holds the fields of the series in each run, from
    :func:`_read_series`. The file writer does not guarantee sorted times, so the
    rows of a run may be unsorted. The leading rows not later than the latest time
    of the previous run are dropped if they are identical to the last rows of the
    previous run. Otherwise, they are an error, as are later rows that are not
    later than the previous run.
    """
    rows: list[_Rows] = []
    previous: dict[str, np.ndarray] = {}  # valid rows of the last run with rows
    for run, padded in zip(runs, series, strict=True):
        valid = _valid_rows(
            padded, time_name, run.path.name, strip_padding=strip_padding
        )
        fields = {
            name: field[valid.start : valid.stop] for name, field in padded.items()
        }
        times = fields[time_name]
        drop = 0
        if previous:
            latest = previous[time_name].max()
            later = times > latest
            drop = int(np.argmax(later)) if later.any() else len(times)
            if (
                drop > len(previous[time_name])
                or np.any(times[drop:] <= latest)
                or not all(
                    _equal(field[:drop], previous[name][len(previous[name]) - drop :])
                    for name, field in fields.items()
                )
            ):
                raise ValueError(
                    f'{time_name} of {run.path.name} overlaps the previous run'
                )
        rows.append(
            _Rows(
                length=len(padded[time_name]),
                valid=valid,
                keep=range(valid.start + drop, valid.stop),
            )
        )
        if len(times) > drop:
            previous = fields
    return rows


def _check_log_values(
    path: str,
    values: Sequence[np.ndarray | h5py.Dataset],
    valid: list[range],
    units: list[str | None],
    rule: Rule | None,
) -> Iterator[Issue]:
    if any(v.dtype.kind not in 'biuf' for v in values):
        if rule is not None:
            yield Issue(
                'error', path, f'cannot check values of dtype {values[0].dtype}'
            )
        return
    if len(set(units)) > 1:
        yield Issue('error', path, f'units differ between runs: {units}')
        return
    unit = units[0]
    merged = np.concatenate(
        [v[rows.start : rows.stop] for v, rows in zip(values, valid, strict=True)]
    )
    if merged.size == 0:
        return
    if merged.dtype.kind == 'f' and np.isnan(merged).any():
        if rule is not None:
            yield Issue('error', path, 'cannot check values that include NaN')
        return
    if merged.dtype.kind == 'b':
        merged = merged.astype('int8')
    # In the dtype of the values, as float64 cannot hold large integers exactly
    spread = np.max(np.max(merged, axis=0) - np.min(merged, axis=0)).item()
    if rule is None:
        if spread > 0:
            yield Issue('info', path, f'not checked, spread is {spread:g} {unit}')
        return
    for severity, tolerance in (('error', rule.error), ('warning', rule.warn)):
        if tolerance is None:
            continue
        try:
            limit = _in_unit(tolerance, unit)
        except sc.UnitError as err:
            yield Issue('error', path, f'cannot convert tolerance: {err}')
            return
        if spread > limit:
            yield Issue(
                severity,
                path,
                f'spread {spread:g} {unit} exceeds {severity} tolerance '
                f'{tolerance.value:g} {tolerance.unit}',
            )
            return


def _unit(dataset: _Object) -> str | None:
    return _decode(dataset.attrs.get('units'))


def _decode(value: Any) -> Any:
    return value.decode() if isinstance(value, bytes) else value


def _in_unit(tolerance: sc.Variable, unit: str | None) -> float:
    if tolerance.value == 0:
        return 0.0  # the same in any unit, and needs none
    return tolerance.to(unit=unit, dtype='float64').value


@dataclass(frozen=True)
class _Stream:
    """An extendable dataset and the rows of each run that make up its merged rows."""

    paths: tuple[str, ...]
    """All paths of the dataset; hard links share it."""
    rows: tuple[range, ...]
    """The rows of each run that go into the merged dataset."""
    offsets: tuple[int, ...]
    """Added to the values of each run, for fields that index into a sibling."""
    clips: tuple[range | None, ...]
    """Values of each run are clipped to this range before adding the offset."""

    def parts(self, sources: Sequence[h5py.File]) -> list[h5py.Dataset]:
        """The dataset in each of ``sources``, the files of the runs."""
        return [source[self.paths[0]] for source in sources]

    def shifts(self, run: int) -> bool:
        """Whether the values of run number ``run`` are clipped or offset."""
        return bool(self.offsets[run]) or self.clips[run] is not None

    def shift(self, run: int, block: np.ndarray) -> None:
        """Clip and offset, in place, a block of the rows of run number ``run``."""
        if (clip := self.clips[run]) is not None and len(clip):
            np.clip(block, clip.start, clip.stop - 1, out=block)
        if offset := self.offsets[run]:
            block += block.dtype.type(offset)


def _plan_stream(
    runs: list[_Run],
    paths: Sequence[str],
    rows: dict[tuple[str, str], list[_Rows]],
    strip_padding: bool,
) -> _Stream:
    """
    The extendable dataset at ``paths``, with the rows each run contributes.

    ``rows`` holds the rows of the series of NXlogs that are known already, by
    path of the log and name of the time field. The others are added.
    """
    first = runs[0]
    # Of the paths of a hard-linked dataset, one in an NXlog says which rows to keep.
    path = next((p for p in paths if _parent_class(first, p) == 'NXlog'), paths[0])
    parent, name = path.rsplit('/', 1)
    nx_class = _parent_class(first, path)
    stream_rows = _rows(runs, parent, nx_class, name, rows, strip_padding)
    offsets = (0,) * len(runs)
    clips: tuple[range | None, ...] = (None,) * len(runs)
    if (indexed := _INDEX_FIELDS.get((nx_class, name))) is not None:
        indexed_rows = _rows(runs, parent, nx_class, indexed, rows, strip_padding)
        kept = [len(run.keep) for run in indexed_rows]
        # An index of a dropped row points to the identical row before it.
        offsets = tuple(
            sum(kept[:k]) - run.keep.start for k, run in enumerate(indexed_rows)
        )
        # The file writer may write an index pointing into the padding of the
        # indexed series, such as a cue at the end of the allocated rows.
        # Clipping moves it to the nearest row that is not padding, so it is
        # still in range once the padding is stripped. Only the series of an
        # NXlog have padding stripped, so this is a no-op for NXevent_data.
        clips = tuple(
            run.valid if run.valid != range(run.length) else None
            for run in indexed_rows
        )
    return _Stream(
        paths=tuple(paths),
        rows=tuple(run.keep for run in stream_rows),
        offsets=offsets,
        clips=clips,
    )


def _rows(
    runs: list[_Run],
    parent: str,
    nx_class: str | None,
    name: str,
    rows: dict[tuple[str, str], list[_Rows]],
    strip_padding: bool,
) -> list[_Rows]:
    """The rows of ``parent/name`` of each run that go into the merged file."""
    if nx_class == 'NXlog':
        for time_name, fields in _LOG_SERIES.items():
            if name == time_name or name in fields:
                if (parent, time_name) not in rows:
                    series = _read_series(runs, parent, time_name)
                    rows[parent, time_name] = _series_rows(
                        runs, series, time_name, strip_padding
                    )
                return rows[parent, time_name]
    return [
        _Rows(length=n, valid=range(n), keep=range(n))
        for n in (_length(run, f'{parent}/{name}') for run in runs)
    ]


def _write(target: h5py.Dataset, stream: _Stream, sources: list[h5py.File]) -> None:
    """
    Make ``target`` hold the kept rows of ``stream`` of each of ``sources``, one
    after the other.

    The first part is the same as the content of ``target``, which is left alone
    if all of it is kept.
    """
    rows = stream.rows
    target.resize(sum(len(run) for run in rows), axis=0)
    row_bytes = target.dtype.itemsize * int(np.prod(target.shape[1:]))
    step = max(1, _BLOCK_BYTES // max(1, row_bytes))
    start = 0
    for k, (part, keep) in enumerate(zip(stream.parts(sources), rows, strict=True)):
        if k == 0 and keep == range(part.shape[0]) and not stream.shifts(k):
            start = len(keep)  # already in place
            continue
        for begin in range(keep.start, keep.stop, step):
            block = part[begin : min(begin + step, keep.stop)]
            stream.shift(k, block)
            target[start : start + len(block)] = block
            start += len(block)


def _write_virtual(
    merged: h5py.File,
    sources: list[h5py.File],
    layout: dict[str, _Node],
    streams: Sequence[_Stream],
) -> None:
    """
    Make the empty ``merged`` look like the merged file of ``sources``.

    Copies the first source, whose layout is ``layout``, except its extendable
    datasets, which become virtual datasets of the kept rows of all sources.
    Datasets whose values the merge shifts, the fields that index into a sibling,
    are copied and appended to.
    """
    first = sources[0]
    by_path = {stream.paths[0]: stream for stream in streams}
    for path, node in layout.items():
        if path == '/':
            _copy_attrs(first, merged)
        elif _canonical(node, path) != path:
            merged[path] = merged[node.canonical]  # hard link
        elif isinstance(node, h5py.SoftLink):
            merged[path] = node
        elif isinstance(node, h5py.ExternalLink):
            # HDF5 resolves a relative link from the directory of the file, which
            # is not that of the run for a merged file from MergePlan.open.
            directory = Path(first.filename).parent
            merged[path] = h5py.ExternalLink(str(directory / node.filename), node.path)
        elif isinstance(node, _Group):
            _copy_attrs(first[path], merged.create_group(path))
        elif (stream := by_path.get(path)) is None:
            first.copy(path, merged[_parent(path)], name=path.rsplit('/', 1)[1])
        elif any(map(stream.shifts, range(len(stream.rows)))):
            first.copy(path, merged[_parent(path)], name=path.rsplit('/', 1)[1])
            _write(merged[path], stream, sources)
        else:
            _copy_attrs(first[path], _create_virtual(merged, path, stream, sources))


def _create_virtual(
    merged: h5py.File, path: str, stream: _Stream, sources: list[h5py.File]
) -> h5py.Dataset:
    parts = stream.parts(sources)
    first = parts[0]
    layout = h5py.VirtualLayout(
        shape=(sum(len(run) for run in stream.rows), *first.shape[1:]),
        dtype=first.dtype,
        maxshape=first.maxshape,
    )
    start = 0
    for part, keep in zip(parts, stream.rows, strict=True):
        if not keep:
            continue
        source = h5py.VirtualSource(part)  # by the absolute path of its file
        layout[start : start + len(keep)] = source[keep.start : keep.stop]
        start += len(keep)
    return merged.create_virtual_dataset(path, layout)


def _copy_attrs(source: h5py.HLObject, target: h5py.HLObject) -> None:
    for name, value in source.attrs.items():
        # The dtype of the attribute, with its string encoding and length
        target.attrs.create(name, value, dtype=source.attrs.get_id(name).dtype)


def _update_logs(
    merged: h5py.File, sources: list[h5py.File], streams: Sequence[_Stream]
) -> None:
    """
    Set the summaries of the NXlogs of ``merged`` to those of the merged values.

    Reads the values of a stream from the files of the runs, ``sources``.
    """
    run = _Run(Path(merged.filename), merged)
    _read_layout(run)
    by_path = {path: stream for stream in streams for path in stream.paths}
    for path, node in run.layout.items():
        if _nx_class(node) != 'NXlog' or 'value' not in (log := merged[path]):
            continue
        if (stream := by_path.get(f'{path}/value')) is None:
            _set_summaries(log, log['value'][()])
        else:
            _set_summaries(log, _concatenate(stream, sources))


def _concatenate(stream: _Stream, sources: Sequence[h5py.File]) -> np.ndarray:
    """The kept rows of ``stream`` in the files of the runs, without shifts."""
    return np.concatenate(
        [
            part[keep.start : keep.stop]
            for part, keep in zip(stream.parts(sources), stream.rows, strict=True)
        ]
    )


def _set_summaries(log: h5py.Group, values: np.ndarray) -> None:
    """Set the summaries of the NXlog ``log`` to those of ``values``."""
    if values.size == 0 or values.dtype.kind not in 'biuf':
        return
    for name, summarize in _LOG_SUMMARIES.items():
        if name in log:
            log[name][()] = summarize(values)


def _update_entry(
    merged: h5py.File, sources: list[h5py.File], files: Sequence[Path]
) -> None:
    """
    Set the end time of the last run, and keep the per-run fields of all runs.

    A merged source contributes the runs it lists, not a run of its own.
    """
    entry = _entry(merged)
    if 'end_time' in entry:
        entry['end_time'][()] = _entry(sources[-1])['end_time'][()]
    if _MERGED_RUNS in entry:  # the first source is a merged file
        del entry[_MERGED_RUNS]
    merged_runs = entry.create_group(_MERGED_RUNS)
    merged_runs.attrs['NX_class'] = 'NXcollection'
    names = (f'run_{i}' for i in count())
    for source, path in zip(sources, files, strict=True):
        source_entry = _entry(source)
        if (runs := source_entry.get(_MERGED_RUNS)) is not None:
            for i in range(len(runs)):
                source.copy(runs[f'run_{i}'], merged_runs, name=next(names))
            continue
        group = merged_runs.create_group(next(names))
        group.attrs['NX_class'] = 'NXcollection'
        group.create_dataset('file_name', data=path.name, dtype=h5py.string_dtype())
        for name in _PER_RUN_ENTRY_FIELDS:
            if name in source_entry:
                source.copy(source_entry[name], group, name=name)


def _update_root(merged: h5py.File, output: Path | None) -> None:
    """
    Describe the merged file in the attributes the file writer sets.

    The merged runs of :func:`open_merged` and the merged file of
    :meth:`MergePlan.open`, with ``output`` None, have no file name.
    """
    if 'file_name' in merged.attrs:
        if output is None:
            del merged.attrs['file_name']
        else:
            merged.attrs['file_name'] = str(output)
    if 'file_time' in merged.attrs:
        now = datetime.now(UTC).isoformat(timespec='milliseconds')
        merged.attrs['file_time'] = now.replace('+00:00', 'Z')


class _MergedNode:
    """An object of :class:`MergedRuns`, with the interface of h5py that ScippNexus
    uses."""

    def __init__(self, merge: _Merge, name: str) -> None:
        self._merge = merge
        self._name = name

    @property
    def name(self) -> str:
        """The path by which the object was reached, as in h5py."""
        return self._name

    @property
    def file(self) -> MergedRuns:
        return self._merge.root

    @property
    def parent(self) -> _MergedGroup:
        return self._merge.node(posixpath.dirname(self._name))

    def __repr__(self) -> str:
        return f'<{type(self).__name__} "{self._name}">'


class _MergedGroup(_MergedNode):
    def __init__(self, merge: _Merge, name: str, key: str) -> None:
        super().__init__(merge, name)
        self._key = key

    @property
    def attrs(self) -> h5py.AttributeManager:
        return self._merge.attrs(self._key)

    def keys(self) -> list[str]:
        return self._merge.children(self._key)

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __len__(self) -> int:
        return len(self.keys())

    def __contains__(self, name: str) -> bool:
        return self.get(name) is not None

    def items(self) -> list[tuple[str, Any]]:
        return [(name, self.get(name)) for name in self.keys()]

    def values(self) -> list[Any]:
        return [self.get(name) for name in self.keys()]

    def __getitem__(self, name: str) -> Any:
        return self._merge.node(self._path(name))

    def get(self, name: str, default: Any = None, *, getlink: bool = False) -> Any:
        try:
            if getlink:
                return self._merge.link(self._path(name))
            return self[name]
        except KeyError:
            return default

    def _path(self, name: str) -> str:
        return posixpath.normpath(posixpath.join(self._name, name))


class MergedRuns(_MergedGroup):
    """
    Runs opened by :func:`open_merged`, read-only, as one merged run.

    Reads like the merged file of :meth:`MergePlan.write`, except for
    ``file_name`` in the root attributes, which it does not have, and
    ``file_time``. It is the root group of the merged run, with the part of the
    interface of :class:`h5py.Group` that ScippNexus uses, so a
    :class:`scippnexus.Group` can wrap it.

    Reading an object for the first time checks it against the other runs. A
    failed check raises :class:`MergeError`. The issues found are kept in
    :attr:`issues`, and closing raises if there are errors among them.
    """

    def __init__(self, merge: _Merge) -> None:
        super().__init__(merge, '/', '/')
        merge.root = self

    @property
    def files(self) -> tuple[Path, ...]:
        """The files of the runs, absolute, in the order of their start times."""
        return tuple(run.path for run in self._merge.runs)

    @property
    def issues(self) -> tuple[Issue, ...]:
        """What the checks found so far."""
        return tuple(self._merge.issues)

    @property
    def errors(self) -> tuple[Issue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == 'error')

    def close(self) -> None:
        """
        Close the files of the runs.

        Raises
        ------
        MergeError
            If a check failed while the runs were open, even if the failure was
            caught by the reader.
        """
        self._merge.close()
        if errors := self.errors:
            raise MergeError(errors)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if isinstance(exc, MergeError):
            self._merge.close()  # raised already
        else:
            self.close()


class _MergedDataset(_MergedNode):
    """A dataset that is not extendable: of the first run, or computed by the merge."""

    def __init__(self, merge: _Merge, name: str, key: str, dataset: h5py.Dataset):
        super().__init__(merge, name)
        self._key = key
        self._dataset = dataset
        self.shape = dataset.shape
        self.dtype = dataset.dtype
        self.ndim = dataset.ndim
        self.maxshape = dataset.maxshape

    @property
    def attrs(self) -> h5py.AttributeManager:
        return self._dataset.attrs

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: Any) -> Any:
        return self._merge.values(self._key)[index]

    def read_direct(
        self, dest: np.ndarray, source_sel: Any = None, dest_sel: Any = None
    ) -> None:
        self._merge.values(self._key).read_direct(dest, source_sel, dest_sel)

    def asstr(self, *args: Any, **kwargs: Any) -> Any:
        return self._merge.values(self._key).asstr(*args, **kwargs)


class _MergedStream(_MergedNode):
    """An extendable dataset: the kept rows of all runs, read from their files."""

    def __init__(
        self, merge: _Merge, name: str, stream: _Stream, parts: list[h5py.Dataset]
    ) -> None:
        super().__init__(merge, name)
        self._stream = stream
        self._parts = parts
        self._starts = np.cumsum([0, *map(len, stream.rows)]).tolist()
        first = parts[0]
        self.shape = (self._starts[-1], *first.shape[1:])
        self.dtype = first.dtype
        self.ndim = first.ndim
        self.maxshape = first.maxshape

    @property
    def attrs(self) -> h5py.AttributeManager:
        return self._parts[0].attrs

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, index: Any) -> np.ndarray:
        return self._read(index, lambda part: part)

    def asstr(self, *args: Any, **kwargs: Any) -> _Selectable:
        return _Selectable(
            partial(self._read, read=lambda part: part.asstr(*args, **kwargs))
        )

    def read_direct(
        self, dest: np.ndarray, source_sel: Any = None, dest_sel: Any = None
    ) -> None:
        start, stop, step, rest = self._split(source_sel)
        if step != 1 or dest_sel is not None:
            dest[() if dest_sel is None else dest_sel] = self[source_sel]
            return
        for k, part_rows, dest_rows in self._pieces(start, stop):
            self._parts[k].read_direct(
                dest, source_sel=(part_rows, *rest), dest_sel=dest_rows
            )
            self._stream.shift(k, dest[dest_rows])

    def _read(self, index: Any, read: Callable[[h5py.Dataset], Any]) -> np.ndarray:
        start, stop, step, rest = self._split(index)
        blocks = []
        for k, part_rows, _ in self._pieces(start, stop):
            block = np.asarray(read(self._parts[k])[(part_rows, *rest)])
            self._stream.shift(k, block)
            blocks.append(block)
        if not blocks:
            blocks.append(np.asarray(read(self._parts[0])[(slice(0, 0), *rest)]))
        out = np.concatenate(blocks)
        if step is None:
            return out[0]
        return out if step == 1 else out[::step]

    def _split(self, index: Any) -> tuple[int, int, int | None, tuple[Any, ...]]:
        """
        The start, stop, and step of the selection along the first axis, with step
        None for an integer, and the selection along the other axes.
        """
        if index is None or index is Ellipsis or index == ():
            index = (slice(None),)
        elif not isinstance(index, tuple):
            index = (index,)
        first, rest = index[0], index[1:]
        if first is Ellipsis:
            first, rest = slice(None), (Ellipsis, *rest)
        if isinstance(first, int | np.integer):
            i = int(first) + (self.shape[0] if first < 0 else 0)
            if not 0 <= i < self.shape[0]:
                raise IndexError(f'index {first} is out of range for {self._name}')
            return i, i + 1, None, rest
        if isinstance(first, slice):
            start, stop, step = first.indices(self.shape[0])
            return start, max(start, stop), step, rest
        raise TypeError(f'{self._name} cannot be indexed with {index!r}')

    def _pieces(self, start: int, stop: int) -> Iterator[tuple[int, slice, slice]]:
        """
        For each run with rows in ``[start, stop)`` of the merged rows: the number
        of the run, its rows, and their place in the selection.
        """
        for k, keep in enumerate(self._stream.rows):
            lo, hi = max(start, self._starts[k]), min(stop, self._starts[k + 1])
            if lo < hi:
                first = keep.start + lo - self._starts[k]
                yield k, slice(first, first + hi - lo), slice(lo - start, hi - start)


@dataclass(frozen=True)
class _Selectable:
    """Values to select from, such as those of ``h5py.Dataset.asstr``."""

    select: Callable[[Any], np.ndarray]

    def __getitem__(self, index: Any) -> np.ndarray:
        return self.select(index)


_T = TypeVar('_T')


class _Merge:
    """
    The state of :class:`MergedRuns`: the runs, the checks done, and the plans of
    the extendable datasets.

    Objects are identified by their path in the layout of the first run, called
    key here: the path with soft links resolved and with each group under its
    canonical path. Each check runs once, under a lock, as several threads of a
    workflow may read at the same time.
    """

    def __init__(self, runs: list[_Run], rules: MergeRules, scratch: h5py.File):
        self.runs = runs
        self.rules = rules
        self.issues: list[Issue] = []
        self.root: MergedRuns
        self._first = runs[0]
        self._lock = threading.RLock()
        self._done: dict[tuple[str, str], Any] = {}
        self._may_differ: dict[str, bool] = {}
        self._rows: dict[tuple[str, str], list[_Rows]] = {}
        self._objects: dict[str, h5py.HLObject] = {}
        self._report(_check_order(runs))
        first = self._first.file
        self._entry = _entry(first).name
        # What differs from the first run, apart from the extendable datasets, is
        # written to ``scratch``, a file in memory, so it has the h5py objects of
        # a file, with string encodings and attribute ids.
        self._scratch = scratch
        _copy_attrs(first, scratch)
        _update_root(scratch, None)
        entry = scratch.create_group(self._entry)
        _copy_attrs(first[self._entry], entry)
        if 'end_time' in first[self._entry]:
            first.copy(first[f'{self._entry}/end_time'], entry, name='end_time')
        _update_entry(scratch, [run.file for run in runs], [run.path for run in runs])
        self._check_rules()

    def close(self) -> None:
        self._scratch.close()
        for run in self.runs:
            run.file.close()

    def _report(self, issues: Iterable[Issue]) -> None:
        issues = list(issues)
        self.issues.extend(issues)
        if errors := [issue for issue in issues if issue.severity == 'error']:
            raise MergeError(errors)

    def _once(self, check: str, key: str, compute: Callable[[], _T]) -> _T:
        """
        The result of ``compute``, the first time for ``check`` and ``key``, and
        the result or the :class:`MergeError` of that time afterwards.
        """
        with self._lock:
            if (check, key) in self._done:
                result = self._done[check, key]
                if isinstance(result, MergeError):
                    raise MergeError(result.errors)
                return result
            try:
                result = compute()
            except MergeError as err:
                self._done[check, key] = err
                raise
            self._done[check, key] = result
            return result

    def _check_rules(self) -> None:
        """Check the NXlogs that the rules match, and warn about unused rules."""
        if not self.rules.rules:
            return
        used: set[int] = set()
        errors: list[Issue] = []
        for path, _ in self._links():
            rule = self.rules.rule_for(path)
            if rule is not None and _nx_class(_resolve(self._first, path)) == 'NXlog':
                used.add(id(rule))
                _collect(partial(self._log, path), errors)
        self._report(_unused_rules(self.rules, used))
        if errors:
            raise MergeError(errors)

    def _record(self, path: str) -> _Node | None:
        """The record of ``path`` in the first run, after comparing it in all runs."""
        return self._once('record', path, partial(self._compare, path))

    def _compare(self, path: str) -> _Node | None:
        first, *others = (_read_node(run, path) for run in self.runs)
        names = [run.path.name for run in self.runs]
        may_differ = self._differs(path)
        self._report(
            issue
            for k, other in enumerate(others, start=1)
            for issue in _compare_path(
                path,
                first,
                other,
                names=(names[0], names[k]),
                may_differ=may_differ,
                values=None,
            )
        )
        return first

    def _differs(self, path: str) -> bool:
        if (differs := self._may_differ.get(path)) is None:
            differs = self._may_differ[path] = _may_differ(
                self._first, self._entry, self.rules, path
            )
        return differs

    def _in_scratch(self, key: str) -> bool:
        """Whether the object at ``key`` is the one of the scratch file."""
        merged_runs = f'{self._entry}/{_MERGED_RUNS}'
        return (
            key in (f'{self._entry}/end_time', merged_runs)
            or key.startswith(f'{merged_runs}/')
        ) and key in self._scratch

    def _object(self, key: str) -> h5py.HLObject:
        """The h5py object at ``key`` of the scratch file or the first run."""
        if (obj := self._objects.get(key)) is None:
            file = self._scratch if self._in_scratch(key) else self._first.file
            obj = self._objects[key] = file[key]
        return obj

    def node(self, name: str) -> Any:
        """The object at the absolute path ``name``."""
        key = self._located(name)
        if not isinstance(key, str):  # behind an external link
            return key
        if key == '/':
            return self.root
        with self._lock:
            obj = self._object(key)
            if isinstance(obj, h5py.Group):
                return _MergedGroup(self, name, key)
            if not isinstance(obj, h5py.Dataset):
                return obj  # a named datatype
            if not self._in_scratch(key) and _is_extendable(self._first.layout[key]):
                return _MergedStream(self, name, *self._stream(key))
            return _MergedDataset(self, name, key, obj)

    def _located(self, name: str) -> str | h5py.HLObject:
        return self._once('locate', name, partial(self._locate, name))

    def _locate(self, name: str) -> str | h5py.HLObject:
        """
        The key of the object at the absolute path ``name``, after comparing each
        path on the way in all runs, or the object of the first run if it is
        behind an external link.
        """
        key = '/'
        parts = [part for part in name.split('/') if part]
        for i, part in enumerate(parts):
            path = _join(key, part)
            if self._in_scratch(path):
                key = path
                continue
            node = self._record(path)
            if isinstance(node, h5py.SoftLink):
                target = self._locate(posixpath.join(key, node.path))
            elif isinstance(node, h5py.ExternalLink):
                target = self._first.file[path]
            elif node is None:
                raise KeyError(f"no object '{name}' in the merged runs")
            else:
                target = node.canonical
            if not isinstance(target, str):
                rest = '/'.join(parts[i + 1 :])
                return target[rest] if rest else target
            key = target
        return key

    def link(self, name: str) -> h5py.HardLink | h5py.SoftLink | h5py.ExternalLink:
        """The link at the absolute path ``name``, as h5py gives it."""
        parent, base = self._located(_parent(name)), posixpath.basename(name)
        if not isinstance(parent, str):  # behind an external link
            return parent.get(base, getlink=True)
        if self._in_scratch(path := _join(parent, base)):
            return h5py.HardLink()
        if (node := self._record(path)) is None:
            raise KeyError(f"no object '{name}' in the merged runs")
        return (
            node
            if isinstance(node, h5py.SoftLink | h5py.ExternalLink)
            else h5py.HardLink()
        )

    def attrs(self, key: str) -> h5py.AttributeManager:
        if key == '/':
            self._record('/')
            return self._scratch.attrs
        with self._lock:
            return self._object(key).attrs

    def children(self, key: str) -> list[str]:
        """The names in the group at ``key``, after comparing them in all runs."""
        if self._in_scratch(key):
            return list(self._scratch[key])
        return self._once('children', key, partial(self._list, key))

    def _list(self, key: str) -> list[str]:
        names = [_read_children(run, key) for run in self.runs]
        errors: list[Issue] = []
        for name in dict.fromkeys(n for run_names in names for n in run_names or ()):
            _collect(partial(self._record, _join(key, name)), errors)
        if errors:
            raise MergeError(errors)
        if key == self._entry and _MERGED_RUNS not in names[0]:
            return [*names[0], _MERGED_RUNS]
        return names[0]

    def values(self, key: str) -> h5py.Dataset:
        """
        The dataset at ``key`` to read the values from, after comparing them in all
        runs: the dataset of the first run, or of the scratch file.
        """
        return self._once('values', key, partial(self._check_values, key))

    def _check_values(self, key: str) -> h5py.Dataset:
        if self._in_scratch(key):
            return self._object(key)
        log, name = key.rsplit('/', 1)
        if name in _LOG_SUMMARIES and _parent_class(self._first, key) == 'NXlog':
            return self._once('summaries', log, partial(self._summarize, log))[name]
        if _compares_values(key, self._first.layout[key], self._differs(key)):
            reference = _read(self._first.file, key)
            names = [run.path.name for run in self.runs]
            self._report(
                issue
                for k, run in enumerate(self.runs[1:], start=1)
                for issue in _compare_values(
                    key,
                    reference,
                    _read(run.file, key),
                    where=f'{names[0]} and {names[k]}',
                )
            )
        return self._object(key)

    def _summarize(self, log: str) -> h5py.Group:
        """The summaries of the NXlog at ``log``, of the merged values, in scratch."""
        source = self._first.file[log]
        target = self._scratch.require_group(log)
        for name in _LOG_SUMMARIES:
            if name in source:
                self._first.file.copy(source[name], target, name=name)
        if 'value' in source:
            _set_summaries(target, self.node(f'{log}/value')[()])
        return target

    def _stream(self, key: str) -> tuple[_Stream, list[h5py.Dataset]]:
        """The plan of the extendable dataset at ``key`` and its dataset in each run."""
        return self._once('stream', key, partial(self._plan, key))

    def _plan(self, key: str) -> tuple[_Stream, list[h5py.Dataset]]:
        paths = self._hard_links(key)
        for path in paths:
            self._record(path)
        self._report(
            issue for path in paths for issue in _check_stream(self.runs, path)
        )
        for path in paths:
            group = _parent(path)
            nx_class = _parent_class(self._first, path)
            if nx_class == 'NXlog':
                self._log(group)
            elif (time_name := _COUNT_TIMES.get(nx_class)) is not None:
                issues = _check_pulses_of(self.runs, group, time_name)
                self._once('pulses', group, partial(self._report, issues))
        stream = _plan_stream(self.runs, paths, self._rows, self.rules.strip_padding)
        return stream, [run.file[key] for run in self.runs]

    def _hard_links(self, key: str) -> list[str]:
        """All paths of the object at ``key`` in the first run."""
        info = h5py.h5o.get_info(self._object(key).id)
        if info.rc == 1:
            return [key]
        paths = [path for path, address in self._links() if address == info.addr]
        return paths if key in paths else [key, *paths]

    def _links(self) -> list[tuple[str, int]]:
        """The paths of the hard links of the first run, with their addresses."""

        def visit() -> list[tuple[str, int]]:
            links: list[tuple[str, int]] = []
            self._first.file.id.links.visit(
                lambda name, link: (
                    links.append((f'/{name.decode()}', link.u))
                    if link.type == h5py.h5l.TYPE_HARD
                    else None
                ),
                info=True,
            )
            return links

        return self._once('links', '/', visit)

    def _log(self, path: str) -> None:
        """Check the NXlog at ``path``, with the rows of its series for planning."""
        key = self._record(path).canonical

        def check() -> None:
            self.children(key)
            self._report(
                _check_log(
                    self.runs,
                    key,
                    self.rules.rule_for(key),
                    self.rules.strip_padding,
                    self._rows,
                )
            )

        self._once('log', key, check)


def _collect(check: Callable[[], object], errors: list[Issue]) -> None:
    """Run ``check``, adding the errors of a :class:`MergeError` to ``errors``."""
    try:
        check()
    except MergeError as err:
        errors.extend(err.errors)
