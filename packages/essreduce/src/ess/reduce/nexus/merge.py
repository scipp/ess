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
Make a plan, look at its issues, then write the merged file:

.. code-block:: python

    plan = plan_merge(files, MergeRules.from_toml(rules_file))
    for issue in plan.issues:
        print(issue)
    plan.write(output)

The merged file is the first file with the data of the other runs appended, so
it keeps the attributes, links, chunking, and compression of the first file.

To feed the merged runs into a workflow without copying their data, open them
instead. The data stays in the files of the runs:

.. code-block:: python

    with plan.open() as merged:
        wf[Filename[SampleRun]] = merged
        result = wf.compute(...)
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from functools import cache
from itertools import count, pairwise
from pathlib import Path
from typing import Any, Literal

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
                _update_logs(merged, _read_layout(merged), sources, self._streams)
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
                layout = _read_layout(sources[0])
                _write_virtual(merged, sources, layout, self._streams)
                _update_logs(merged, layout, sources, self._streams)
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
    if not files:
        raise ValueError('merging needs at least one file')
    with ExitStack() as stack:
        opened = sorted(
            (
                (Path(p).resolve(), stack.enter_context(h5py.File(p, 'r')))
                for p in files
            ),
            key=lambda run: _entry_time(run[1], 'start_time'),
        )
        runs = [_Run(path, file, _read_layout(file)) for path, file in opened]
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
            () if errors else tuple(_merged_streams(runs, rows, rules.strip_padding))
        )
    paths = tuple(run.path for run in runs)
    return MergePlan(
        files=paths, issues=tuple(issues), stamps=_stamps(paths), _streams=streams
    )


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
    """The first path of the object; the others are hard links to it."""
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
    """The file of a run, open, and its layout."""

    path: Path
    file: h5py.File
    layout: dict[str, _Node]


def _read_layout(file: h5py.File) -> dict[str, _Node]:
    """
    Every path in ``file``, mapped to its object, or to its link if the link is
    soft or external.

    A group reached by several hard links is listed once with its contents.
    Walks with the low-level API of h5py, as the high-level API costs several
    times more per object, which adds up in files with thousands of objects.
    """
    root = h5py.h5o.open(file.id, b'/')
    layout: dict[str, _Node] = {'/': _read_object(root, '/')}
    objects = {h5py.h5o.get_info(root).addr: layout['/']}

    def walk(group: h5py.h5g.GroupID, prefix: str) -> None:
        for name in group:
            path = f'{prefix}/{name.decode()}'
            link = group.links.get_info(name)
            if link.type != h5py.h5l.TYPE_HARD:
                layout[path] = h5py.Group(group).get(name, getlink=True)
            elif (node := objects.get(link.u)) is not None:
                layout[path] = node
            else:
                oid = h5py.h5o.open(group, name)
                layout[path] = objects[link.u] = _read_object(oid, path)
                if isinstance(oid, h5py.h5g.GroupID):
                    walk(oid, path)

    walk(root, '')
    return layout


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
    # A link, or a path through a group that the layout lists under another path
    obj = run.file.get(path)
    return None if obj is None else _read_object(obj.id, path)


def _read(file: h5py.File, path: str) -> Any:
    """The value of the dataset at ``path``, as ``file[path][()]`` with less cost."""
    return h5py.Dataset(h5py.h5d.open(file.id, path.encode()))[()]


def _nx_class(node: _Node | None) -> str | None:
    return node.nx_class if isinstance(node, _Object) else None


def _parent_class(layout: dict[str, _Node], path: str) -> str | None:
    return _nx_class(layout[path.rsplit('/', 1)[0] or '/'])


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
    reference = first.layout
    entry = _entry(first.file).name
    per_run = {f'{entry}/{name}' for name in (*_PER_RUN_ENTRY_FIELDS, _MERGED_RUNS)} | {
        f'{path}/{summary}'
        for path, node in reference.items()
        if _nx_class(node) == 'NXlog'
        for summary in _LOG_SUMMARIES
    }

    @cache
    def may_differ(path: str) -> bool:
        return any(
            group in per_run for group in _self_and_ancestors(path)
        ) or rules.ignores(path)

    @cache
    def reference_value(path: str) -> Any:
        return _read(first.file, path)

    for other in others:
        where = f'{first.path.name} and {other.path.name}'
        layout = other.layout
        for path in sorted(reference.keys() - layout.keys()):
            if not may_differ(path) or _is_extendable(reference[path]):
                yield Issue('error', path, f'missing in {other.path.name}')
        for path in sorted(layout.keys() - reference.keys()):
            if not may_differ(path) or _is_extendable(layout[path]):
                yield Issue('error', path, f'missing in {first.path.name}')
        for path in sorted(reference.keys() & layout.keys()):
            a, b = reference[path], layout[path]
            if may_differ(path):
                # Only what appending needs: an extendable dataset in both.
                if _is_extendable(a) or _is_extendable(b):
                    yield from _compare(path, a, b, where=where, values=None)
            elif _canonical(a, path) != _canonical(b, path):
                yield Issue('error', path, f'hard links differ between {where}')
            elif _canonical(a, path) == path:
                yield from _compare(
                    path,
                    a,
                    b,
                    where=where,
                    values=lambda: (reference_value(path), _read(other.file, path)),  # noqa: B023
                )


def _compare(
    path: str,
    a: _Node,
    b: _Node,
    *,
    where: str,
    values: Callable[[], tuple[Any, Any]] | None,
) -> Iterator[Issue]:
    """
    The differences between ``a`` and ``b`` that prevent merging.

    ``values`` reads the values of the datasets ``a`` and ``b``. If it is None,
    neither values nor attributes are compared.
    """
    if type(a) is not type(b):
        yield Issue('error', path, f'kind of object differs between {where}')
    elif isinstance(a, h5py.SoftLink):
        if a.path != b.path:
            yield Issue('error', path, f'soft link targets differ between {where}')
    elif isinstance(a, h5py.ExternalLink):
        if (a.filename, a.path) != (b.filename, b.path):
            yield Issue('error', path, f'external link targets differ between {where}')
    else:
        if isinstance(a, _Dataset):
            yield from _compare_datasets(path, a, b, where=where, values=values)
        if values is not None:
            yield from _compare_attrs(path, a, b, where=where)


def _compare_datasets(
    path: str,
    a: _Dataset,
    b: _Dataset,
    *,
    where: str,
    values: Callable[[], tuple[Any, Any]] | None,
) -> Iterator[Issue]:
    if not _same_type(a.type, b.type):
        dtypes = [h5py.h5t.decode(t).dtype for t in (a.type, b.type)]
        yield Issue(
            'error', path, f'dtypes {dtypes[0]} and {dtypes[1]} of {where} differ'
        )
    elif a.extendable != b.extendable:
        yield Issue('error', path, f'only one of {where} has an unlimited dimension')
    elif a.extendable:
        if a.shape[1:] != b.shape[1:]:
            yield Issue('error', path, f'shapes {a.shape} and {b.shape} of {where}')
    elif a.shape != b.shape:
        yield Issue('error', path, f'shapes {a.shape} and {b.shape} of {where}')
    elif values is not None and not _equal(*values()):
        yield Issue('error', path, f'values differ between {where}')


def _same_type(a: bytes, b: bytes) -> bool:
    """Whether HDF5 deems the encoded types equal, which their encodings may not be."""
    return a == b or h5py.h5t.decode(a) == h5py.h5t.decode(b)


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
    """Refuse extendable datasets that the merge does not know how to append."""
    first = runs[0].layout
    for paths in _streams(first).values():
        for path in paths:
            name = path.rsplit('/', 1)[1]
            nx_class = _parent_class(first, path)
            if nx_class == 'NXlog' and name not in _LOG_STREAMS:
                yield Issue('error', path, 'unknown field of an NXlog')
            elif (
                name in _INDEX_NAMES
                and (nx_class, name) not in _INDEX_FIELDS
                and any(_length(run, path) for run in runs)
            ):
                yield Issue('error', path, f'cannot offset {name} in a {nx_class}')


def _check_pulses(runs: list[_Run]) -> Iterator[Issue]:
    """
    Refuse runs whose pulses overlap, as the merged file could count neutrons twice.

    Messages from Kafka arrive out of order, so the pulses of a run are not
    sorted. The earliest pulse of a run must be later than the latest pulse of
    the runs before. The same holds for the rows of histograms (``NXdata``).
    """
    for path, node in runs[0].layout.items():
        time_name = _COUNT_TIMES.get(_nx_class(node))
        if time_name is None or not _is_extendable(
            _resolve(runs[0], f'{path}/{time_name}')
        ):
            continue
        latest = None
        for run in runs:
            if (pulses := run.file.get(f'{path}/{time_name}')) is None:
                break  # reported by _check_layout
            times = pulses[()]
            if times.size == 0:
                continue
            if latest is not None and times.min() <= latest:
                yield Issue(
                    'error',
                    path,
                    f'{time_name} in {run.path.name} overlaps previous runs',
                )
                break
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
        if key is None or key in seen or any(_resolve(r, path) is None for r in runs):
            continue  # missing logs are reported by _check_layout
        seen.add(key)
        series = {
            time_name: _read_series(runs, path, time_name)
            for time_name in _LOG_SERIES
            if time_name in log
        }
        issues = [
            issue
            for time_name, fields in series.items()
            for issue in _check_log_series(
                runs, path, time_name, fields, rules.strip_padding, rows
            )
        ]
        yield from issues
        if any(issue.severity == 'error' for issue in issues) or 'value' not in log:
            continue
        if 'time' in series:
            values = [fields['value'] for fields in series['time']]
            valid = [run.valid for run in rows[path, 'time']]
        else:
            values = [run.file[f'{path}/value'] for run in runs]
            valid = [range(v.shape[0]) for v in values]
        units = [_unit(_resolve(run, f'{path}/value')) for run in runs]
        yield from _check_log_values(path, values, valid, units, rule)
    for rule in rules.rules:
        if id(rule) not in used:
            yield Issue('warning', ', '.join(rule.paths), 'rule matches no NXlog')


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

    @property
    def shifts_values(self) -> bool:
        return any(self.offsets) or any(clip is not None for clip in self.clips)

    def parts(self, sources: list[h5py.File]) -> list[h5py.Dataset]:
        """The dataset in each of ``sources``, the files of the runs."""
        return [source[self.paths[0]] for source in sources]


def _merged_streams(
    runs: list[_Run], rows: dict[tuple[str, str], list[_Rows]], strip_padding: bool
) -> Iterator[_Stream]:
    """
    The extendable datasets of the runs, with the rows each run contributes.

    ``rows`` holds the rows of the series of NXlogs that are known already, by
    path of the log and name of the time field. The others are added.
    """
    first = runs[0].layout
    for paths in _streams(first).values():
        # Of the paths of a hard-linked dataset, one in an NXlog says which rows
        # to keep.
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
        yield _Stream(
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
    for k, (part, keep, offset, clip) in enumerate(
        zip(stream.parts(sources), rows, stream.offsets, stream.clips, strict=True)
    ):
        if k == 0 and keep == range(part.shape[0]) and not offset and clip is None:
            start = len(keep)  # already in place
            continue
        for begin in range(keep.start, keep.stop, step):
            block = part[begin : min(begin + step, keep.stop)]
            if clip is not None and len(clip):
                block = np.clip(block, clip.start, clip.stop - 1)
            if offset:
                block += block.dtype.type(offset)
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
            first.copy(path, _parent(merged, path), name=path.rsplit('/', 1)[1])
        elif stream.shifts_values:
            first.copy(path, _parent(merged, path), name=path.rsplit('/', 1)[1])
            _write(merged[path], stream, sources)
        else:
            _copy_attrs(first[path], _create_virtual(merged, path, stream, sources))


def _parent(file: h5py.File, path: str) -> h5py.Group:
    return file[path.rsplit('/', 1)[0] or '/']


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
    merged: h5py.File,
    layout: dict[str, _Node],
    sources: list[h5py.File],
    streams: Sequence[_Stream],
) -> None:
    """
    Set the summaries of the NXlogs to those of the merged values.

    ``layout`` is that of the first source, which ``merged`` has as well. Reads
    the values of a stream from the files of the runs, as reading a virtual
    dataset of a merged file that is open for writing would open the runs for
    writing.
    """
    by_path = {path: stream for stream in streams for path in stream.paths}
    for path, node in layout.items():
        if _nx_class(node) != 'NXlog' or 'value' not in (log := merged[path]):
            continue
        if (stream := by_path.get(f'{path}/value')) is None:
            values = log['value'][()]
        else:
            values = np.concatenate(
                [
                    part[keep.start : keep.stop]
                    for part, keep in zip(
                        stream.parts(sources), stream.rows, strict=True
                    )
                ]
            )
        if values.size == 0 or values.dtype.kind not in 'biuf':
            continue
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

    A merged file from :meth:`MergePlan.open`, with ``output`` None, has no
    file name.
    """
    if 'file_name' in merged.attrs:
        if output is None:
            del merged.attrs['file_name']
        else:
            merged.attrs['file_name'] = str(output)
    if 'file_time' in merged.attrs:
        now = datetime.now(UTC).isoformat(timespec='milliseconds')
        merged.attrs['file_time'] = now.replace('+00:00', 'Z')
