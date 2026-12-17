# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023 Scipp contributors (https://github.com/scipp)
"""This module provides tools for running workflows in a streaming fashion."""

from abc import ABC, abstractmethod
from collections import ChainMap
from collections.abc import Callable, Iterable, Mapping
from copy import copy, deepcopy
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar

import networkx as nx
import sciline
import scipp as sc

if TYPE_CHECKING:
    import graphviz

T = TypeVar('T')


def maybe_hist(value: T) -> T:
    """
    Convert value to a histogram if it is not already a histogram.

    This is the default pre-processing used by accumulators.

    Parameters
    ----------
    value:
        Value to be converted to a histogram.

    Returns
    -------
    :
        Histogram.
    """
    if not isinstance(value, sc.Variable | sc.DataArray):
        return value
    return value if not value.is_binned else value.hist()


class Accumulator(ABC, Generic[T]):
    """
    Abstract base class for accumulators.

    Accumulators are used to accumulate values over multiple chunks.
    """

    def __init__(self, preprocess: Callable[[T], T] | None = maybe_hist) -> None:
        """
        Parameters
        ----------
        preprocess:
            Preprocessing function to be applied to pushed values prior to accumulation.
        """
        self._preprocess = preprocess

    def push(self, value: T) -> None:
        """
        Push a value to the accumulator.

        Parameters
        ----------
        value:
            Value to be pushed to the accumulator.
        """
        if self._preprocess is not None:
            value = self._preprocess(value)
        self._do_push(value)

    @abstractmethod
    def _do_push(self, value: T) -> None: ...

    @property
    def is_empty(self) -> bool:
        """
        Check if the accumulator is empty.

        Returns
        -------
        :
            True if the accumulator is empty, False otherwise.
        """
        return False

    @property
    def value(self) -> T:
        """
        Get the accumulated value.

        Returns
        -------
        :
            Accumulated value.

        Raises
        ------
        ValueError
            If the accumulator is empty.
        """
        if self.is_empty:
            raise ValueError("Cannot get value from empty accumulator")
        return self._get_value()

    @abstractmethod
    def _get_value(self) -> T:
        """Return the accumulated value, assuming it exists."""

    @abstractmethod
    def clear(self) -> None:
        """
        Clear the accumulator, resetting it to its initial state.
        """

    def on_finalize(self) -> None:
        """
        Called after finalize retrieves value.

        Override this method to perform custom cleanup after each finalize cycle.
        The default implementation does nothing.
        """


class EternalAccumulator(Accumulator[T]):
    """
    Simple accumulator that adds pushed values immediately.

    Does not support event data.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._value: T | None = None

    @property
    def is_empty(self) -> bool:
        return self._value is None

    def _get_value(self) -> T:
        return deepcopy(self._value)

    def _do_push(self, value: T) -> None:
        if self._value is None:
            self._value = deepcopy(value)
        else:
            self._value += value

    def clear(self) -> None:
        """Clear the accumulated value."""
        self._value = None


class MeanAccumulator(EternalAccumulator[T]):
    """
    Accumulator that computes the mean of pushed values.

    Does not support event data.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._count = 0

    def _do_push(self, value: T) -> None:
        super()._do_push(value)
        self._count += 1

    def _get_value(self) -> T:
        return super()._get_value() / self._count

    def clear(self) -> None:
        """Clear the accumulated value and count."""
        super().clear()
        self._count = 0


class RollingAccumulator(Accumulator[T]):
    """
    Accumulator that adds pushed values to a rolling window.

    Does not support event data.
    """

    def __init__(self, window: int = 10, **kwargs: Any) -> None:
        """
        Parameters
        ----------
        window:
            Size of the rolling window.
        """
        super().__init__(**kwargs)
        self._window = window
        self._values: list[T] = []

    @property
    def is_empty(self) -> bool:
        return len(self._values) == 0

    def _get_value(self) -> T:
        # Naive and potentially slow implementation if values and/or window are large!
        return sc.reduce(self._values).sum()

    def _do_push(self, value: T) -> None:
        self._values.append(value)
        if len(self._values) > self._window:
            self._values.pop(0)

    def clear(self) -> None:
        """Clear the accumulated values."""
        self._values = []


class MinAccumulator(Accumulator):
    """Keeps the minimum value seen so far.

    Only supports scalar values.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._cur_min: sc.Variable | None = None

    def _do_push(self, value: sc.Variable) -> None:
        if self._cur_min is None:
            self._cur_min = value
        else:
            self._cur_min = min(self._cur_min, value)

    @property
    def is_empty(self) -> bool:
        """Check if the accumulator has collected a minimum value."""
        return self._cur_min is None

    def _get_value(self) -> Any:
        return self._cur_min

    def clear(self) -> None:
        """Clear the accumulated minimum value."""
        self._cur_min = None


class MaxAccumulator(Accumulator):
    """Keeps the maximum value seen so far.

    Only supports scalar values.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._cur_max: sc.Variable | None = None

    @property
    def is_empty(self) -> bool:
        """Check if the accumulator has collected a maximum value."""
        return self._cur_max is None

    def _do_push(self, value: sc.Variable) -> None:
        if self._cur_max is None:
            self._cur_max = value
        else:
            self._cur_max = max(self._cur_max, value)

    def _get_value(self) -> sc.Variable | None:
        return self._cur_max

    def clear(self) -> None:
        """Clear the accumulated maximum value."""
        self._cur_max = None


class StreamProcessor:
    """
    Wrap a base workflow for streaming processing of chunks.

    Note that this class can not determine if the workflow is valid for streamed
    processing based on the input keys. In particular, it is the responsibility of the
    user to ensure that the workflow is "linear" with respect to the dynamic keys up to
    the accumulation keys.

    Similarly, the stream processor cannot determine from the workflow structure whether
    context updates are compatible with the accumulated data. Accumulators are not
    cleared automatically. This is best illustrated with an example:

    - If the context is the detector rotation angle, and we accumulate I(Q) (or a
      prerequisite of I(Q)), then updating the detector angle context is compatible with
      previous data, assuming Q for each new chunk is computed based on the angle.
    - If the context is the sample temperature, and we accumulate I(Q), then updating
      the temperature context is not compatible with previous data. Accumulating I(Q, T)
      could be compatible in this case.

    Since the correctness cannot be determined from the workflow structure, we recommend
    implementing processing steps in a way to catch such problems. For example, adding
    the temperature as a coordinate to the I(Q) data array should allow for
    automatically raising in the accumulator if the temperature changes.

    The workflow is split into :py:class:`sciline.Stage` objects, built together so
    that everything depending on neither context nor chunks is computed once, at
    construction:

    - Context stages compute, from the context keys, what the other stages read that
      depends on the context. There is one per group of values that depend on the
      same context keys, so that updating a context key recomputes only what depends
      on it. Their results are held until the next change.
    - One chunk stage per group of accumulators that depend on the same dynamic keys.
      It runs for each chunk with these keys, and its results are pushed to the
      accumulators.
    - The finalize stage computes the targets from the accumulated values.

    Targets that are accumulation keys, or that depend on the context only, are taken
    from the accumulators and from the results of the context stages.

    The results of the context stages are held and passed by reference to the chunk
    and finalize stages, and may be returned as targets. Providers must therefore not
    modify their inputs in place.
    """

    def __init__(
        self,
        base_workflow: sciline.Pipeline,
        *,
        dynamic_keys: tuple[sciline.typing.Key, ...],
        context_keys: tuple[sciline.typing.Key, ...] = (),
        target_keys: tuple[sciline.typing.Key, ...],
        accumulators: dict[sciline.typing.Key, Accumulator | Callable[..., Accumulator]]
        | tuple[sciline.typing.Key, ...],
        allow_bypass: bool = False,
        scheduler: sciline.scheduler.Scheduler | None = None,
    ) -> None:
        """
        Create a stream processor.

        Parameters
        ----------
        base_workflow:
            Workflow to be used for processing chunks.
        dynamic_keys:
            Keys that are expected to be updated with each chunk. These keys cannot
            depend on each other or on context_keys.
        context_keys:
            Keys that define context for processing chunks and may change occasionally.
            These keys cannot overlap with dynamic_keys or depend on each other or on
            dynamic_keys.
        target_keys:
            Keys to be computed and returned.
        accumulators:
            Keys at which to accumulate values and their accumulators. If a tuple is
            passed, :py:class:`EternalAccumulator` is used for all keys. Otherwise, a
            dict mapping keys to accumulator instances can be passed. If a dict value is
            a callable, base_workflow.bind_and_call(value) is used to make an instance.
        allow_bypass:
            If True, allow bypassing accumulators for keys that are not in the
            accumulators dict. This is useful for dynamic keys that are not "terminated"
            in any accumulator. USE WITH CARE! This will lead to incorrect results
            unless the values for these keys are valid for all chunks comprised in the
            final accumulators at the point where :py:meth:`finalize` is called.
        scheduler:
            Scheduler of the stages, see :py:class:`sciline.Stage`. If not given,
            sciline's default.

        Raises
        ------
        ValueError
            If the dynamic and context keys overlap or depend on each other, if
            a target depends on a dynamic key other than through an accumulator and
            ``allow_bypass`` is False, or if an accumulator that the targets need
            depends on another accumulator or on no dynamic key.
        """
        # Tuples, not sets, so that stage inputs and messages have a stable order.
        self._dynamic_keys = tuple(dict.fromkeys(dynamic_keys))
        self._context_keys = tuple(dict.fromkeys(context_keys))
        self._target_keys = target_keys
        _validate_streaming_keys(base_workflow, self._dynamic_keys, self._context_keys)
        (
            self._context_stages,
            self._chunk_stages,
            self._finalize_stage,
        ) = _prepare_stages(
            base_workflow,
            dynamic_keys=self._dynamic_keys,
            context_keys=self._context_keys,
            target_keys=target_keys,
            accumulator_keys=tuple(accumulators),
            allow_bypass=allow_bypass,
            scheduler=scheduler,
        )
        self._accumulators = _make_accumulators(
            base_workflow,
            accumulators,
            {
                *(k for stage in self._chunk_stages for k in stage.outputs),
                *self._finalize_stage.inputs,
            },
        )
        self._bypassed_keys = set(self._dynamic_keys).intersection(
            self._finalize_stage.inputs
        )
        # Values kept between calls: the context, what the context stages computed from
        # it, and the latest chunk of each bypassed dynamic key.
        # copy() must copy every attribute that changes after construction.
        self._held: dict[sciline.typing.Key, Any] = {}

    def copy(self) -> 'StreamProcessor':
        """
        Return a processor with the same stages and its own accumulators and context.

        The copy starts from the accumulated values and the context of this processor,
        and later calls on either one do not affect the other. The stages are shared,
        so the values computed at construction are neither recomputed nor copied.
        Values of the context are shared by reference. The accumulators are copied
        with :py:func:`copy.deepcopy`, so they must support it.

        Returns
        -------
        :
            The copy.
        """
        other = copy(self)
        other._accumulators = deepcopy(self._accumulators)
        other._held = dict(self._held)
        return other

    def set_context(self, context: dict[sciline.typing.Key, Any]) -> None:
        """
        Set the context for processing chunks.

        Context keys not given keep their value. Only what is derived from the given
        keys is recomputed. If computing a derived value raises, the context is left
        unchanged.

        Setting only some of the context keys does not raise. What depends on keys
        not set yet is not computed, and :py:meth:`accumulate` or :py:meth:`finalize`
        raise if they need it, naming the context keys not set.

        Parameters
        ----------
        context:
            Context to be set.
        """
        for key in context:
            if key not in self._context_keys:
                raise ValueError(f"Key '{key}' is not a context key")
        # A stage runs if it reads an updated key or a value recomputed by an earlier
        # stage; the stages are ordered so that those come first. A stage reading a
        # context key not set yet, or the result of a stage skipped for that reason,
        # is skipped.
        updated = dict(context)
        values = ChainMap(updated, self._held)
        for stage in self._context_stages:
            if updated.keys().isdisjoint(stage.inputs) or not all(
                key in values for key in stage.inputs
            ):
                continue
            updated.update(stage.run(self._values_for(stage.inputs, values)))
        self._held.update(updated)

    def add_chunk(
        self, chunks: dict[sciline.typing.Key, Any]
    ) -> dict[sciline.typing.Key, Any]:
        """
        Legacy interface for accumulating values from chunks and finalizing the result.

        It is recommended to use :py:meth:`accumulate` and :py:meth:`finalize` instead.

        Parameters
        ----------
        chunks:
            Chunks to be processed.

        Returns
        -------
        :
            Finalized result.
        """
        self.accumulate(chunks)
        return self.finalize()

    def accumulate(self, chunks: dict[sciline.typing.Key, Any]) -> None:
        """
        Accumulate values from chunks without finalizing the result.

        Parameters
        ----------
        chunks:
            Chunks to be processed.

        Raises
        ------
        ValueError
            If non-dynamic keys are provided in chunks.
            If accumulator computation requires dynamic keys not provided in chunks.
        """
        non_dynamic = set(chunks).difference(self._dynamic_keys)
        if non_dynamic:
            raise ValueError(
                f"Can only update dynamic keys. Got non-dynamic keys: {non_dynamic}"
            )

        stages = []
        for stage in self._chunk_stages:
            needed = set(self._dynamic_keys).intersection(stage.inputs)
            if needed.isdisjoint(chunks):
                continue
            if not needed.issubset(chunks):
                raise ValueError(
                    f"Accumulators {stage.outputs} require dynamic keys "
                    f"{needed - chunks.keys()} not provided in the current chunk."
                )
            stages.append(stage)

        values = ChainMap(chunks, self._held)
        results = [
            stage.run(self._values_for(stage.inputs, values)) for stage in stages
        ]
        for result in results:
            for key, value in result.items():
                self._accumulators[key].push(value)
        # Only what finalize() reads directly outlives the call. Stored only once all
        # stages ran, so that it is not paired with accumulations lacking this chunk.
        self._held.update({k: v for k, v in chunks.items() if k in self._bypassed_keys})

    def finalize(self) -> dict[sciline.typing.Key, Any]:
        """
        Get the final result by computing the target keys based on accumulated values.

        Returns
        -------
        :
            Finalized result.
        """
        stage = self._finalize_stage
        accumulated = {key: acc.value for key, acc in self._accumulators.items()}
        values = ChainMap(accumulated, self._held)
        computed = stage.run(self._values_for(stage.inputs, values))
        result = self._values_for(self._target_keys, values.new_child(computed))
        for accumulator in self._accumulators.values():
            accumulator.on_finalize()
        return result

    def clear(self) -> None:
        """
        Clear all accumulators, resetting them to their initial state.

        This is useful for restarting a streaming computation without
        creating a new StreamProcessor instance.
        """
        for accumulator in self._accumulators.values():
            accumulator.clear()

    def _values_for(
        self,
        keys: Iterable[sciline.typing.Key],
        values: Mapping[sciline.typing.Key, Any],
    ) -> dict[sciline.typing.Key, Any]:
        if missing := [key for key in keys if key not in values]:
            # A missing dynamic key is a chunk not received yet, not unset context.
            unset = [k for k in self._context_keys if k not in self._held]
            from_context = any(k not in self._dynamic_keys for k in missing)
            hint = (
                f' Context keys {unset} have not been set.'
                if unset and from_context
                else ''
            )
            raise ValueError(f'No value for {missing}.{hint}')
        return {key: values[key] for key in keys}

    def visualize(
        self,
        compact: bool = False,
        mode: Literal['data', 'task', 'both'] = 'data',
        cluster_generics: bool = True,
        cluster_color: str | None = '#f0f0ff',
        show_legend: bool = True,
        show_static_dependencies: bool = True,
        **kwargs: Any,
    ) -> 'graphviz.Digraph':
        """
        Visualize the workflow, styling nodes by when they are computed.

        - Static nodes (gray): computed once, at construction.
        - Static cached nodes (gray, thick border): static values that are kept.
        - Context keys (blue, thick border): input entry points for context.
        - Context-dependent nodes (light blue): computed when the context changes.
        - Dynamic keys (green, thick border): input entry points for chunks.
        - Dynamic nodes (light green): computed for each chunk.
        - Accumulator keys (orange cylinder): aggregation points.
        - Finalize nodes (plum): computed from accumulators during finalize.
        - Target keys (double border): final outputs.

        Parameters
        ----------
        compact:
            If True, parameter-table-dependent branches are collapsed.
        mode:
            'data' shows only data nodes, 'task' shows task nodes, 'both' shows all.
        cluster_generics:
            If True, generic products are grouped into clusters.
        cluster_color:
            Background color of clusters. If None, clusters are dotted.
        show_legend:
            If True, add a legend explaining the node styles.
        show_static_dependencies:
            If True (default), show all static nodes including dependencies of cached
            nodes. If False, hide the ancestors of cached nodes to simplify the graph.
        **kwargs:
            Additional arguments passed to graphviz.Digraph.

        Returns
        -------
        :
            A graphviz.Digraph with styled nodes.
        """
        from sciline.visualize import (
            CACHED_STYLE,
            INPUT_STYLE,
            ONCE_STYLE,
            OUTPUT_STYLE,
            PER_CALL_STYLE,
        )

        stages = (*self._context_stages, *self._chunk_stages, self._finalize_stage)
        cached = {k for s in stages for k in s.cached}
        # Where a key is in several groups, later groups take precedence.
        groups = {
            'Static': (
                ONCE_STYLE,
                {k for s in stages for k in s.keys if k not in s.per_call} - cached,
            ),
            'Static (cached)': (CACHED_STYLE, cached),
            'Context-dependent': (
                {'style': 'filled', 'fillcolor': '#d4e8f4'},
                _computed_per_call(*self._context_stages),
            ),
            'Context key (input)': (
                {**INPUT_STYLE, 'fillcolor': '#87CEEB'},
                self._context_keys,
            ),
            'Dynamic (per chunk)': (
                PER_CALL_STYLE,
                _computed_per_call(*self._chunk_stages),
            ),
            'Dynamic key (input)': (INPUT_STYLE, self._dynamic_keys),
            'Accumulator': (
                {'style': 'filled', 'fillcolor': '#FFB347', 'shape': 'cylinder'},
                self._accumulators,
            ),
            'Finalize (from accum.)': (
                {'style': 'filled', 'fillcolor': '#DDA0DD'},
                _computed_per_call(self._finalize_stage),
            ),
            'Target (output)': (OUTPUT_STYLE, self._target_keys),
        }
        return sciline.visualize_stages(
            *stages,
            groups=groups,
            show_legend=show_legend,
            show_cached_ancestors=show_static_dependencies,
            compact=compact,
            mode=mode,
            cluster_generics=cluster_generics,
            cluster_color=cluster_color,
            **kwargs,
        )


def _validate_streaming_keys(
    base_workflow: sciline.Pipeline,
    dynamic_keys: tuple[sciline.typing.Key, ...],
    context_keys: tuple[sciline.typing.Key, ...],
) -> None:
    """Raise unless dynamic and context keys are disjoint and mutually independent."""
    if overlap := set(dynamic_keys).intersection(context_keys):
        raise ValueError(f"Keys cannot be both dynamic and context: {overlap}")
    graph = base_workflow.underlying_graph
    special_keys = {*dynamic_keys, *context_keys}
    for key in special_keys:
        if key not in graph:
            continue
        if special_ancestors := nx.ancestors(graph, key) & special_keys:
            downstream = 'Dynamic' if key in dynamic_keys else 'Context'
            raise ValueError(
                f"{downstream} key '{key}' depends on other dynamic/context keys: "
                f"{special_ancestors}. This is not supported."
            )


def _prepare_stages(
    workflow: sciline.Pipeline,
    *,
    dynamic_keys: tuple[sciline.typing.Key, ...],
    context_keys: tuple[sciline.typing.Key, ...],
    target_keys: tuple[sciline.typing.Key, ...],
    accumulator_keys: tuple[sciline.typing.Key, ...],
    allow_bypass: bool,
    scheduler: sciline.scheduler.Scheduler | None,
) -> tuple[tuple[sciline.Stage, ...], tuple[sciline.Stage, ...], sciline.Stage]:
    """
    Build the context stages, the chunk stages, and the finalize stage.

    The chunk and finalize stages are first built on their own, cut only at the
    dynamic and accumulation keys, to find what they cache that depends on the
    context: this is what the context stages compute. These stages are only
    inspected, so nothing is computed until all stages are built together.
    """
    special_keys = {*dynamic_keys, *context_keys}
    finalize_outputs = tuple(
        k for k in target_keys if k not in accumulator_keys and k not in special_keys
    )
    finalize_probe = sciline.Stage(
        workflow, outputs=finalize_outputs, inputs=(*accumulator_keys, *dynamic_keys)
    )
    if bypassed := [k for k in dynamic_keys if k in finalize_probe.inputs]:
        if not allow_bypass:
            raise ValueError(
                f"Targets depend on dynamic keys {bypassed} other than through an "
                "accumulator. Pass allow_bypass=True to compute them from the "
                "latest chunk."
            )

    # Accumulators reading the same dynamic keys share a chunk stage.
    chunk_groups: dict[frozenset[sciline.typing.Key], list[sciline.typing.Key]] = {}
    for key in accumulator_keys:
        if key not in finalize_probe.inputs and key not in target_keys:
            continue
        others = tuple(k for k in accumulator_keys if k != key)
        probe = sciline.Stage(workflow, outputs=(key,), inputs=(*dynamic_keys, *others))
        # Whether such an accumulator would be computed from the chunk or from what
        # the other one accumulated is ambiguous, so it is not supported.
        if inner := [k for k in probe.inputs if k in others]:
            raise ValueError(
                f"Accumulator {key} depends on accumulators {inner}. "
                "This is not supported."
            )
        if not probe.inputs:
            raise ValueError(
                f"Accumulator {key} depends on no dynamic key, so it would never "
                "receive a value."
            )
        chunk_groups.setdefault(frozenset(probe.inputs), []).append(key)
    chunk_probes = [
        sciline.Stage(workflow, outputs=keys, inputs=dynamic)
        for dynamic, keys in chunk_groups.items()
    ]

    cached = tuple(
        dict.fromkeys(k for p in (*chunk_probes, finalize_probe) for k in p.cached)
    )
    derived = sciline.Stage(workflow, outputs=cached, inputs=context_keys)
    # Context keys that the stages read directly come from the held context, so the
    # context stages only compute what is derived from them.
    forwarded = tuple(k for k in derived.per_call_outputs if k not in context_keys)
    # Values depending on the same context keys share a context stage. A stage that
    # reads the result of another depends on a strict superset of its context keys,
    # so ordering by the number of context keys runs every stage after those it reads.
    by_context: dict[frozenset[sciline.typing.Key], list[sciline.typing.Key]] = {}
    for key in forwarded:
        reads = sciline.Stage(workflow, outputs=(key,), inputs=context_keys).inputs
        by_context.setdefault(frozenset(reads), []).append(key)
    context_groups = [by_context[k] for k in sorted(by_context, key=len)]
    *stages, finalize_stage = sciline.prepare_stages(
        workflow,
        inputs=dict.fromkeys(
            (*context_keys, *forwarded, *dynamic_keys, *finalize_probe.inputs)
        ),
        outputs=[
            *context_groups,
            *chunk_groups.values(),
            tuple(k for k in finalize_outputs if k not in forwarded),
        ],
        scheduler=scheduler,
    )
    n_context = len(context_groups)
    return tuple(stages[:n_context]), tuple(stages[n_context:]), finalize_stage


def _make_accumulators(
    base_workflow: sciline.Pipeline,
    accumulators: dict[sciline.typing.Key, Accumulator | Callable[..., Accumulator]]
    | tuple[sciline.typing.Key, ...],
    used: set[sciline.typing.Key],
) -> dict[sciline.typing.Key, Accumulator]:
    """
    Instantiate the accumulators that the stages use.

    Accumulators that the stages do not use are dropped. Callables are
    bound and called on the workflow, which allows for initializing an accumulator
    with arguments that depend on the workflow, such as bin edges, which would
    otherwise be hard to obtain.
    """
    if not isinstance(accumulators, dict):
        accumulators = {key: EternalAccumulator() for key in accumulators}
    return {
        key: value
        if isinstance(value, Accumulator)
        else base_workflow.bind_and_call(value)
        for key, value in accumulators.items()
        if key in used
    }


def _computed_per_call(*stages: sciline.Stage) -> set[sciline.typing.Key]:
    """Keys that the stages compute on each call, excluding their inputs."""
    return {k for s in stages for k in s.per_call if k not in s.inputs}
