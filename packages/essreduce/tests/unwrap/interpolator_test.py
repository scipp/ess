# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)

import re
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import numba
import numpy as np
import pytest

from ess.reduce.unwrap import FrameUnwrapBackend, to_wavelength
from ess.reduce.unwrap.interpolator_numba import (
    Interpolator as InterpolatorNumba,
)
from ess.reduce.unwrap.interpolator_scipy import (
    Interpolator as InterpolatorScipy,
)


def _f(x, y):
    """
    Function to interpolate, copied from Scipy docs. See
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RegularGridInterpolator.html
    """

    return 2 * x**3 + 3 * y**2


def _make_interpolators():
    time_edges = np.linspace(0, 71, 101)
    distance_edges = np.linspace(40, 70, 201)
    time_g, distance_g = np.meshgrid(
        time_edges, distance_edges, indexing='ij', sparse=True
    )
    values = _f(time_g, distance_g).T

    numba_interp = InterpolatorNumba(
        time_edges=time_edges, distance_edges=distance_edges, values=values
    )

    scipy_interp = InterpolatorScipy(
        time_edges=time_edges, distance_edges=distance_edges, values=values
    )
    return numba_interp, scipy_interp


@pytest.fixture(autouse=True)
def _clean_check_numba_cached_value() -> None:
    # Tests that monkey-patch `_check_numba()` with a self-contained
    # mock are alright, but those that instead monkey-patch `numpa` will
    # result in `_check_numba()` caching the wrong result, so we clean
    # that up here.
    try:
        yield
    finally:
        to_wavelength._check_numba.cache_clear()  # type: ignore[attr-defined]


@pytest.fixture
def _mock_check_numba_with_call_records() -> Callable[
    [bool], Callable[[], tuple[bool, str]]
]:
    def _mock_check_numba(success: bool) -> Callable[[], tuple[bool, str]]:
        def _inner() -> tuple[bool, str]:
            _inner.calls += 1  # type: ignore[attr-defined]
            return success, ('success' if success else 'failure')

        _inner.calls = 0  # type: ignore[attr-defined]
        return _inner

    return _mock_check_numba


def test_numba_and_scipy_interpolators_yield_same_results():
    numba_interp, scipy_interp = _make_interpolators()

    rng = np.random.default_rng(seed=42)
    npoints = 1000
    times = rng.uniform(0, 71, npoints)
    distances = rng.uniform(40, 70, npoints)

    numba_result = numba_interp(times, distances)
    scipy_result = scipy_interp(times, distances)

    # Do not use equal_nan because there should be no NaNs here
    assert np.allclose(numba_result, scipy_result)


def test_numba_and_scipy_interpolators_yield_same_results_with_pulse_offset():
    numba_interp, scipy_interp = _make_interpolators()

    rng = np.random.default_rng(seed=42)
    npoints = 1000
    times = rng.uniform(0, 71, npoints)
    distances = rng.uniform(40, 70, npoints)
    offsets = rng.uniform(0, 2, npoints)
    period = 1.0

    numba_result = numba_interp(times, distances, period, offsets)
    scipy_result = scipy_interp(times, distances, period, offsets)

    assert np.allclose(numba_result, scipy_result, equal_nan=True)


def test_numba_and_scipy_interpolators_yield_same_results_with_out_of_bounds():
    numba_interp, scipy_interp = _make_interpolators()

    rng = np.random.default_rng(seed=42)
    npoints = 1000
    times = rng.uniform(-1, 72, npoints)
    distances = rng.uniform(39, 71, npoints)

    numba_result = numba_interp(times, distances)
    scipy_result = scipy_interp(times, distances)

    assert np.allclose(numba_result, scipy_result, equal_nan=True)


def test_numba_and_scipy_interpolators_yield_same_results_with_values_on_edges():
    numba_interp, scipy_interp = _make_interpolators()

    rng = np.random.default_rng(seed=42)
    npoints = 2

    times = np.array([0.0, 71.0])
    distances = rng.uniform(39, 71, npoints)
    numba_result = numba_interp(times, distances)
    scipy_result = scipy_interp(times, distances)
    assert np.allclose(numba_result, scipy_result, equal_nan=True)

    times = rng.uniform(0, 71, npoints)
    distances = np.array([40.0, 70.0])
    numba_result = numba_interp(times, distances)
    scipy_result = scipy_interp(times, distances)
    assert np.allclose(numba_result, scipy_result, equal_nan=True)


@pytest.mark.parametrize(
    'env',
    [
        pytest.param('scipy', id='env-scipy'),
        pytest.param('numba', id='env-numba'),
        pytest.param(None, id='env-none'),
    ],
)
@pytest.mark.parametrize(
    ('choice', 'ExpectedInterpolator', 'calls'),
    [
        pytest.param(FrameUnwrapBackend.scipy, InterpolatorScipy, 0, id='pass-scipy'),
        pytest.param(FrameUnwrapBackend.numba, InterpolatorNumba, 1, id='pass-numpy'),
    ],
)
def test_explicit_backend_choice_respected(
    monkeypatch: pytest.MonkeyPatch,
    _mock_check_numba_with_call_records: Callable[  # noqa: PT019
        [bool], Callable[[], tuple[bool, str]]
    ],
    choice: FrameUnwrapBackend,
    ExpectedInterpolator: type[Any],
    calls: int,
    env: str | None,
) -> None:
    # Check with and without envvar coercion (doesn't work on `.scipy`
    # and `.numba`)
    if env is not None:
        monkeypatch.setenv('SCIPP_UNWRAP_BACKEND', env)
    else:
        monkeypatch.delenv('SCIPP_UNWRAP_BACKEND', raising=False)

    # Track calls on `_check_numba()` (should not be called when we
    # explicitly request `.scipy`)
    check_numba = _mock_check_numba_with_call_records(True)
    monkeypatch.setattr(to_wavelength, '_check_numba', check_numba)

    impl = to_wavelength._get_interpolator_class(choice)
    assert impl is ExpectedInterpolator
    assert check_numba.calls == calls  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ('env', 'Outcome', 'calls'),
    [
        ('numba', InterpolatorNumba, 1),
        ('scipy', InterpolatorScipy, 0),
        # Case-insensitive
        ('NUMBA', InterpolatorNumba, 1),
        ('SCIPY', InterpolatorScipy, 0),
        # Error cases
        ('foo', ValueError, 0),
    ],
)
def test_default_backend_allows_environment_override(
    monkeypatch: pytest.MonkeyPatch,
    _mock_check_numba_with_call_records: Callable[  # noqa: PT019
        [bool], Callable[[], tuple[bool, str]]
    ],
    env: str,
    Outcome: type[Exception] | type[Any],
    calls: int,
) -> None:
    check_numba = _mock_check_numba_with_call_records(True)
    monkeypatch.setattr(to_wavelength, '_check_numba', check_numba)
    if env is not None:
        monkeypatch.setenv('SCIPP_UNWRAP_BACKEND', env)
    else:
        monkeypatch.delenv('SCIPP_UNWRAP_BACKEND', raising=False)

    if issubclass(Outcome, Exception):
        with pytest.raises(Outcome):
            to_wavelength._get_interpolator_class(FrameUnwrapBackend.default)
        return
    else:
        impl = to_wavelength._get_interpolator_class(FrameUnwrapBackend.default)
        assert impl is Outcome
        assert check_numba.calls == calls  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ('possible', 'ExpectedInterpolator', 'calls'),
    [
        pytest.param(
            True,
            InterpolatorNumba,
            # One call to resolve the default, the other to verify the
            # choice of `.numba` is valid
            2,
            id='numba-where-possible',
        ),
        pytest.param(False, InterpolatorScipy, 1, id='scipy-where-not'),
    ],
)
def test_default_backend_heuristic(
    monkeypatch: pytest.MonkeyPatch,
    _mock_check_numba_with_call_records: Callable[  # noqa: PT019
        [bool], Callable[[], tuple[bool, str]]
    ],
    possible: bool,
    ExpectedInterpolator: type[Any],
    calls: int,
) -> None:
    check_numba = _mock_check_numba_with_call_records(possible)
    monkeypatch.setattr(to_wavelength, '_check_numba', check_numba)
    # Make sure the we're not coerced by the environment
    monkeypatch.delenv('SCIPP_UNWRAP_BACKEND', raising=False)

    impl = to_wavelength._get_interpolator_class(FrameUnwrapBackend.default)

    assert impl is ExpectedInterpolator
    assert check_numba.calls == calls  # type: ignore[attr-defined]


def test_numba_backend_fails_without_threadsafe_backend(monkeypatch):
    error = ValueError('No threading layer could be loaded.')

    def unavailable_backend():
        raise error

    monkeypatch.setattr(numba, 'get_num_threads', unavailable_backend)

    with pytest.raises(RuntimeError, match=re.escape(repr(error))):
        to_wavelength._get_interpolator_class(FrameUnwrapBackend.numba)


def test_numba_backend_fails_without_numba():
    with (
        patch.dict('sys.modules', {'numba': None}),
        pytest.raises(RuntimeError, match="Numba is unavailable"),
    ):
        to_wavelength._get_interpolator_class(FrameUnwrapBackend.numba)


def test_numba_backend_fails_for_workqueue(monkeypatch):
    monkeypatch.setattr(numba, 'get_num_threads', lambda: 1)
    monkeypatch.setattr(numba, 'threading_layer', lambda: 'workqueue')

    with pytest.raises(RuntimeError, match="thread-safe threading layer"):
        to_wavelength._get_interpolator_class(FrameUnwrapBackend.numba)
