# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
from collections.abc import Callable

import numpy as np
import pytest
import scipp as sc
import scipp.testing
from ess.loki import straw_calibration as cal

ACTIVE_HALF_LENGTH = 467.0  # mm
PEAK_WIDTH = 6.0  # mm
SLITS = sc.arange('slit', -450.0, 451.0, 100.0, unit='mm')
# Nominal pixel positions decrease with the pixel index, as in LoKI files.
PIXELS = sc.linspace('pixel', 499.0, -499.0, num=512, unit='mm')


def response(scale: float, offset: float, cubic: float) -> Callable:
    """Nominal position as a function of the true position along a straw (in mm)."""

    def f(true: np.ndarray) -> np.ndarray:
        return offset + scale * true + cubic * true**3 / ACTIVE_HALF_LENGTH**2

    return f


def straw_counts(
    rng: np.random.Generator,
    slit_images: np.ndarray,
    to_nominal: Callable,
    peak_width: float = PEAK_WIDTH,
) -> np.ndarray:
    """Counts per pixel for slit images on a flat background."""
    background = rng.uniform(-ACTIVE_HALF_LENGTH, ACTIVE_HALF_LENGTH, 400_000)
    peaks = rng.normal(np.repeat(slit_images, 20_000), peak_width)
    true = np.concatenate([background, peaks])
    true = true[np.abs(true) < ACTIVE_HALF_LENGTH]
    pitch = abs((PIXELS[1] - PIXELS[0]).value)
    edges = np.r_[PIXELS.values[::-1] - pitch / 2, PIXELS.values[0] + pitch / 2]
    return np.histogram(to_nominal(true), bins=edges)[0][::-1]


def make_counts(straws: list[list[np.ndarray]]) -> sc.DataArray:
    return sc.DataArray(
        sc.array(dims=['tube', 'straw', 'pixel'], values=straws, unit='counts'),
        coords={'pixel': PIXELS},
    )


def pixel_index(nominal: float) -> int:
    return int(np.argmin(np.abs(PIXELS.values - nominal)))


RESPONSES = [
    response(0.9, 5.0, 0.0),
    response(1.0, -20.0, -0.02),
    response(0.85, 25.0, 0.01),
]


@pytest.fixture(scope='module')
def unmagnified() -> tuple[sc.DataArray, sc.DataArray]:
    rng = np.random.default_rng(1234)
    counts = make_counts([[straw_counts(rng, SLITS.values, r) for r in RESPONSES]])
    return counts, cal.find_slit_peaks(counts, SLITS)


def test_projected_slit_positions_without_distance_returns_slits() -> None:
    result = cal.projected_slit_positions(
        SLITS,
        source_to_mask=sc.scalar(1.0, unit='m'),
        mask_to_straw=sc.scalar(0.0, unit='mm'),
    )
    sc.testing.assert_allclose(result, SLITS)


def test_projected_slit_positions_magnifies_about_source() -> None:
    result = cal.projected_slit_positions(
        SLITS,
        source_to_mask=sc.scalar(0.4, unit='m'),
        mask_to_straw=sc.array(dims=['straw'], values=[0.0, 40.0], unit='mm'),
        source_offset=sc.scalar(50.0, unit='mm'),
    )
    assert result.dims == ('straw', 'slit')
    sc.testing.assert_allclose(result['straw', 0], SLITS)
    sc.testing.assert_allclose(
        result['straw', 1],
        sc.scalar(50.0, unit='mm') + (SLITS - 50.0 * SLITS.unit) * 1.1,
    )


def test_find_slit_peaks_finds_all_peaks(
    unmagnified: tuple[sc.DataArray, sc.DataArray],
) -> None:
    _, peaks = unmagnified
    assert peaks.dims == ('tube', 'straw', 'slit')
    assert not peaks.masks['not_found'].values.any()
    for straw, r in enumerate(RESPONSES):
        np.testing.assert_allclose(
            peaks['tube', 0]['straw', straw].values, r(SLITS.values), atol=0.5
        )
    sc.testing.assert_identical(
        peaks.coords['expected'],
        SLITS.broadcast(sizes={'tube': 1, 'straw': 3, 'slit': 10}),
    )


def test_find_slit_peaks_reports_active_region_and_sigma(
    unmagnified: tuple[sc.DataArray, sc.DataArray],
) -> None:
    _, peaks = unmagnified
    for straw, r in enumerate(RESPONSES):
        p = peaks['tube', 0]['straw', straw]
        assert abs(p.coords['active_begin'].value - r(-ACTIVE_HALF_LENGTH)) < 3.0
        assert abs(p.coords['active_end'].value - r(ACTIVE_HALF_LENGTH)) < 3.0
        np.testing.assert_allclose(
            p.coords['sigma'].values, PEAK_WIDTH * (r(1.0) - r(0.0)), rtol=0.2
        )


def test_find_slit_peaks_does_not_shift_slits_when_outer_images_are_cut_off() -> None:
    # Magnified images of the outermost slits fall outside the active region.
    # A comb shifted by one slit then matches the visible peaks equally well.
    rng = np.random.default_rng(42)
    images = SLITS * 1.08
    r = response(0.9, 25.0, 0.0)
    counts = make_counts([[straw_counts(rng, images.values, r)]])
    peaks = cal.find_slit_peaks(counts, images)
    found = ~peaks.masks['not_found'].values[0, 0]
    np.testing.assert_array_equal(found, [False] + [True] * 8 + [False])
    np.testing.assert_allclose(
        peaks.values[0, 0][found], r(images.values[found]), atol=0.5
    )


@pytest.mark.parametrize('end', [-1, 1])
def test_find_slit_peaks_ignores_hot_pixel_outside_active_region(end: int) -> None:
    rng = np.random.default_rng(3)
    images = SLITS * 1.08
    r = response(0.9, 25.0, 0.0)
    y = straw_counts(rng, images.values, r)
    y[pixel_index(end * 495.0)] = 500
    peaks = cal.find_slit_peaks(make_counts([[y]]), images)
    found = ~peaks.masks['not_found'].values[0, 0]
    np.testing.assert_array_equal(found, [False] + [True] * 8 + [False])
    np.testing.assert_allclose(
        peaks.values[0, 0][found], r(images.values[found]), atol=0.5
    )


def test_find_slit_peaks_does_not_report_spike_as_peak() -> None:
    rng = np.random.default_rng(5)
    r = response(0.9, 0.0, 0.0)
    background = rng.poisson(800, size=512)
    background[(PIXELS.values < r(-ACTIVE_HALF_LENGTH))] = 0
    background[(PIXELS.values > r(ACTIVE_HALF_LENGTH))] = 0
    background[pixel_index(r(150.0))] = 5000
    peaks = cal.find_slit_peaks(make_counts([[background]]), SLITS)
    assert peaks.masks['not_found'].values.all()


def test_find_slit_peaks_masks_all_peaks_of_dead_straw() -> None:
    rng = np.random.default_rng(1)
    counts = make_counts(
        [[straw_counts(rng, SLITS.values, RESPONSES[0]), np.zeros(512)]]
    )
    peaks = cal.find_slit_peaks(counts, SLITS)
    assert not peaks.masks['not_found']['straw', 0].values.any()
    assert peaks.masks['not_found']['straw', 1].values.all()
    assert np.isnan(peaks.coords['active_begin']['tube', 0]['straw', 1].value)


def test_find_slit_peaks_accepts_increasing_positions(
    unmagnified: tuple[sc.DataArray, sc.DataArray],
) -> None:
    counts, peaks = unmagnified
    flipped = counts.copy()
    flipped.data.values = counts.data.values[..., ::-1]
    flipped.coords['pixel'].values = counts.coords['pixel'].values[::-1]
    sc.testing.assert_identical(cal.find_slit_peaks(flipped, SLITS), peaks)


def test_find_slit_peaks_accepts_positions_per_straw(
    unmagnified: tuple[sc.DataArray, sc.DataArray],
) -> None:
    counts, peaks = unmagnified
    per_straw = counts.assign_coords(
        pixel=counts.coords['pixel'].broadcast(sizes=counts.sizes).copy()
    )
    sc.testing.assert_identical(cal.find_slit_peaks(per_straw, SLITS), peaks)


def test_find_slit_peaks_accepts_decreasing_expected_positions(
    unmagnified: tuple[sc.DataArray, sc.DataArray],
) -> None:
    counts, peaks = unmagnified
    reversed_slits = sc.array(dims=['slit'], values=SLITS.values[::-1], unit='mm')
    result = cal.find_slit_peaks(counts, reversed_slits)
    np.testing.assert_array_equal(result.values[..., ::-1], peaks.values)


def test_find_slit_peaks_finds_wide_peaks_with_wider_fit_window() -> None:
    # Peaks this wide fill the default fit window, leaving too little background.
    rng = np.random.default_rng(7)
    counts = make_counts(
        [[straw_counts(rng, SLITS.values, r, peak_width=25.0) for r in RESPONSES]]
    )
    default = cal.find_slit_peaks(counts, SLITS)
    wide = cal.find_slit_peaks(counts, SLITS, fit_half_width=0.45)
    assert default.masks['not_found'].values.sum() > 25
    inner = wide['slit', 1:-1]
    assert not inner.masks['not_found'].values.any()
    for straw, r in enumerate(RESPONSES):
        np.testing.assert_allclose(
            inner['tube', 0]['straw', straw].values, r(SLITS.values[1:-1]), atol=2.0
        )


def test_find_slit_peaks_finds_compressed_peaks_with_matching_scale_range() -> None:
    rng = np.random.default_rng(seed=5)
    scale = 0.6
    counts = make_counts(
        [[straw_counts(rng, SLITS.values, response(scale, 0.0, 0.0), peak_width=4.0)]]
    )
    default = cal.find_slit_peaks(counts, SLITS)
    assert not sc.allclose(
        sc.values(default.data),
        scale * default.coords['expected'],
        atol=sc.scalar(2.0, unit='mm'),
        equal_nan=True,
    )
    peaks = cal.find_slit_peaks(counts, SLITS, scale_range=(0.5, 0.8))
    assert not peaks.masks['not_found'].values.any()
    assert sc.allclose(
        sc.values(peaks.data),
        scale * peaks.coords['expected'],
        atol=sc.scalar(2.0, unit='mm'),
    )


@pytest.mark.parametrize('scale_range', [(0.0, 1.0), (1.2, 0.7), (1.0, 1.0)])
def test_find_slit_peaks_raises_if_scale_range_is_not_positive_and_increasing(
    unmagnified: tuple[sc.DataArray, sc.DataArray], scale_range: tuple[float, float]
) -> None:
    counts, _ = unmagnified
    with pytest.raises(ValueError, match='scale_range'):
        cal.find_slit_peaks(counts, SLITS, scale_range=scale_range)


@pytest.mark.parametrize('fit_half_width', [0.0, 0.6])
def test_find_slit_peaks_raises_if_fit_half_width_out_of_range(
    unmagnified: tuple[sc.DataArray, sc.DataArray], fit_half_width: float
) -> None:
    counts, _ = unmagnified
    with pytest.raises(ValueError, match='fit_half_width'):
        cal.find_slit_peaks(counts, SLITS, fit_half_width=fit_half_width)


def test_find_slit_peaks_raises_if_counts_have_masks(
    unmagnified: tuple[sc.DataArray, sc.DataArray],
) -> None:
    counts, _ = unmagnified
    masked = counts.copy(deep=False)
    masked.masks['bad'] = sc.zeros(sizes={'pixel': 512}, dtype=bool)
    with pytest.raises(ValueError, match='Masks'):
        cal.find_slit_peaks(masked, SLITS)


def test_fit_straw_calibration_recovers_true_positions(
    unmagnified: tuple[sc.DataArray, sc.DataArray],
) -> None:
    _, peaks = unmagnified
    coefficients = cal.fit_straw_calibration(peaks)
    assert coefficients.dims == ('tube', 'straw', 'power')
    assert (coefficients.coords['degree'] == sc.index(3)).all()
    assert (coefficients.coords['n_peaks'] == sc.index(10)).all()
    assert (coefficients.coords['residual_stddev'] < sc.scalar(0.5, unit='mm')).all()
    true = np.linspace(-450.0, 450.0, 50)
    for straw, r in enumerate(RESPONSES):
        nominal = sc.array(dims=['x'], values=r(true), unit='mm')
        result = cal.calibrate_positions(
            coefficients['tube', 0]['straw', straw], nominal
        )
        np.testing.assert_allclose(result.values, true, atol=1.0)


def make_peaks(n_valid: int) -> sc.DataArray:
    return sc.DataArray(
        SLITS * 0.9 + sc.scalar(3.0, unit='mm'),
        coords={
            'expected': SLITS,
            'active_begin': sc.scalar(-ACTIVE_HALF_LENGTH, unit='mm'),
            'active_end': sc.scalar(ACTIVE_HALF_LENGTH, unit='mm'),
        },
        masks={'not_found': sc.arange('slit', 10, unit=None) >= sc.index(n_valid)},
    )


@pytest.mark.parametrize(('n_valid', 'degree'), [(10, 3), (6, 3), (5, 2), (4, 1)])
def test_fit_straw_calibration_reduces_degree_for_few_peaks(
    n_valid: int, degree: int
) -> None:
    coefficients = cal.fit_straw_calibration(make_peaks(n_valid))
    assert coefficients.coords['degree'].value == degree
    assert coefficients.coords['n_peaks'].value == n_valid
    assert not coefficients.masks['uncalibrated'].value
    np.testing.assert_allclose(coefficients.values[degree + 1 :], 0.0)


def test_fit_straw_calibration_masks_straws_with_too_few_peaks() -> None:
    coefficients = cal.fit_straw_calibration(make_peaks(3))
    assert coefficients.masks['uncalibrated'].value
    assert np.isnan(coefficients.values).all()


@pytest.mark.parametrize(
    ('active_half_length', 'uncalibrated'), [(350.0, False), (467.0, True)]
)
def test_fit_straw_calibration_masks_straws_not_increasing_in_active_region(
    active_half_length: float, uncalibrated: bool
) -> None:
    # The derivative of this cubic is zero at +-400 mm, beyond the outermost peak.
    measured = sc.linspace('slit', -300.0, 300.0, num=7, unit='mm')
    peaks = sc.DataArray(
        measured,
        coords={
            'expected': measured - measured**3 / (3 * sc.scalar(400.0, unit='mm') ** 2),
            'active_begin': sc.scalar(-active_half_length, unit='mm'),
            'active_end': sc.scalar(active_half_length, unit='mm'),
        },
    )
    coefficients = cal.fit_straw_calibration(peaks)
    assert coefficients.masks['uncalibrated'].value == uncalibrated
    assert np.isnan(coefficients.values).all() == uncalibrated


def test_fit_straw_calibration_excludes_peaks_with_any_mask() -> None:
    peaks = make_peaks(10)
    peaks.masks['bad_slit'] = sc.arange('slit', 10, unit=None) < sc.index(5)
    coefficients = cal.fit_straw_calibration(peaks)
    assert coefficients.coords['n_peaks'].value == 5
    sc.testing.assert_identical(coefficients.coords['fit_begin'], peaks.data['slit', 5])
    sc.testing.assert_identical(coefficients.coords['fit_end'], peaks.data['slit', 9])


@pytest.fixture
def magnified_peaks() -> tuple[sc.DataArray, sc.Variable]:
    """Peaks for a source 445 mm in front of the first layer, without noise."""
    sizes = {'layer': 3, 'tube': 20, 'straw': 7}
    depth = sc.array(
        dims=['layer', 'straw'],
        values=np.arange(3)[:, None] * 26.26 + np.linspace(-7.7, 7.7, 7),
        unit='mm',
    ).broadcast(sizes=sizes)
    readout_scale = sc.array(
        dims=['straw'], values=[1.0, 0.92, 0.85, 0.84, 0.87, 0.91, 1.0]
    )
    images = cal.projected_slit_positions(
        SLITS, source_to_mask=sc.scalar(445.0, unit='mm'), mask_to_straw=depth
    )
    peaks = sc.DataArray(
        images * readout_scale,
        masks={'not_found': sc.zeros(sizes={**sizes, 'slit': 10}, dtype=bool)},
    )
    return peaks, depth


def test_estimate_source_distance_recovers_distance(
    magnified_peaks: tuple[sc.DataArray, sc.Variable],
) -> None:
    peaks, depth = magnified_peaks
    rng = np.random.default_rng(7)
    # Readout scale varying between tubes, noise, and a few broken straws.
    peaks.data *= sc.array(dims=['tube'], values=rng.normal(1.0, 0.01, 20))
    peaks.values += rng.normal(0.0, 0.3, peaks.shape)
    peaks.values[0, 0, :3] *= 1.3
    result = cal.estimate_source_distance(peaks, slits=SLITS, depth=depth)
    assert result.unit == 'mm'
    assert abs(result.value - 445.0) < 3 * np.sqrt(result.variance)
    assert np.sqrt(result.variance) < 0.05 * 445.0


def test_estimate_source_distance_raises_for_single_layer(
    magnified_peaks: tuple[sc.DataArray, sc.Variable],
) -> None:
    peaks, depth = magnified_peaks
    with pytest.raises(ValueError, match='more than one depth'):
        cal.estimate_source_distance(
            peaks['layer', 0:1], slits=SLITS, depth=depth['layer', 0:1]
        )


def tilted_straws() -> sc.Variable:
    """Pixel positions of two straws that are not parallel to an axis."""
    t = sc.linspace('pixel', 0.0, 1.0, num=11)
    first = sc.vectors(
        dims=['straw'], values=[[0.5, 0.1, 0.0], [0.5, 0.2, 0.3]], unit='m'
    )
    last = sc.vectors(
        dims=['straw'], values=[[-0.5, 0.2, 0.0], [-0.3, 0.2, 0.1]], unit='m'
    )
    return first + (last - first) * t


def make_coefficients(
    values: list, *, reference_length: sc.Variable | None = None, unit: str = 'm'
) -> sc.DataArray:
    """Coefficients with dims (layer, tube, straw, power), NaN marks uncalibrated."""
    data = sc.array(
        dims=['layer', 'tube', 'straw', 'power'], values=values, unit=unit
    ).to(dtype='float64')
    if reference_length is None:
        reference_length = sc.scalar(1.0, unit='m')
    return sc.DataArray(
        data,
        coords={'reference_length': reference_length},
        masks={'uncalibrated': sc.isnan(data['power', 0])},
    )


def test_calibrate_positions_converts_units() -> None:
    coefficients = make_coefficients(
        [[[[-3.0 / 0.9, 500.0 / 0.9]]]],
        reference_length=sc.scalar(500.0, unit='mm'),
        unit='mm',
    )
    x = sc.array(dims=['pixel'], values=[-0.3, 0.0, 0.3], unit='m')
    result = cal.calibrate_positions(coefficients, x)
    assert result.unit == 'mm'
    np.testing.assert_allclose(
        result.values.ravel(), (x.to(unit='mm').values - 3.0) / 0.9
    )
    assert 'uncalibrated' in result.masks
    in_metres = cal.calibrate_positions(coefficients.to(unit='m'), x)
    sc.testing.assert_allclose(in_metres.data, result.data.to(unit='m'))


def test_nominal_positions_are_centred_and_increase_towards_last_pixel() -> None:
    position = tilted_straws()
    nominal = cal.nominal_positions(position)
    length = sc.norm(position['pixel', -1] - position['pixel', 0])
    sc.testing.assert_allclose(nominal['pixel', 0], -0.5 * length)
    sc.testing.assert_allclose(nominal['pixel', -1], 0.5 * length)
    assert sc.all(nominal['pixel', 1:] > nominal['pixel', :-1]).value


def test_nominal_positions_do_not_depend_on_frame() -> None:
    position = tilted_straws()
    rotation = sc.spatial.rotations_from_rotvecs(
        sc.vector([0.3, -1.0, 2.0], unit='rad')
    )
    moved = rotation * position + sc.vector([1.0, 2.0, 3.0], unit='m')
    sc.testing.assert_allclose(
        cal.nominal_positions(moved),
        cal.nominal_positions(position),
        atol=sc.scalar(1e-12, unit='m'),
    )


def test_apply_straw_calibration_with_identity_keeps_positions() -> None:
    position = tilted_straws()
    coefficients = make_coefficients([[[[0.0, 1.0], [0.0, 1.0]]]])['layer', 0][
        'tube', 0
    ]
    sc.testing.assert_allclose(
        cal.apply_straw_calibration(position, coefficients),
        position,
        atol=sc.scalar(1e-12, unit='m'),
    )


def test_apply_straw_calibration_moves_pixels_along_straw() -> None:
    position = tilted_straws()
    # true = 10 mm + 0.9 * nominal for the first straw, second straw uncalibrated.
    coefficients = make_coefficients(
        [[[[10.0, 900.0], [np.nan, np.nan]]]],
        reference_length=sc.scalar(1000.0, unit='mm'),
        unit='mm',
    )['layer', 0]['tube', 0]
    result = cal.apply_straw_calibration(position, coefficients)
    sc.testing.assert_identical(result['straw', 1], position['straw', 1])
    straw = position['straw', 0]
    first, last = straw['pixel', 0], straw['pixel', -1]
    axis = (last - first) / sc.norm(last - first)
    from_centre = result['straw', 0] - 0.5 * (first + last)
    sc.testing.assert_allclose(
        sc.dot(from_centre, axis),
        0.9 * cal.nominal_positions(straw) + sc.scalar(0.01, unit='m'),
    )
    # Pixels stay on the axis of the straw.
    off_axis = sc.norm(sc.cross(from_centre, axis))
    assert sc.all(off_axis < sc.scalar(1e-12, unit='m')).value


BANK_SIZES = {
    'bank_a': {'layer': 1, 'tube': 2, 'straw': 2, 'pixel': -1},
    'bank_b': {'layer': 2, 'tube': 1, 'straw': 1, 'pixel': -1},
}


@pytest.fixture
def calibration() -> dict[str, sc.DataArray]:
    nan = [np.nan] * 4
    return {
        'bank_a': make_coefficients(
            [[[[5.0, 440.0, -3.0, 20.0], nan], [nan, [-7.0, 470.0, 0.0, 0.0]]]],
            reference_length=sc.scalar(467.3, unit='mm'),
            unit='mm',
        ),
        'bank_b': make_coefficients(
            [[[[0.001 / 3, 0.93, np.pi / 100, -0.11]]], [[[0.002, 1.04, 0.0, 1 / 7]]]]
        ),
    }


def test_straw_calibration_file_roundtrip_gives_same_positions(
    calibration: dict[str, sc.DataArray], tmp_path
) -> None:
    cal.save_straw_calibration(tmp_path / 'cal.csv', calibration)
    loaded = cal.load_straw_calibration(tmp_path / 'cal.csv', bank_sizes=BANK_SIZES)
    assert loaded.keys() == calibration.keys()
    x = sc.linspace('pixel', -0.5, 0.5, num=9, unit='m')
    for bank, coefficients in calibration.items():
        expected = cal.calibrate_positions(coefficients, x)
        result = cal.calibrate_positions(loaded[bank], x)
        sc.testing.assert_identical(
            result.masks['uncalibrated'], expected.masks['uncalibrated']
        )
        sc.testing.assert_allclose(
            result.data.to(unit='mm'),
            expected.data.to(unit='mm'),
            rtol=sc.scalar(1e-12),
            equal_nan=True,
        )


def test_straw_calibration_file_roundtrip_of_loaded_calibration_is_exact(
    calibration: dict[str, sc.DataArray], tmp_path
) -> None:
    cal.save_straw_calibration(tmp_path / 'first.csv', calibration)
    first = cal.load_straw_calibration(tmp_path / 'first.csv', bank_sizes=BANK_SIZES)
    cal.save_straw_calibration(tmp_path / 'second.csv', first)
    second = cal.load_straw_calibration(tmp_path / 'second.csv', bank_sizes=BANK_SIZES)
    for bank in first:
        assert sc.identical(second[bank], first[bank], equal_nan=True)


def test_straw_calibration_file_can_be_updated_one_bank_at_a_time(
    calibration: dict[str, sc.DataArray], tmp_path
) -> None:
    cal.save_straw_calibration(
        tmp_path / 'first.csv', {'bank_a': calibration['bank_a']}
    )
    first = cal.load_straw_calibration(tmp_path / 'first.csv', bank_sizes=BANK_SIZES)
    assert first.keys() == {'bank_a'}
    cal.save_straw_calibration(
        tmp_path / 'second.csv', {**first, 'bank_b': calibration['bank_b']}
    )
    second = cal.load_straw_calibration(tmp_path / 'second.csv', bank_sizes=BANK_SIZES)
    assert sc.identical(second['bank_a'], first['bank_a'], equal_nan=True)
    assert sc.identical(
        second['bank_b'].data, calibration['bank_b'].data, equal_nan=True
    )


def test_straw_calibration_file_is_readable_as_plain_csv(
    calibration: dict[str, sc.DataArray], tmp_path
) -> None:
    cal.save_straw_calibration(tmp_path / 'cal.csv', calibration)
    lines = [
        line
        for line in (tmp_path / 'cal.csv').read_text().splitlines()
        if not line.startswith('#')
    ]
    assert lines[0] == 'bank,layer,tube,straw,c0,c1,c2,c3'
    # true = c0 + c1 * nominal + ... in metres, with nominal = 0.4673 m * t.
    bank, layer, tube, straw, *c = lines[1].split(',')
    assert (bank, layer, tube, straw) == ('bank_a', '0', '0', '0')
    np.testing.assert_allclose(
        [float(v) for v in c],
        [0.005, 0.44 / 0.4673, -0.003 / 0.4673**2, 0.02 / 0.4673**3],
    )
    assert len(lines) == 1 + 4  # header and one row per calibrated straw


@pytest.mark.parametrize(
    ('rows', 'match'),
    [
        ('bank_a,0,0,0,0.0,1.0\nbank_a,0,0,0,0.0,1.0\n', 'same straw'),
        ('bank_c,0,0,0,0.0,1.0\n', 'unknown bank'),
        ('bank_a,0,2,0,0.0,1.0\n', 'no straw'),
        ('bank_a,0,-1,0,0.0,1.0\n', 'no straw'),
    ],
)
def test_load_straw_calibration_raises_for_bad_rows(
    rows: str, match: str, tmp_path
) -> None:
    (tmp_path / 'cal.csv').write_text('bank,layer,tube,straw,c0,c1\n' + rows)
    with pytest.raises(ValueError, match=match):
        cal.load_straw_calibration(tmp_path / 'cal.csv', bank_sizes=BANK_SIZES)


def test_load_straw_calibration_raises_for_unexpected_columns(tmp_path) -> None:
    (tmp_path / 'cal.csv').write_text('bank,tube,layer,straw,c0,c1\nbank_a,0,0,0,0,1\n')
    with pytest.raises(ValueError, match='expected columns'):
        cal.load_straw_calibration(tmp_path / 'cal.csv', bank_sizes=BANK_SIZES)
