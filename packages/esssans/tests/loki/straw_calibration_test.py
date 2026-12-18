# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import numpy as np
import pytest
import scipp as sc
import scipp.testing
from ess.loki import straw_calibration as cal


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
