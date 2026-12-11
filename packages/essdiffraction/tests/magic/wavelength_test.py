# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

import h5py
import numpy as np
import pytest
import scipp as sc
import scippnexus as snx
from ess.magic import (
    AnalysisWavelengthBand,
    EmissionTimeCalibration,
    MagicWorkflow,
    WavelengthFitBand,
)

from ess.reduce.nexus.types import Filename, RawDetector, SampleRun
from ess.reduce.unwrap import WavelengthDetector


@pytest.fixture
def scan(tmp_path):
    """Two populated pixels with the shaping disks of the PSC154 reference."""
    origin = '2026-01-01T00:00:00Z'

    def distance(parent, metres, axis):
        field = parent.create_dataset('distance', data=metres)
        field.attrs.update(
            units='m', vector=axis, transformation_type='translation', depends_on='.'
        )
        return field.name

    filename = tmp_path / 'scan.nxs'
    with h5py.File(filename, 'w') as f:
        entry = snx.create_class(f, 'entry', snx.NXentry)
        snx.create_class(entry, 'sample', snx.NXsample)['depends_on'] = '.'
        inst = snx.create_class(entry, 'instrument', snx.NXinstrument)
        source = snx.create_class(inst, 'moderator', snx.NXmoderator)
        source['depends_on'] = distance(source, 165.0, [0, 0, -1])
        bank = snx.create_class(inst, 'magic_detector_a', snx.NXdetector)
        bank['depends_on'] = '.'
        bank['detector_number'] = [7, 11, 13]
        bank.create_dataset('x_pixel_offset', data=[0.0, 0.0, 0.0]).attrs['units'] = 'm'
        bank.create_dataset('z_pixel_offset', data=[1.0, 2.0, 3.0]).attrs['units'] = 'm'
        events = snx.create_class(bank, 'events', snx.NXevent_data)
        events['event_id'] = [11, 7, 7]
        events['event_index'] = np.array([0, 2], dtype='uint64')
        events.create_dataset('event_time_zero', data=[0, 71_428_571]).attrs.update(
            units='ns', offset=origin
        )
        events.create_dataset('event_time_offset', data=[40000, 21999, 22000]).attrs[
            'units'
        ] = 'us'
        for n, metres, delay, second_slit in (
            (1, 6.229359787112076, 1073984.28975379, (138.2, 146.8)),
            (2, 6.244293565200231, 4322625.049146067, (318.2, 326.8)),
        ):
            disk = snx.create_class(
                inst, f'pulse_shape_chopper_{n}', snx.NXdisk_chopper
            )
            speed = snx.create_class(disk, 'rotation_speed', snx.NXlog)
            speed.create_dataset('value', data=[-154.0, -154.0]).attrs['units'] = 'Hz'
            speed.create_dataset('time', data=[0, 1000]).attrs.update(
                start=origin, units='ns'
            )
            disk.create_dataset('delay', data=delay).attrs['units'] = 'ns'
            disk.create_dataset('slit_edges', data=[0, 105, *second_slit]).attrs[
                'units'
            ] = 'deg'
            transforms = snx.create_class(
                disk, 'transformations', snx.NXtransformations
            )
            disk['depends_on'] = distance(transforms, metres, [0, 0, 1])
    workflow = MagicWorkflow()
    workflow[Filename[SampleRun]] = filename
    return workflow


def test_adds_wavelength_to_all_raw_events(scan):
    raw_key, wave_key = RawDetector[SampleRun], WavelengthDetector[SampleRun]
    outputs = scan.compute((raw_key, wave_key))
    wavelengths = outputs[wave_key]
    assert sc.identical(wavelengths.bins.drop_coords('wavelength'), outputs[raw_key])
    # Mantid's PSC154 fit for 0.65-2.25 Å, with times and distances per event.
    # Only the event below 22 ms gains a period. The event at 22 ms is retained.
    k = (sc.constants.h / sc.constants.m_n).to(unit='m*angstrom/us').value
    times = np.array([21999 + 1e6 / 14, 22000, 40000])
    paths = np.array([166, 166, 167])
    expected = (times - 3644.19766008) / (paths / k - 1575.61798584)
    events = wavelengths.bins.constituents['data']
    np.testing.assert_allclose(
        events.coords['wavelength'].to(unit='angstrom').values, expected, rtol=1e-10
    )


@pytest.mark.parametrize('band_key', [AnalysisWavelengthBand, WavelengthFitBand])
def test_chopper_fit_follows_analysis_band_or_explicit_fit_override(scan, band_key):
    scan[band_key] = sc.array(dims=['wavelength'], values=[80.0, 150.0], unit='pm')
    fit = scan.compute(EmissionTimeCalibration)
    # Mantid chopper_t0 on the same pair of disks, for 0.8-1.5 Å.
    assert fit.intercept.to(unit='us').value == pytest.approx(3645.292565, abs=1e-6)
    assert fit.slope.to(unit='us/angstrom').value == pytest.approx(
        -1576.549077, abs=1e-6
    )


def test_rejects_changing_chopper_speed(scan):
    with h5py.File(scan.compute(Filename[SampleRun]), 'r+') as f:
        f['entry/instrument/pulse_shape_chopper_1/rotation_speed/value'][1] = -153
    with pytest.raises(ValueError, match='constant'):
        scan.compute(WavelengthDetector[SampleRun])


def test_calibration_override_preserves_submicrosecond_precision(scan):
    def convert(intercept):
        scan[EmissionTimeCalibration] = EmissionTimeCalibration(
            intercept=intercept, slope=sc.scalar(0.0, unit='us/angstrom')
        )
        return scan.compute(WavelengthDetector[SampleRun])

    assert sc.identical(
        convert(sc.scalar(12500, unit='ns')), convert(sc.scalar(12.5, unit='us'))
    )


def test_integer_millidegrees_preserve_slit_openings(scan):
    original = scan.compute(WavelengthDetector[SampleRun])
    with h5py.File(scan.compute(Filename[SampleRun]), 'r+') as f:
        for index in (1, 2):
            disk = f[f'entry/instrument/pulse_shape_chopper_{index}']
            angles = np.rint(disk['slit_edges'][:] * 1000).astype('int32')
            del disk['slit_edges']
            disk.create_dataset('slit_edges', data=angles).attrs['units'] = 'mdeg'
    assert sc.identical(scan.compute(WavelengthDetector[SampleRun]), original)


def test_rejects_non_repeating_chopper_phase(scan):
    with h5py.File(scan.compute(Filename[SampleRun]), 'r+') as f:
        for index in (1, 2):
            f[f'entry/instrument/pulse_shape_chopper_{index}/rotation_speed/value'][
                :
            ] = -153
    with pytest.raises(ValueError, match='phase'):
        scan.compute(EmissionTimeCalibration)
