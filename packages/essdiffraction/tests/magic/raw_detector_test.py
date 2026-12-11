# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)

import h5py
import numpy as np
import pytest
import scippnexus as snx
from ess.magic import MagicWorkflow, SettingIndex, SettingPulseWindows

from ess.reduce.nexus.types import (
    Filename,
    NeXusDetectorName,
    RawDetector,
    SampleRun,
    TimeInterval,
)
from ess.reduce.nexus.workflow import SOURCE_PULSE_LOG

_ORIGIN = '2026-01-01T00:00:00'
_PERIOD_NS = round(1e9 / 14)


def _workflow(tmp_path, *, merged=True):
    bank = 'magic_detector_a' if merged else 'magic_detector_b'
    path = tmp_path / 'scan.nxs'
    with h5py.File(path, 'w') as f:
        entry = snx.create_class(f, 'entry', snx.NXentry)
        instrument = snx.create_class(entry, 'instrument', snx.NXinstrument)
        detector = snx.create_class(instrument, bank, snx.NXdetector)
        detector['detector_number'] = [7, 11]
        detector.create_dataset('x_pixel_offset', data=[0.0, 0.0]).attrs['units'] = 'm'
        detector.create_dataset('z_pixel_offset', data=[1.0, 2.0]).attrs['units'] = 'm'

        angles = [0.0, 0.0, 90.0] if merged else [0.0]
        motor_name = 'detector_a_rotation' if merged else 'detector_b_rotation'
        motor = snx.create_class(instrument, motor_name, snx.NXpositioner)
        log = snx.create_class(motor, 'value', snx.NXlog)
        log.create_dataset('value', data=angles).attrs['units'] = 'deg'
        log.create_dataset(
            'time', data=np.arange(len(angles)) * _PERIOD_NS
        ).attrs.update(units='ns', start=_ORIGIN + 'Z')
        log.attrs.update(
            vector=[0, 1, 0], transformation_type='rotation', depends_on='.'
        )
        detector['depends_on'] = log.name

        events = snx.create_class(detector, 'data', snx.NXevent_data)
        # Pulse 3 arrived before pulses 2 and 1. Pulse 4 has no events.
        times = np.array([0, 3, 2, 1, 4, 5]) * _PERIOD_NS
        if merged:
            zero = events.create_dataset('event_time_zero', data=times * 0.5e-9)
            zero.attrs.update(
                units='s', scaling_factor=2.0, start=_ORIGIN + 'Z', offset=_ORIGIN + 'Z'
            )
        else:
            zero = events.create_dataset('event_time_zero', data=times)
            zero.attrs.update(units='ns', start=_ORIGIN + 'Z')
        events['event_index'] = np.array([0, 1, 3, 4, 5, 5], dtype='uint64')
        events['event_id'] = [11, 7, 11, 7, 11, 7]
        events.create_dataset(
            'event_time_offset', data=[100, 330, 331, 220, 110, 550]
        ).attrs['units'] = 'us'

    wf = MagicWorkflow()
    wf[Filename[SampleRun]] = path
    if not merged:
        wf[NeXusDetectorName] = bank
    return wf


def test_merged_setting_loads_stable_pulses_with_recorded_time_and_pose(tmp_path):
    wf = _workflow(tmp_path)
    windows = wf.compute(SettingPulseWindows)
    np.testing.assert_array_equal(windows.coords['bank_a_angle'].values, [0, 90])
    np.testing.assert_array_equal(
        wf.compute(RawDetector[SampleRun]).bins.size().values, [0, 2]
    )

    wf[SettingIndex] = 1
    raw = wf.compute(RawDetector[SampleRun])
    np.testing.assert_array_equal(raw.coords['detector_number'].values, [7, 11])
    np.testing.assert_allclose(
        raw.coords['position'].to(unit='m').values, [[1, 0, 0], [2, 0, 0]], atol=1e-14
    )
    np.testing.assert_array_equal(raw.bins.size().values, [2, 1])
    events = raw.bins.constituents['data']
    np.testing.assert_array_equal(
        events.coords['event_time_offset'].to(unit='us').values, [330, 550, 331]
    )
    np.testing.assert_array_equal(
        events.coords['event_time_zero'].values,
        np.datetime64(_ORIGIN, 'ns') + np.array([3, 5, 3]) * _PERIOD_NS,
    )
    np.testing.assert_array_equal(events.values, [1, 1, 1])


def test_single_stationary_coda_bank_retains_every_event(tmp_path):
    wf = _workflow(tmp_path, merged=False)
    assert wf.compute(SettingPulseWindows).sizes['setting'] == 1
    raw = wf.compute(RawDetector[SampleRun])
    np.testing.assert_array_equal(raw.bins.size().values, [3, 3])
    np.testing.assert_array_equal(
        raw.bins.constituents['data'].coords['event_time_offset'].values,
        [330, 220, 550, 100, 331, 110],
    )


def test_rejects_event_id_absent_from_pixel_map(tmp_path):
    wf = _workflow(tmp_path)
    with h5py.File(wf.compute(Filename[SampleRun]), 'r+') as f:
        f['entry/instrument/magic_detector_a/data/event_id'][0] = 99
    with pytest.raises(ValueError, match='outside the declared detector pixels'):
        wf.compute(RawDetector[SampleRun])


def test_time_interval_cannot_select_another_setting(tmp_path):
    wf = _workflow(tmp_path)
    wf[TimeInterval[SampleRun]] = wf.compute(TimeInterval[SampleRun])
    wf[SettingIndex] = 1
    with pytest.raises(ValueError, match='selected setting'):
        wf.compute(RawDetector[SampleRun])


@pytest.mark.parametrize('duplicate_origin', [False, True])
def test_identity_scale_preserves_epoch_nanoseconds(tmp_path, duplicate_origin):
    wf = _workflow(tmp_path, merged=False)
    epoch = np.datetime64(_ORIGIN, 'ns').astype('int64')
    with h5py.File(wf.compute(Filename[SampleRun]), 'r+') as f:
        zero = f['entry/instrument/magic_detector_b/data/event_time_zero']
        zero[:] = epoch + np.arange(6)
        zero.attrs.update(start='1970-01-01T00:00:00Z', scaling_factor=1.0)
        if duplicate_origin:
            zero.attrs['offset'] = zero.attrs['start']
    raw = wf.compute(RawDetector[SampleRun])
    times = raw.bins.constituents['data'].coords['event_time_zero']
    np.testing.assert_array_equal(
        np.sort(times.values.astype('int64')), epoch + np.array([0, 1, 1, 2, 3, 5])
    )


def test_rejects_reduced_source_rate(tmp_path):
    wf = _workflow(tmp_path)
    with h5py.File(wf.compute(Filename[SampleRun]), 'r+') as f:
        source = snx.create_class(f['entry/instrument'], 'source', snx.NXsource)
        log = snx.create_class(source, SOURCE_PULSE_LOG, snx.NXlog)
        log.create_dataset('time', data=np.arange(12) * 2 * _PERIOD_NS).attrs.update(
            start=_ORIGIN + 'Z', units='ns'
        )
        log['value'] = np.arange(12)
    with pytest.raises(ValueError, match='14 Hz'):
        wf.compute(RawDetector[SampleRun])


@pytest.mark.parametrize(
    ('path', 'coord', 'unit'),
    [
        ('sample_stick_rotation/value', 'sample_angle', 'deg'),
        ('spin_flipper/rf_power', 'spin_flipper', 'W'),
    ],
)
def test_return_to_previous_state_starts_a_new_setting(tmp_path, path, coord, unit):
    wf = _workflow(tmp_path)
    with h5py.File(wf.compute(Filename[SampleRun]), 'r+') as f:
        instrument = f['entry/instrument']
        instrument['detector_a_rotation/value/value'][:] = 0.0
        log = instrument.create_group(path)
        log.attrs['NX_class'] = 'NXlog'
        log.create_dataset(
            'time', data=np.array([0, 2, 2, 4]) * _PERIOD_NS
        ).attrs.update(start=_ORIGIN + 'Z', units='ns')
        log.create_dataset('value', data=[0.0, 5.0, 8.0, 0.0]).attrs['units'] = unit
    windows = wf.compute(SettingPulseWindows)
    np.testing.assert_array_equal(windows.coords[coord].values, [0.0, 8.0, 0.0])
    for i, count in enumerate([2, 2, 1]):
        wf[SettingIndex] = i
        assert wf.compute(RawDetector[SampleRun]).bins.size().sum().value == count


@pytest.mark.parametrize(('unit', 'duplicate_origin'), [('s', False), ('ns', True)])
def test_detector_pose_uses_same_clock_as_setting(tmp_path, unit, duplicate_origin):
    wf = _workflow(tmp_path)
    with h5py.File(wf.compute(Filename[SampleRun]), 'r+') as f:
        instrument = f['entry/instrument']
        times = instrument['detector_a_rotation/value/time']
        times[:] = np.arange(3) * (1 if unit == 's' else 1_000_000_000)
        times.attrs['units'] = unit
        if duplicate_origin:
            times.attrs['offset'] = times.attrs['start']
        # The merged event clock has a scaling factor of 2.
        pulses = instrument['magic_detector_a/data/event_time_zero']
        pulses[:] = [0, 1.5, 1, 0.5, 2, 2.5]
    wf[SettingIndex] = 1
    raw = wf.compute(RawDetector[SampleRun])
    np.testing.assert_array_equal(raw.bins.size().values, [2, 1])
    np.testing.assert_allclose(
        raw.coords['position'].to(unit='m').values, [[1, 0, 0], [2, 0, 0]], atol=1e-14
    )


def test_rejects_conflicting_motor_clock_origins(tmp_path):
    wf = _workflow(tmp_path)
    with h5py.File(wf.compute(Filename[SampleRun]), 'r+') as f:
        clock = f['entry/instrument/detector_a_rotation/value/time']
        clock.attrs['offset'] = '1970-01-01T00:00:00Z'
    with pytest.raises(ValueError, match=r'time origin.*detector_a_rotation'):
        wf.compute(RawDetector[SampleRun])


def test_rejects_detector_pose_before_first_readback(tmp_path):
    wf = _workflow(tmp_path)
    with h5py.File(wf.compute(Filename[SampleRun]), 'r+') as f:
        f['entry/instrument/detector_a_rotation/value/time'][:] += 10 * _PERIOD_NS
    with pytest.raises(ValueError, match='No detector readback'):
        wf.compute(RawDetector[SampleRun])
