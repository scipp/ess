# MAGIC

MAGIC — **Mag**netism Single-Crystal Diffractometer — is an ESS polarised
time-of-flight single-crystal diffractometer for studying magnetic structures.

## Load detector events

Choose a setting from a merged MAGIC NeXus scan, or use setting 0 for a
stationary CODA run. The workflow supports the 14 Hz source-pulse pattern.
ESSreduce reads the accelerator timing log when available and defaults to 14 Hz
when the log is missing. A detected reduced source rate raises an error.

Settings are numbered in acquisition order. A change in either bank angle,
the sample-stick angle or the spin-flipper state starts a new setting.
The first pulse after each change is excluded. Detector pulses may arrive
out of order. The selected bank's transformation logs must be chronological.
Loading a setting entirely before the first detector readback raises an error
because its pose is unknown.

```python
from ess.magic import MagicWorkflow, SettingIndex, SettingPulseWindows
from ess.reduce.nexus.types import Filename, NeXusDetectorName, RawDetector, SampleRun

workflow = MagicWorkflow()
workflow[Filename[SampleRun]] = "path/to/run.nxs"  # Or a CODA .hdf file.
settings = workflow.compute(SettingPulseWindows)
workflow[SettingIndex] = 0  # Select a row from settings.
raw = workflow.compute(RawDetector[SampleRun])
```

Bank A is the default. Set `workflow[NeXusDetectorName] = "magic_detector_b"`
before computing to load bank B. The result groups events by the file's
`detector_number`, retains empty pixels and supplies their positions at the
selected setting. Use `raw.bins.size()` for counts per pixel and
`raw.bins.coords` for `event_time_zero` and `event_time_offset`.

## Compute wavelengths for a merged PSC154 simulation

With the same workflow, filename, bank and setting, compute
`WavelengthDetector[SampleRun]` to add a wavelength in ångströms to each raw
event. Pixel IDs, counts, pulse times and recorded offsets are preserved.

```python
from ess.reduce.unwrap import WavelengthDetector

events = workflow.compute(WavelengthDetector[SampleRun])
wavelengths = events.bins.coords["wavelength"]
```

The PSC154 defaults correspond to Mantid's `--unwrap 22`, `--t0 chopper` and
`--lambda 0.65,2.25`. An offset below 22 ms gains one 14 Hz source period.
An event exactly at the split stays in the recorded frame and is counted once.
The two pulse-shaping choppers determine the mean emission time as a linear
function of wavelength. The conversion uses the moderator-to-sample distance
plus the distance from the sample to each pixel. The 0.65–2.25 Å band sets
the fit interval. Events outside it receive extrapolated wavelengths.

Use `ess.magic.FrameSplit` and `ess.magic.WavelengthFitBand` to reproduce a
different split or fit band. The default fit assumes stationary choppers and
the PSC154 simulation's moderator model. CODA commissioning data require a
validated timing calibration before interpreting wavelengths.
