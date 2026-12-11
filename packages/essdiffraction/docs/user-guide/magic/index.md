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
