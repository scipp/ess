# MAGIC

MAGIC — **Mag**netism Single-Crystal Diffractometer — is an ESS polarised
time-of-flight single-crystal diffractometer for studying magnetic structures.

To try the branch, start with the [notebook setup](handover.md) and
[run one detector setting](event-workflow.ipynb).

```{toctree}
:hidden:

handover
event-workflow
open-questions
```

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
import os

from ess.magic import MagicWorkflow, SettingIndex, SettingPulseWindows
from ess.reduce.nexus.types import Filename, NeXusDetectorName, RawDetector, SampleRun

workflow = MagicWorkflow()
workflow[Filename[SampleRun]] = os.environ["MAGIC_NEXUS_FILE"]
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

Set `ess.magic.FrameSplit` to change the split. By default, the fit follows
`ess.magic.AnalysisWavelengthBand`, as in Mantid's `--lambda`. The fit assumes
stationary choppers and the PSC154 simulation's moderator model. CODA
commissioning data require a validated timing calibration before interpreting
wavelengths.

## Compute momentum transfer in the laboratory frame

For the same PSC154 setting and bank, compute a signed Q vector in Å⁻¹
for each event in the analysis wavelength band.

```python
from ess.magic import QLabDetector

lab = workflow.compute(QLabDetector[SampleRun])
q_vectors = lab.bins.coords["Q_lab"]
two_theta = lab.coords["two_theta"]  # One scattering angle per pixel, in radians.
```

The convention is `Q_lab = k_incident - k_scattered`, matching Mantid’s
inelastic Q convention. In the PSC154 NeXus geometry, collimation slit sets
3 and 4 lie on the cave Z axis at z = −2.750 m and −2.075 m relative to the
sample. The line through their centres defines the local +Z incident direction
after the curved guide. The vector from the sample to the NeXus pixel centre
gives the outgoing direction.

`ess.magic.AnalysisWavelengthBand` includes events at both limits. To keep the
default fit while narrowing the Q selection, set `ess.magic.WavelengthFitBand`
to 0.65–2.25 Å and `ess.magic.AnalysisWavelengthBand` to the desired interval.

## Rotate momentum transfer into the sample frame

```python
from ess.magic import QSampleDetector

sample = workflow.compute(QSampleDetector[SampleRun])
angle = sample.coords["sample_angle"]  # Sample-stick readback for this setting.
q_sample = sample.bins.coords["Q_sample"]
```

The PSC154 Mantid workflow defines the sample-stick angle as a right-handed
rotation about laboratory +Y. To express each event's `Q_lab` in the sample
axes, the workflow rotates the vector by the negative of that angle.
Computing `Q_sample` requires a `sample_stick_rotation` readback at or before
the start of the setting. The last measured angle carries forward until the
next readback. A measured 0° gives identical vectors in both frames.
Settings that start before the first readback have a `NaN` sample angle in
`SettingPulseWindows`. For an unknown angle, including an absent or empty
log, `Q_sample` raises an error and `QLabDetector[SampleRun]` remains available.

## Compute fractional Miller indices

Supply the UB matrix for the selected setting. Its columns are the reciprocal
basis vectors in the sample frame. The workflow solves `Q_sample = 2π UB (h, k, l)`,
so it expects UB in reciprocal-length units with the factor of `2π` excluded.
Read this matrix in Å⁻¹ from the oriented lattice of the matching Mantid
peaks workspace.

```python
import numpy as np
import scipp as sc
from ess.magic import HKLDetector, UBMatrix

ub = peaks_workspace.sample().getOrientedLattice().getUB()
workflow[UBMatrix[SampleRun]] = sc.spatial.linear_transform(value=ub, unit="1/angstrom")
detector = workflow.compute(HKLDetector[SampleRun])
hkl = detector.bins.coords["hkl_vec"]
```

The MAGIC Mantid script prints UB in the same convention under `UB (1/A)`.
Its internal `state["ub"]` already includes `2π`. If you copy from that state,
use `ub = state["ub"] / (2 * np.pi)` before assigning `UBMatrix[SampleRun]`.
To transfer the matrix between environments, copy its three rows in order.

Each accepted event keeps its pixel and timing coordinates and gains signed,
fractional `(h, k, l)` indices.

## Assign events to reflection regions

For each reflection in this setting, supply a centre in sample-frame Q and
the radial and transverse resolution widths (one sigma each). A masked width
in either column raises `ValueError`. You can use
centres from a Mantid peaks workspace, including refined centroids. For a
predicted centre, use `2π UB (h, k, l)` with the same UB as the event workflow.

```python
from ess.magic import IntegrationSigmas, ReflectionEvents, ReflectionRegions

# Illustrative widths and an integer reflection in the UB convention above.
indices = sc.vectors(dims=["peak"], values=[[1, 0, 2]])
centre = 2 * np.pi * (sc.spatial.linear_transform(value=ub, unit="1/angstrom") * indices)
workflow[ReflectionRegions[SampleRun]] = sc.Dataset(
    {
        "sigma_radial": sc.array(dims=["peak"], values=[0.07], unit="1/angstrom"),
        "sigma_transverse": sc.array(dims=["peak"], values=[0.035], unit="1/angstrom"),
    },
    coords={"Q_sample": centre, "hkl": indices},
)
workflow[IntegrationSigmas] = IntegrationSigmas(radial=3.0, transverse=3.5)
regions = workflow.compute(ReflectionEvents[SampleRun])
signal = regions["signal"]["peak", 0].value
collar = regions["background_collar"]["peak", 0].value
```

Use the effective semi-axes selected for the Mantid reduction, in half-sigma
steps from 2.5 to 6.0. As in that workflow, the centre of each local Q voxel
determines membership in the signal ellipsoid or its transverse background
collar. An internal voxel face belongs to the higher-index voxel along that
axis. Within floating-point roundoff of a face, Mantid's coordinate transform
can select the adjacent voxel.

Each list retains the event weights, variances when present, detector numbers,
times and fractional HKL. An event can be signal for one reflection and collar
for an overlapping reflection.
