# ADR 0002: File format for pixel position calibration

- Status: proposed
- Date: 2026-12

## Context

The pixel positions in the NeXus files of the runs come from engineering drawings and surveys.
Some detectors need a correction measured with neutrons.
For example, LoKI computes the position along a straw from charge division, and a measurement with a slit mask gives a polynomial per straw that maps the nominal position to the true position ([#884](https://github.com/scipp/ess/issues/884)).
Instrument scientists plan to survey the positions of the banks first and to store them in the transformation chains of the NeXus files.
The neutron calibration then corrects the positions of pixels within a bank.
Calibrations must also be applied to existing files, and replaced when a better one exists, so workflows read them from files.

Several instruments need this, with different detectors: tubes (LoKI, CSPEC, BIFROST) and multi-dimensional grids (DREAM, MAGIC).
As for masks (ADR 0001), a calibration file in a data catalog cannot be changed by a software release, and it must remain readable without ESS software.

NeXus computes the position of a pixel from the transformation chain of its bank, an `NXdetector`, and the pixel offset:

```python
position = transform * pixel_offset  # pixel_offset from x/y/z_pixel_offset
```

The pixel offsets are in the frame of the bank, which moves with the bank.
A correction in the lab frame is not valid for every run if the bank rotates between runs.
For example, the BIFROST detectors are mounted on a rotating tank.
For banks that only move by translations, such as LoKI bank 0 on the detector carriage, both frames give the same result.

## Decision

A calibration file stores calibrated pixel offsets in the frame of the bank, the same frame as `x/y/z_pixel_offset` in the run files.
It also stores the pixel offsets of the run file the calibration was computed from, the *reference offsets*.

```text
/                                  attributes file_time, creator and creator_version
/entry                             NXentry
    valid_from                     not read by workflows, as in ADR 0001
    instrument                     NXinstrument
        name                       "LOKI"
        loki_detector_0            NXdetector
            detector_number        int, as in the run file
            x_pixel_offset         float with units, calibrated, same shape as detector_number
            y_pixel_offset         ...
            z_pixel_offset         ...
            reference              NXcollection, required
                x_pixel_offset     reference offsets
                y_pixel_offset     ...
                z_pixel_offset     ...
            parameters             NXcollection, optional, not read by workflows
                ...                e.g., polynomial coefficients, calibration run
```

- Names of `NXdetector` groups are the names in the run files.
  A name that is not a bank of the instrument is an error.
- The calibrated offsets replace the offset fields of the bank when it is loaded, before any position is computed.
  A field missing in a run file is zero, as in NeXus, for example `z_pixel_offset` of BIFROST.
- Workflows check that the run file has the same `detector_number` and the same reference offsets.
  Offsets are converted to the unit of the calibration file and compared exactly.
  Otherwise the workflow raises an error, and the calibration must be computed again for the geometry of the new run files.
  An example is the reversed order of the straws within LoKI tubes in run files since late November 2026, which kept `detector_number`.
  A run file whose offsets equal the calibrated offsets already contains the calibration and is accepted.
- The file corrects positions within a bank only.
  The position of the bank is corrected in its transformation chain, in the run file or with `TransformationOverrides`.
- Pixels without calibration, such as straws with too few peaks, hold their reference offsets.
  To exclude them, use a mask file (ADR 0001).
- Workflows take one calibration file, or none.
  The file holds the calibration of all banks for which one exists.
  A bank without calibration keeps the offsets of the run file.
  Calibrations and masks go into separate files, since they are replaced at different times.

### Applying calibrations

The calibration is applied when the bank is loaded.
`NeXusComponent[NXdetector, RunType]` then holds the calibrated offsets, and all code that uses it gets calibrated positions, including packages that compute positions themselves, such as BIFROST and NMX:

```python
def load_nexus_detector(
    location: NeXusComponentLocationSpec[snx.NXdetector, RunType],
    calibration: PixelCalibration,  # read from PixelCalibrationFilename, default None
) -> NeXusComponent[snx.NXdetector, RunType]:
    dg = nexus.load_component(location, nx_class=snx.NXdetector, ...)
    return NeXusComponent[snx.NXdetector, RunType](apply_pixel_calibration(dg, calibrations))
```

The same applies to `NeXusMultiComponent`.
Without a calibration file nothing else is read.

`DetectorPositionOffset`, a shift of all pixels in the lab frame added after the transformation, is removed from the generic workflow.
Its only user with values other than zero is the ISIS SANS workflow, which loads data with Mantid and replaces the provider of `EmptyDetector`.
It keeps the shift as its own parameter, `DetectorBankOffset`.

### Writing calibration files

`ess.reduce` provides one writer for all instruments.
It takes the calibrated offsets per bank, the run file they were computed from, and the `parameters`:

```python
write_pixel_calibration(
    path,
    offsets={'loki_detector_0': offsets, ...},  # frame of the bank, logical dims allowed
    reference=run_filename,
    instrument_name='LOKI',
    parameters={'loki_detector_0': coefficients, ...},
    base=previous_calibration_filename,  # optional, copies the other banks
)
```

Banks are often calibrated at different times.
A new calibration of one bank is written to a new file, which copies the other banks from the previous file.

If a calibration is measured in the lab frame, a workflow built on `GenericNeXusWorkflow` converts it, using the transformation of the bank in the calibration run:

```python
pixel_offset = sc.spatial.inv(transform) * lab_position
```

This is only correct if the transformation chain of the calibration run is correct, so the banks must be surveyed before the calibration.
Instruments add providers for their kind of calibration.
For tubes, the input is the calibrated position along each tube, and the axis of the tube comes from the reference offsets:

```python
first, last = reference[tube_dim, 0], reference[tube_dim, -1]
axis = (last - first) / sc.norm(last - first)
pixel_offset = 0.5 * (first + last) + position_along_tube.to(unit=first.unit) * axis
```

This also places pixels on the axis of a tube that is tilted in the frame of the bank.

## Alternatives considered

- **Several formats, e.g., per-pixel offsets, positions along tubes, polynomial coefficients.**
  Each format needs its own reader and specification, and archived files depend on all of them.
  Coefficients would make the workflow evaluate the model of each instrument, so a new model would need a new format.
  Per-pixel offsets can express every model.
  The models are evaluated when writing the file, and their results can be kept in `parameters`.
- **Offsets in the lab frame, added to the positions with `DetectorPositionOffset`.**
  A correction in the lab frame is only valid for the orientation of the bank at the time of the calibration, which changes between runs for the BIFROST tank.
- **Applying the calibration after loading, with a new key for the pixel offsets.**
  `NeXusComponent` would still hold the offsets of the run file, and code that reads it directly would get uncalibrated positions without an error.
- **Converting `DetectorPositionOffset` to a calibration.**
  It shifts a whole bank, which is a correction of the transformation chain, not of positions within a bank.
  ISIS SANS has no transformation chains from NeXus, so it keeps its own parameter.
- **Differences to the reference offsets instead of calibrated offsets.**
  The workflow uses absolute offsets, and these need no second rule for run files that already contain the calibration.
- **Storing only the offset fields that the calibration changed, e.g., `x_pixel_offset` for straws along x.**
  This keeps fixes of the other fields in the run files, but assumes that tubes are parallel to an axis of the bank.
  The check of the reference offsets detects such fixes instead.
- **Checking the transformation chain of the bank as well.**
  Only some transformations are stored in the `NXdetector` group: all of them for LoKI banks 1 to 8, three of them plus the carriage for bank 0, one of nine for BIFROST.
  A check of these would invalidate calibrations within a bank after each new survey, although these do not depend on it, and would not cover a calibration in the lab frame, which depends on the whole chain.
- **A list of calibration files, as for masks.**
  Several masks apply to a bank at the same time, but only one calibration does.
  A list would need a rule for banks in more than one file and would combine files from different periods.
- **A checksum of the reference offsets.**
  This is smaller, but does not show what changed, and needs a specification of the bytes it is computed from.

## Consequences

- A calibration file is a partial NeXus description of a bank: `detector_number` and the offset fields have their NeXus meaning.
- The check detects changed geometry in the run files, not changed hardware.
  A replaced tube with the same geometry passes the check.
  Selecting valid files for a run is left to the caller, as for masks.
- New geometry in the run files invalidates calibration files.
  If `parameters` holds a result that does not depend on the frame, such as the positions along the tubes, the calibration can be written again for the new geometry without measuring again.
- Pixel sizes, such as the length of a pixel in `pixel_shape`, stay nominal.
  Workflows that need calibrated sizes, e.g., for solid angles, must compute them from the calibrated positions.
- Files hold six arrays per pixel, about 150 MB for all LoKI banks before compression.
  The writer compresses them.
- Loading a bank depends on the calibration file.
- Workflows that do not load banks with `GenericNeXusWorkflow`, such as ISIS SANS and the DREAM Geant4 loader, do not apply calibrations.
- Removing `DetectorPositionOffset` changes the public API of `ess.reduce` and of the packages that re-export it.
- The calibrated offsets use NeXus field names in `NXdetector`, so a later incompatible change cannot move them to a different location, as ADR 0001 can.
  A changed format would use a renamed `reference` group, which old readers require.
