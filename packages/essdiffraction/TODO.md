# MAGIC reduction TODO

The workflow loads one NeXus setting into `RawDetector`. For the merged PSC154
simulations it computes wavelength, laboratory and sample Q, fractional HKL,
and signal and background-collar event lists for supplied reflection regions.
The Mantid reference below is `mantid_workflow/data_reduction/magic_workflow.py`
in `magic-notebooks` at `b2b437b`.

## Next change — integrate one setting with fixed regions

- [ ] Reduce each `ReflectionEvents[SampleRun]` list to gross signal `S` and
  collar background `B`. Compute `w` as the number of signal voxels divided by
  the number of collar voxels on the same grid, including empty voxels.
- [ ] Follow `_integrate_one` for PSC154 unit-count events. Return the net
  intensity `S - w*B` and its standard uncertainty
  `ERROR_SCALE * sqrt(max(S + w²*B, 0))` (default scale 1). Test empty regions,
  negative net intensities and overlapping reflections.
- [ ] Compare `S`, `B`, net intensity and uncertainty per reflection against
  Mantid for the same 60 PSC154 regions. First use identical sample Q, where
  all 112,096 memberships matched. Then use each workflow’s Q. For powder
  setting 1, reflection `(6, 0, 1)`, the nine extra Mantid collar entries should
  make the native net intensity larger by `9*w` counts.

## Following changes

- [ ] Replace the diagnostic UB, centres and widths with sample-specific inputs.
  Compare predicted and refined centres, fitted radial and transverse widths,
  and the selected integration radii with Mantid across sample rotations.
- [ ] Compute wavelength and scattering-angle coverage, flag bank-edge
  reflections and compare the retained reflection IDs. Apply the Laue Lorentz
  factor `sin²(two_theta/2) / wavelength⁴` to both intensity and uncertainty.
- [ ] Validate bank-specific normalization when a matching PSC154 vanadium run
  is available. Compare per-setting corrected reflections, then merged
  intensities, uncertainties and export with Mantid. For the Fe4O5 simulation
  affected by the McStas indexing bug, use `(k, h, l)` when comparing to its
  reference HKL file.
- [ ] Ask the MAGIC team which detector geometry to use for physical intensity
  validation and which timing calibration applies to CODA commissioning data.
