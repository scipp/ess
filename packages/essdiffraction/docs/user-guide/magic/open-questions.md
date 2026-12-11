# Questions for the MAGIC team

## Before interpreting commissioning wavelengths and Q

1. **Which timing calibration applies to the CODA run?** For the merged PSC154
   simulation, the workflow uses a 14 Hz source period, a 22 ms frame split and
   a chopper emission-time fit over 0.65–2.25 Å. For commissioning, which pulse
   and chopper readbacks define the frame and time zero? A run identifier,
   chopper configuration and one independently identified wavelength or powder
   line would let us test the conversion.
2. **Which detector positions and incident-beam direction should we use?**
   The workflow takes pixel centres from the NeXus mesh and uses local +Z at
   the sample for PSC154. When the mesh and the embedded Mantid geometry give
   different positions, which calibration is authoritative for each bank?
   A pixel ID with its expected sample-to-pixel distance and scattering angle
   at a known bank angle would give us a direct check.
3. **How should we handle a move or a missing sample-stick readback?** The
   workflow drops the first pulse after a setting change. It uses a right-handed
   sample-stick rotation about +Y and requires a readback at or before the
   setting to compute sample Q. Do those conventions hold during acquisition?
   Is there a settling-time log or a second source for the initial angle?

## Before validating reflection intensities

4. **Which Fe₄O₅ setting should be our physical reference?** Please identify one
   setting, its Mantid oriented-lattice `getUB()` matrix in Å⁻¹, and one indexed
   reflection with its refined sample-Q centre, radial and transverse widths,
   and integration radii. Which simulation revisions require the historical
   `(k, h, l)` permutation when comparing to the reference HKL file?
5. **How close should the two reductions agree at a region boundary?**
   Across 60 fixed PSC154 test regions, all 112,096 signal and collar
   memberships agreed when both classifiers received the same sample Q.
   With independently computed Q, nine entries at pixel 162928 crossed one
   collar face for the diagnostic reflection `(6, 0, 1)` in powder setting 1
   (zero-based). Their vectors differed by 5.42 × 10⁻⁵ Å⁻¹. What tolerance
   should we use for Q and for the resulting background-subtracted intensity?
6. **Which normalization should the final benchmark use?** Is a matching
   vanadium run available, and how should detector depth, exposure and masked
   pixels enter for each bank? One reference reflection with gross signal,
   collar counts, corrected intensity and uncertainty would let us check the
   stages individually. The current event comparison covers bank A. A
   populated bank B reference would extend that check.
