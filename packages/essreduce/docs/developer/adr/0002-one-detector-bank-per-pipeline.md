# ADR 0002: One detector bank per pipeline, banks combined outside the graph

- Status: proposed
- Date: 2026-12

Discussion and measurements: [#920](https://github.com/scipp/ess/issues/920).

## Context

LoKI needs one I(Q) over its nine detector banks, merged before normalization ([#763](https://github.com/scipp/ess/issues/763)).
Workflows process one bank per pipeline today, selected by `NeXusDetectorName`.
DREAM and NMX also have several banks.
Two further needs may follow, and neither is decided: reducing large files in chunks of wallclock time, and a bank-merged output in esslivedata.

Two designs were compared:

- **Loop outside the graph.**
  Each bank runs the unchanged workflow up to a merge key.
  A function combines the banks and computes the result from the combination.
- **Group inside the graph.**
  Providers return a `scipp.DataGroup` over banks, and a provider combines them at the merge key.
  The result stays one `sciline.Pipeline`.

Measured for LoKI on a file of noise with nine banks (3.2 M pixels).
I(Q) is NaN on this file, so counts, time and memory were compared, not a reduced curve.
The group was emulated by wrapping every provider so that it maps over a dict of banks.

| | Loop outside the graph | Group inside the graph |
|---|---|---|
| provider functions to change, LoKI at `BinnedQ` | 0 | 23, of which 14 in ess.reduce |
| peak memory at 100 / 300 wavelength bins | 3.5 / 9.4 GB | 8.4 / 24.1 GB |
| run time | equal | equal |
| geometry change of the one moving bank | 0.78 s | 3.1 s (all banks) |
| chunks of wallclock time, bank merge in esslivedata | a driver has to be written | `StreamProcessor` as it is |

The 14 ess.reduce providers (loading, positions, wavelength) are part of every instrument workflow.
They lie before any merge that comes after the wavelength conversion.

## Decision

1. **A pipeline processes one detector bank.**
   Providers take and return the data of one bank, at every instrument.
   `RawDetector[SampleRun]` is a `DataArray` everywhere.

2. **A result over several banks is computed by a function outside the graph**, built from `sciline.Stage` as described in [sciline ADR 0003](https://github.com/scipp/sciline/blob/main/docs/developer/adr/0003-replace-map-reduce-with-stages-outside-the-graph.md):

   ```python
   stages = {bank: sciline.Stage(with_bank(workflow, bank), inputs=inputs, outputs=merge_keys)
             for bank in banks}
   final = sciline.Stage(workflow, inputs=(*inputs, *merge_keys), outputs=outputs)

   def run(values):
       merged = combine(stage.run(values) for stage in stages.values())
       return final.run({**values, **merged})
   ```

   Each stage holds what depends on its bank only, such as geometry and the denominator.
   Values that do not depend on the bank are computed once and passed to every stage.

3. **The merge key and the combination belong to the technique.**
   For SANS the banks are summed at `BinnedQ[RunType, IofQPart]`, before the monitor term, so that the variance of the monitor enters once.
   The first implementation is `iofq_over_banks` ([scipp/essapps#298](https://github.com/scipp/essapps/pull/298)), to be moved to esssans.

4. **Intermediates of several banks come from a helper** that runs a stage cut at `NeXusDetectorName` per bank and returns a `DataGroup` over banks.

5. **Chunking and a bank merge in esslivedata are not built now.**
   Both were prototyped on top of the per-bank stages and need no change to this decision:
   - Chunks: the stage of a bank takes the events (`NeXusData[NXdetector, RunType]`) as its per-call input, and an inner loop sums the contributions of the chunks.
     `TimeInterval[RunType]` cannot be the chunk key, since geometry and the monitor term depend on it.
   - esslivedata: the per-bank stages reduce each chunk to the merge key, and an unchanged `StreamProcessor` takes that key as its dynamic key.
     The sum of the denominators over banks is a context key, updated when a bank moves.

6. **The `NeXusMulti*` keys stay as they are.**
   Bifrost uses them to concatenate its triplets at `EmptyDetector`, which works because the triplets have equal shape.

## Alternatives considered

- **Providers return a `DataGroup` over banks.**
  For it: one pipeline, any key holds all banks, and `StreamProcessor` handles chunks and a live merge without change.
  Against:
  - 23 provider functions change for LoKI and 19 for DREAM (if merged at `FocussedDataDspacing`), among them the 14 that all instruments share.
    Of 22 LoKI functions called with a `DataGroup`, 2 work unchanged, 17 raise, and 3 return something else without an error.
  - Single-bank instruments have no good option.
    Either the return type of a key depends on the instrument, or they get groups with one entry and every notebook and test that reads a detector key changes, or every key and provider up to the merge gets a twin for the group, as `NeXusMultiComponent` is to `NeXusComponent`.
  - `NeXusComponent` is a `DataGroup` already, so "group over banks" needs a type of its own.
  - Each key holds all banks: 2.5 times the peak memory, and a move of one bank recomputes all.
- **Concatenate the banks at `RawDetector`**, as Bifrost does.
  LoKI's banks differ in shape, so they concatenate only when flattened to one pixel dimension, and what is per bank then needs a bank index inside the providers.
- **A type parameter for the bank**, as `MonitorType` for monitors.
  The set of banks becomes part of the types of each instrument, and the provider that sums has one argument per bank, so a subset of banks needs another provider.
- **`Pipeline.map` and `reduce`.**
  sciline ADR 0003 removes them.

## Consequences

Positive:

- No provider, notebook or test changes, at any instrument.
- The decision can be revisited: since no provider changes, a group inside the graph remains possible later.
  The reverse does not hold, since that design changes the return types of shared providers and everything that reads them.
- One bank's pixel × wavelength arrays exist at a time.
- What depends on one bank is recomputed for that bank only.
- A subset of banks is a shorter list.

Negative:

- The result over several banks is a function, not a `sciline.Pipeline`.
  It cannot be asked for an arbitrary key or drawn as one graph.
- Each technique writes its own function over banks.
  A generic one is deferred until two exist, as in sciline ADR 0003.
- Chunking needs an inner loop in that function.
- A bank merge in esslivedata needs a job that takes all detector streams and runs the per-bank stages before its `StreamProcessor`.
  For a bank that moves, this part repeats the context handling that `StreamProcessor` has.
  One job then pays the per-pixel cost of all banks, about 3.3 s per chunk for LoKI.
- Providers must not modify their inputs, since a stage holds values between calls.
  `_normalize` in esssans divides its numerator in place and has to change.
