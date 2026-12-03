# ADR 0002: One detector bank per pipeline, banks merged outside the graph

- Status: proposed
- Date: 2026-12

Discussion, prototypes and measurements: [#920](https://github.com/scipp/ess/issues/920).

## Context

LoKI needs one I(Q) over its nine detector banks, merged before normalization ([#763](https://github.com/scipp/ess/issues/763)).
Workflows process one bank per pipeline today.
`NeXusDetectorName` selects the bank, and every detector key holds the data of that bank:

```python
workflow[NeXusDetectorName] = 'loki_detector_0'
workflow.compute(RawDetector[SampleRun])  # scipp.DataArray of one bank
```

Scripts, notebooks and tests read these keys at every instrument, as do esslivedata and essapps.
Part of this code belongs to users and is not visible to us.

LoKI is not the only instrument with several banks:

| Instrument | Banks | Handled today by |
|---|---|---|
| LoKI | nine, of different shape | one pipeline per bank |
| DREAM | mantle, two endcaps, high-resolution, SANS, of different shape | one pipeline per bank |
| NMX | three | a loop over pipelines in `executables.py`, which returns a `DataGroup` over banks |
| BEER | north and south, of equal shape | the McStas loader, which concatenates them into one detector |
| MAGIC | two | nothing yet, the workflow has no reduction providers |
| Bifrost | 45 triplets of equal shape | the `NeXusMulti*` keys, concatenated into one detector at `EmptyDetector` |

Two further needs may follow, and neither is decided: reducing large files in chunks of wallclock time, and an output merged over banks in esslivedata.

Two designs were prototyped for LoKI:

- **Loop outside the graph.**
  Each bank runs the unchanged workflow up to a merge key.
  A function merges the banks and computes the result from the merged value.
- **Group inside the graph.**
  Providers return a `scipp.DataGroup` over banks, and a provider merges them at the merge key.
  The result stays one `sciline.Pipeline`.

The prototypes showed:

- The loop changes no provider.
  The group changes every provider between the detector name and the merge key.
  For a merge after the wavelength conversion this includes the providers of ess.reduce for loading, positions and wavelength, which are part of every instrument workflow.
- Run time is equal.
- The loop holds the pixel × wavelength arrays of one bank at a time, the group those of all banks.
- When one bank moves, the loop recomputes that bank, the group all banks.
- For chunks and for a merge in esslivedata, the group works with `StreamProcessor` as it is.
  The loop needs a driver around it.

## Decision

The loop is chosen.
It adds a function and changes no key and no provider, so existing code keeps working at every instrument and the decision can be revisited without a breaking change.
The group does not have these two properties, see [Alternatives considered](#alternatives-considered).

1. **A pipeline processes one detector bank.**
   Providers take and return the data of one bank, at every instrument.
   `RawDetector[SampleRun]` is a `DataArray` everywhere.

2. **A result over several banks is computed by a function outside the graph**, built from `sciline.Stage` as described in [sciline ADR 0003](https://github.com/scipp/sciline/blob/main/docs/developer/adr/0003-replace-map-reduce-with-stages-outside-the-graph.md):

   ```python
   stages = {bank: sciline.Stage(with_bank(workflow, bank), inputs=inputs, outputs=merge_keys)
             for bank in banks}
   final = sciline.Stage(workflow, inputs=(*inputs, *merge_keys), outputs=outputs)

   def run(values):
       merged = merge(stage.run(values) for stage in stages.values())
       return final.run({**values, **merged})
   ```

   Each stage holds what depends on its bank only, such as geometry and the denominator.
   Values that do not depend on the bank are computed once and passed to every stage.

   `ess.reduce.streaming.StreamProcessor` has the same structure: stages that run per iteration, a sum, and a final stage.
   It has one stage for all chunks, since chunks differ only in their data.
   Banks differ in geometry and normalization, so here each bank has a stage of its own.

3. **The merge key and the merge operation belong to the technique.**
   For SANS the banks are summed at `BinnedQ[RunType, IofQPart]`, before the monitor term, so that the variance of the monitor enters once.
   The first implementation is `iofq_over_banks` ([scipp/essapps#298](https://github.com/scipp/essapps/pull/298)), to be moved to esssans.

4. **Intermediates of several banks come from a helper** that runs a stage cut at `NeXusDetectorName` per bank and returns a `DataGroup` over banks.

5. **Chunking and a merge in esslivedata are not built now.**
   Both were prototyped on top of the per-bank stages and need no change to this decision:
   - Chunks: the stage of a bank takes the events (`NeXusData[NXdetector, RunType]`) as its per-call input, and an inner loop sums the contributions of the chunks.
     `TimeInterval[RunType]` cannot be the chunk key, since geometry and the monitor term depend on it.
   - esslivedata: the per-bank stages reduce each chunk to the merge key, and an unchanged `StreamProcessor` takes that key as its dynamic key.
     The sum of the denominators over banks is a context key, updated when a bank moves.

6. **Banks of equal shape may still be concatenated into one detector.**
   Bifrost does this with the `NeXusMulti*` keys, which stay as they are.
   The pipeline then sees one bank, so this does not conflict with item 1.

## Alternatives considered

- **Providers return a `DataGroup` over banks** (the group above).
  For it: one pipeline, any key holds all banks, and `StreamProcessor` handles chunks and a merge in esslivedata without change.
  Against:
  - It changes what existing keys hold, in code that all instruments share.
    Instruments with one bank are affected as well, in one of three ways:

    | A detector key holds | Existing code | Cost |
    |---|---|---|
    | a group, always | breaks at every instrument: `workflow.compute(RawDetector[SampleRun])['multiblade_detector']` | groups with one entry at instruments with one bank |
    | a `DataArray` for one bank, a group for several | keeps working | every shared provider and every generic reader (esslivedata, widgets) handles both types |
    | a `DataArray`, and a second key holds the group, as `NeXusMultiComponent` is to `NeXusComponent` | keeps working | every key and provider up to the merge key exists twice |

    Only the first form keeps one type per key and one implementation per provider, and it is the form that breaks existing code.
  - It cannot be taken back.
    Once released, user code indexes results by bank name or reads the group keys.
    Returning to one bank per pipeline is then a second breaking change of the same extent.
    The loop is not bound in this way: removing or replacing a function affects its callers only.
  - The conversion cannot rely on errors to find what is left to do.
    Most providers on the LoKI path raise when called with a group, but some return something else without an error.
  - `NeXusComponent` is a `DataGroup` already, so a group over banks needs a type of its own.
  - Each key holds all banks, which costs peak memory and recomputes all banks when one of them moves.
- **`StreamProcessor` with the bank name as its dynamic key.**

  ```python
  processor = StreamProcessor(workflow, dynamic_keys=(NeXusDetectorName,),
                              accumulators=merge_keys, target_keys=outputs)
  for bank in banks:
      processor.accumulate({NeXusDetectorName: bank})
  result = processor.finalize()
  ```

  This is also a loop outside the graph and changes no provider.
  For one pass over the banks of LoKI it gives the same result in the same time.
  It has one stage for all banks, so it holds nothing that depends on the bank:
  - A call where only a parameter such as `QBins` changes recomputes every bank in full.
    With a stage per bank, the geometry and the Q conversion of the denominator are kept.
  - The accumulators hold the sum over banks only.
    When one bank moves, all banks are computed again.
  - Chunks and a merge in esslivedata need the bank's values held across chunks (item 5).
    With the bank name and the events both dynamic, they are recomputed for every chunk.

  A function for a technique that needs none of this may be written this way.
- **Concatenate the banks at `RawDetector`**, as Bifrost does.
  The banks of LoKI and DREAM differ in shape, so they concatenate only when flattened to one pixel dimension.
  This removes the logical dimensions that masks refer to ([ADR 0001](0001-pixel-mask-file-format.md)), and what is per bank then needs a bank index inside the providers.
- **A type parameter for the bank**, as `MonitorType` for monitors.
  Every detector key gains a parameter, `RawDetector[SampleRun, BankType]`, which breaks existing code at every instrument.
  The set of banks becomes part of the types of each instrument, and the provider that sums has one argument per bank, so a subset of banks needs another provider.
- **`Pipeline.map` and `reduce`.**
  These also change no provider.
  sciline ADR 0003 replaces them with stages and removes them in the next major release of sciline, so new code should not depend on them.

## Consequences

Positive:

- Existing scripts, notebooks and tests keep working, at every instrument.
- The decision can be revisited.
  Since no key and no provider changes, each alternative remains possible later.
- One bank's pixel × wavelength arrays exist at a time.
- What depends on one bank is recomputed for that bank only.
- A subset of banks is a shorter list.

Negative:

- The result over several banks is a function, not a `sciline.Pipeline`.
  It cannot be asked for an arbitrary key or drawn as one graph.
- Each technique writes its own function over banks.
  A generic one is deferred until two exist, as in sciline ADR 0003.
- Chunking needs an inner loop in that function.
- A merge in esslivedata needs a job that takes all detector streams and runs the per-bank stages before its `StreamProcessor`.
  For a bank that moves, this part repeats the context handling that `StreamProcessor` has.
  One job then pays the per-pixel cost of all banks for every chunk.
- Providers must not modify their inputs, since a stage holds values between calls.
  `_normalize` in esssans divides its numerator in place and has to change.
