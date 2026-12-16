# ADR 0003: One detector bank per pipeline, banks merged outside the graph

- Status: proposed
- Date: 2026-12

Discussion, prototypes and measurements: [#920](https://github.com/scipp/ess/issues/920).

## Context

LoKI needs one I(Q) over its nine detector banks, merged before normalization ([#763](https://github.com/scipp/ess/issues/763)).
A workflow processes one bank per pipeline today.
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

Two designs were prototyped for LoKI.
Both merge the banks at a *merge key*, an intermediate result such as the counts binned in Q, and compute the rest of the workflow once from the merged value:

```python
# Loop outside the graph: the pipeline is unchanged and runs once per bank.
parts = []
for bank in banks:
    workflow[NeXusDetectorName] = bank
    parts.append(workflow.compute(merge_key))
workflow[merge_key] = merge(parts)
workflow.compute(IntensityQ[SampleRun])

# Group inside the graph: every provider up to the merge key handles all banks.
workflow[NeXusDetectorNames] = banks
workflow.compute(RawDetector[SampleRun])  # scipp.DataGroup with one entry per bank
workflow.compute(IntensityQ[SampleRun])
```

| | Loop | Group |
|---|---|---|
| Providers that change | none | all between the detector name and the merge key, including the providers of ess.reduce for loading, positions and wavelength, which every instrument workflow uses |
| Run time | equal | equal |
| Pixel × wavelength arrays in memory | one bank at a time | all banks |
| Chunks and a merge in esslivedata | need more than is decided here | `StreamProcessor` as it is |

## Decision

The loop is chosen.
It adds code and changes no key and no provider, so existing code keeps working at every instrument and the decision can be revisited without a breaking change.
The group has neither property, see [Alternatives considered](#alternatives-considered).

### A pipeline processes one bank

Providers take and return the data of one bank, at every instrument.
`RawDetector[SampleRun]` stays a `DataArray` everywhere.

Banks of equal shape may still be concatenated into one detector, as Bifrost does with the `NeXusMulti*` keys.
The pipeline then sees one bank.

### A class in essreduce runs the loop

```python
workflow = loki.LokiWorkflow()
workflow[QBins] = ...  # configured as for one bank, without a bank name

merged = BankMerge(
    workflow,
    banks=('loki_detector_0', 'loki_detector_1'),
    inputs=(Filename[SampleRun],),      # keys whose values are given per call
    outputs=(IntensityQ[SampleRun],),
    accumulators=...,                   # from the technique, see below
)
merged.run({Filename[SampleRun]: 'run.nxs'})[IntensityQ[SampleRun]]
merged.compute_per_bank(RawDetector[SampleRun])  # DataGroup with one entry per bank
```

The names of the class and its methods are not part of this decision.
What is decided:

- **It is built from a configured `sciline.Pipeline`.**
  It does not create or configure a workflow, and the caller chooses `inputs` and `outputs`.
  Code that sets values by sciline key, such as a binding in essapps, therefore works with one bank and with several in the same way.
- **It has the interface of `sciline.Stage`**: `run`, `inputs`, `outputs` and `visualize`.
  Code that takes a stage can take it.
- **It is immutable.**
  `run` modifies nothing and may be called from several threads at once.
  To change a parameter, set it on the pipeline and build a new object.
- **Further features are read-only methods**, such as `compute_per_bank` above.

Inside, the loop is a `StreamProcessor` with the bank name as its dynamic key:

```python
processor = StreamProcessor(workflow, dynamic_keys=(NeXusDetectorName,), context_keys=inputs,
                            accumulators=accumulators, target_keys=outputs)

def run(values):
    p = processor.copy()  # accumulators and context of its own
    p.set_context(values)
    for bank in banks:
        p.accumulate({NeXusDetectorName: bank})
    return p.finalize()
```

The processor runs the unchanged workflow of one bank up to the merge keys, accumulates there, and computes the outputs from the accumulated values.
What depends on neither the bank nor the inputs is computed once, when the object is built.
This is a loop outside the graph as in [sciline ADR 0003](https://github.com/scipp/sciline/blob/main/docs/developer/adr/0003-replace-map-reduce-with-stages-outside-the-graph.md), and `StreamProcessor` is built from the stages described there.

### The technique supplies merge keys and accumulators

```python
# ess.sans
def iofq_over_banks(workflow, banks, *, inputs=(), outputs=(BackgroundSubtractedIofQ,)) -> BankMerge:
    accumulators = {BinnedQ[run, part]: ... for run in runs for part in parts}
    return BankMerge(workflow, banks, inputs=inputs, outputs=outputs, accumulators=accumulators)
```

A technique provides a function that returns the object, not a subclass.
What differs between techniques is data: the merge keys, their accumulators, and checks of the workflow.
The factories of `StreamProcessorWorkflow` in esslivedata follow the same pattern.

For SANS the banks are summed at `BinnedQ[RunType, IofQPart]`, before the monitor term, so that the variance of the monitor enters once.
`iofq_over_banks` in esssans replaces the function of the same name in [scipp/essapps#298](https://github.com/scipp/essapps/pull/298), which builds a stage per bank.

### Not decided: chunks and a merge in esslivedata

Both need the geometry and the denominator of a bank held across chunks.
The processor above does not hold them, since its one stage serves all banks.
The prototypes in [#920](https://github.com/scipp/ess/issues/920) used a `sciline.Stage` per bank in front of an unchanged `StreamProcessor`.
One bank per pipeline, and merge keys from the technique, hold for them as well.

## Alternatives considered

### Providers return a `DataGroup` over banks

This is the group above.
For it: one pipeline, any key holds all banks, and `StreamProcessor` handles chunks and a merge in esslivedata without change.

Against it: it changes what existing keys hold, in code that all instruments share.

```python
workflow.compute(RawDetector[SampleRun])                         # today, a DataArray
workflow.compute(RawDetector[SampleRun])['multiblade_detector']  # with a group, also at ESTIA
```

Instruments with one bank are affected in one of three ways:

| A detector key holds | Existing code | Cost |
|---|---|---|
| a group, always | breaks at every instrument | groups with one entry at instruments with one bank |
| a `DataArray` for one bank, a group for several | keeps working | every shared provider and every generic reader (esslivedata, widgets) handles both types |
| a `DataArray`, and a second key holds the group, as `NeXusMultiComponent` is to `NeXusComponent` | keeps working | every key and provider up to the merge key exists twice |

Only the first form keeps one type per key and one implementation per provider, and it is the form that breaks existing code.

It also cannot be taken back.
Once released, user code indexes results by bank name or reads the group keys.
Returning to one bank per pipeline is then a second breaking change of the same extent.
The loop is not bound in this way: removing or replacing a class affects its callers only.

Further points against it:

- The conversion cannot rely on errors to find what is left to do.
  Most providers on the LoKI path raise when called with a group, but some return something else without an error.
- `NeXusComponent` is a `DataGroup` already, so a group over banks needs a type of its own.
- Each key holds all banks, which costs peak memory.

### Other designs

- **A `sciline.Stage` per bank**, as `iofq_over_banks` in scipp/essapps#298.
  Each stage holds what depends on its bank only, so a call where only an input such as `QBins` changes recomputes less.
  The results are the same, so this is an optimization.
  It is not needed now: essapps calls with the run file as input, and everything per bank depends on that file, since the geometry is read from it.
  It costs code for building the stages, sharing values between them and summing, all of which `StreamProcessor` has.
- **A class per instrument that builds its own workflow.**
  Code that configures a `sciline.Pipeline` by key, such as essapps, could not use it.
- **Concatenate the banks at `RawDetector`**, as Bifrost does.
  The banks of LoKI and DREAM differ in shape, so they concatenate only when flattened to one pixel dimension.
  This removes the logical dimensions that masks refer to ([ADR 0001](0001-pixel-mask-file-format.md)), and what is per bank then needs a bank index inside the providers.
- **A type parameter for the bank**, as `MonitorType` for monitors.
  Every detector key gains a parameter, `RawDetector[SampleRun, BankType]`, which breaks existing code at every instrument.
  A subset of banks needs another summing provider, since that provider has one argument per bank.
- **`Pipeline.map` and `reduce`.**
  These also change no provider.
  sciline ADR 0003 replaces them with stages and removes them in the next major release of sciline, so new code should not depend on them.

## Consequences

Positive:

- Existing scripts, notebooks and tests keep working, at every instrument.
- The decision can be revisited.
  Since no key and no provider changes, each alternative remains possible later.
- One bank's pixel × wavelength arrays exist at a time.
- A subset of banks is a shorter tuple.
- A technique adds a function of a few lines.
  Building the stages, sharing values between them and accumulating are done by `StreamProcessor`.
- Scripts and essapps use the same object.

Negative:

- The result over several banks comes from an object next to the pipeline, not from a `sciline.Pipeline`.
  It can be drawn and asked for keys of all banks, but its `inputs` and `outputs` are fixed when it is built.
- Every call of `run` computes each bank in full, also when only an input changes that the banks do not depend on.
- Chunks and a merge in esslivedata need a stage per bank in addition.
- essreduce gains public API: the class, and on `StreamProcessor` a `copy` method and a `scheduler` argument.
  The latter is needed because sciline's default, the threaded dask scheduler, is slower for the NeXus loaders.
- Only SANS uses the class so far.
  It assumes that banks merge by accumulating at keys.
- Providers must not modify their inputs, since a `StreamProcessor` holds values between calls.
  `_normalize` in esssans divides its numerator in place and has to change.
