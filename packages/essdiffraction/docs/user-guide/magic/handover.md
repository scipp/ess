# Run the MAGIC workflow notebook

Use the `codex/magic-nexus-raw-detector` branch to explore one detector bank at
one setting. Bring a CODA acquisition for raw events or a merged PSC154 simulation
for wavelength and Q. The notebook reads the file in place.

## Get the branch

If you already have this branch checked out, start at **Launch JupyterLab**.
For a fresh checkout, place the supplied `magic-event-workflow.bundle` in your
current directory and run the following. The full clone provides the base commit
for the small branch bundle.

```sh
git clone https://github.com/scipp/ess.git
cd ess
git fetch ../magic-event-workflow.bundle refs/heads/codex/magic-nexus-raw-detector
git switch -c codex/magic-nexus-raw-detector FETCH_HEAD
```

## Launch JupyterLab

From the repository root, use `uv` to install this checkout and JupyterLab
into the same Python environment.

```sh
uv venv --python 3.12
uv pip install --python .venv --editable ./packages/essdiffraction jupyterlab
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or
`.venv\Scripts\Activate.ps1` in Windows PowerShell. Launch the notebook from
that shell.

```sh
python -m jupyterlab packages/essdiffraction/docs/user-guide/magic/event-workflow.ipynb
```

## First run

1. In the first code cell, set `filename` to your own NeXus file. You can also
   set the environment variable `MAGIC_NEXUS_FILE` before starting JupyterLab.
2. Start with setting 0 and bank A. For **CODA**, keep `psc154 = False` to
   inspect counts, detector positions and recorded event times. For a **merged
   PSC154 simulation**, set `psc154 = True` to also plot wavelength and |Q|.
   Leave `ub` and `reflection` at `None` on the first run.
3. Choose **Kernel → Restart Kernel and Run All Cells**. Use the setting table
   to select another setting or switch to bank B in the first cell and rerun.
   To try the crystal steps, supply a UB matrix for that setting and, for
   reflection assignment, the peak widths and integration radii.

## What to report

Start with one setting you can also inspect in Mantid. Record the branch
revision (`git rev-parse --short HEAD`), run identifier, setting index, bank
and raw event count. For PSC154, include the number of events in the Q band.
If something differs, give one pixel or reflection and the values from both
workflows. The [open questions](open-questions.md) list the calibration and
reference measurements that would help interpret those differences.
