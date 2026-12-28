# Additional experiments

The aggregate analyses in `reproduce.py` are separate from the raw fitting commands below. The latter are expensive. Run the scripts from the repository root. Use a clean working copy, retain unsuccessful records and limit numerical library threads as described in [the simulation guide](SIMULATIONS.md).

## Time masks and child prior

```sh
python supplement.py plan
python supplement.py mnar --rep 4
python supplement.py prior --rep 4
```

These commands list the requested designs. Add `--fit` to a phase command to execute the selected replicate, or omit `--rep` and use `--fit` to execute every replicate in that phase. The mask experiment uses 30 datasets (replicates 4–33), and the child-prior experiment uses 20 (4–23). The first three replicates were pilot studies. Each dataset has three paired arms. The archived protocol in `reference/supplement/tasks.json` lists all 150 tasks. The refit command regenerates the inputs from the archived seeds and checks the normalized input hash. A new run recomputes each selected arm even when a matching fit was reused in the original experiment. It writes to `outputs/time_mask_and_prior/`.

## Other diagnostics

First regenerate the plan and verify training hashes, without any fitting.

```sh
python -m AEC_ST_HHMM.simulation.reviewer_revision_20261211 freeze
```

The fixed plan contains 216 tasks across six phases. The examples below run individual phases. The timing phase includes the external MATLAB comparator. The combined final validation requires a complete run.

```sh
python -m AEC_ST_HHMM.simulation.reviewer_revision_20261211 run --phase missing --jobs 1
python -m AEC_ST_HHMM.simulation.reviewer_revision_20261211 run --phase signals --jobs 1
python -m AEC_ST_HHMM.simulation.reviewer_revision_20261211 run --phase quality --jobs 1
```

Additional phase names are `prior`, `hierarchy` and `timing`. Use `--phase all` to process remaining tasks. Use `MATLAB_BIN` for the executable if it is outside the search path. The timing experiment requires the external toolbox and compatibility files described in the simulation guide. After the full plan has completed, use the following commands.

```sh
python -m AEC_ST_HHMM.simulation.reviewer_revision_20261211 summarize
python -m AEC_ST_HHMM.simulation.score_reviewer_missing_grid_20261211
```

The historical module names are retained for provenance. The outputs are under `outputs/diagnostics/`. The full-grid predictive score for whole-sequence missingness uses the parent models. The earlier sensitivity grids have different estimands. For Appendix D.2, `analysis/signals.py` contains the per-sequence Markov and marginal-density scoring functions. Checkpoint-based scripts are for locally generated, trusted files only.

## Known source labels and two-stage estimates

The included per-dataset records in `reference/pooling/` and `reference/joint/` support the statistical replay without MATLAB. The following optional route regenerates inputs and uses native estimates. It requires the separately obtained v0.80 toolbox, MATLAB and SciPy. The original environments used NumPy 2.3.5 for the known-label Python fit and 2.5.0 for the two-stage fit. Use separate environments for exact initialization checks. Hardware and library differences may affect strict hash checks.

```sh
python supplement.py prepare-pooling
```

This reconstructs 20 systematic-heterogeneity training datasets, without fitting. Source labels enter the known-label comparison only. To run the external independent and fully pooled fits, create `emhmm-toolbox/` as described in the simulation guide. Run the following in MATLAB from the project root.

```matlab
addpath(fullfile(pwd,'studies','pooling'))
local_vbem(1:20,4)
```

Validate the native fits, estimate partial pooling conditional on known source labels, and form paired summaries.

```sh
python studies/pooling/convert_vb.py 1 20
python studies/pooling/local_pc.py 1 20 1
python studies/pooling/score.py 1 20 1
python studies/pooling/summarize.py
```

For two-stage estimation keep the 288 independently estimated child factors per replicate fixed up to within-model state permutations. The script compares the initializations to the distributed M3 records. It validates the first dataset and checks invariance to independent relabeling before proceeding.

```sh
python studies/joint/core.py
python studies/joint/stage1.py 1 1
python studies/joint/two_stage.py 1 1 1
python studies/joint/two_stage.py relabel
python studies/joint/validate.py 1 1
python studies/joint/pilot.py
python studies/joint/stage1.py 2 20
python studies/joint/two_stage.py 2 20 1
python studies/joint/validate.py 2 20
python studies/joint/summaries.py
```

These scripts reconstruct the upstream synthetic data and refer to archived joint M3 rows by scenario and replicate. They do not require the authors' historical binary checkpoints. The native MAT files are needed for the second stage. Preserve the complete first-stage output until validation finishes. These external fit steps have not been rerun as part of packaging.

## Archived checks

Run `python reproduce.py --verify --full` for the [complete map](REPRODUCIBILITY.md). Table S4 reports means and sample SDs across 30 datasets per arm, using 90 records. Table S5 uses 40 fits and the same 288-cell test grid for all four conditions of each replicate. Its paired contrasts use seed 20261212. The separate signal and prior contrasts follow the archived draw order with seed 20261211. Both use 20,000 paired resamples.

For Table S6, first difference the procedures within each dataset, then take the median SSKL difference and mean LPD difference. The known-label comparison uses overall child results across lengths 10, 35 and 100. The two-stage comparison uses parent SSKL. Each study uses 20,000 paired resamples, with seeds 2026122204 and 271828 respectively. For Table S7, median times use three independent runs per setting and method, with dataset seeds 76000001–76000003. Replaying these records describes historical runtimes.

The child-prior grid uses seeds 62010004–62010023. The correspondence-row concentration grid uses 62010001–62010010. Seven training datasets occur in both grids. Simulations in the older `reference/prior/` directory are additional diagnostics. The child-prior comparison in the article uses `reference/supplement/prior/`.
