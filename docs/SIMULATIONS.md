# Simulation protocol

## Restore a dataset

```sh
python refit.py --setting systematic_heterogeneity --rep 1
python refit.py --setting T3 --rep 1
```

Both commands regenerate the synthetic training arrays in memory and check the normalized input SHA-256 against the four archived model records. They do not fit a model. Some combinations of NumPy and numerical libraries can lead to a checksum difference. Preserve the archived reference and investigate the environment in that case.

Add `--fit` for a new fit. These commands may be slow. Each writes a new CSV under `outputs/refits/` and refuses to replace an existing result.

```sh
python refit.py --setting systematic_heterogeneity --rep 1 --model M3 --fit
python refit.py --setting systematic_heterogeneity --rep 1 --model BCC --fit
```

For repeated runs, use a fresh output directory and retain the seed, software versions, convergence flags and all failures. On systems that support them set the following thread limits before starting the interpreter.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
```

## Formal grids

The main design is N = 72, S = 4, K = 3, H = 2 and observation dimension 2. Replications are numbered 1–300. For high consensus, systematic heterogeneity and unequal length with missingness the seeds are 62000000, 62010000 and 62020000 plus replication number. The T0–T3 controls use 64000000 plus replication number. See `reference/nested/nested_correspondence_manifest.json` and `AEC_ST_HHMM/simulation/submission_protocol.py`.

The following commands launch large workloads. They are optional for checking the supplied reference results. Increase the worker count only when memory and CPU resources permit.

```sh
python -m AEC_ST_HHMM.simulation.run_nested_correspondence_ablation --output-root outputs/nested --study all --n-reps 300 --formal --jobs 1
python -m AEC_ST_HHMM.simulation.analyze_nested_correspondence_ablation --output-root outputs/nested --bootstrap-samples 200000 --seed 20260908
python -m AEC_ST_HHMM.simulation.run_dimension_scaling_supplement --study misspecification --output-dir outputs/dimension --jobs 1
python -m AEC_ST_HHMM.simulation.run_dimension_scaling_supplement --study scaling --output-dir outputs/dimension --jobs 1
python -m AEC_ST_HHMM.simulation.analyze_dimension_scaling_supplement --input-dir outputs/dimension --output-dir outputs/dimension/analysis
python -m AEC_ST_HHMM.simulation.run_m3_correspondence_diagnostics --archive reference/nested --output outputs/controlled
```

The nested analysis uses seed 20260908 for the three main settings and 20260909 for the four controls. The paired bootstrap uses the same replicate for both models. The main paired comparison uses 200,000 resamples and seed 20260809. Full replay uses the original routines on the included CSV records and leaves those records unchanged.

The main rows can also be recomputed one dataset at a time with `refit.py` using M3 and BCC. The historical `run_formal_experiments` module contains a separate Python benchmark. Its Python co-clustering routine cannot stand in for the native MATLAB results. For the formal three-method replay use `python reproduce.py --full`.

## External VBHEM with co-clustering

The formal comparator uses the EMHMM toolbox v0.80. Obtain that toolbox, MATLAB with the required parallel facilities, and compatible native builds independently. Use a local directory named `emhmm-toolbox` under the project root for the optional supplementary workflows. Project wrappers are supplied in `AEC_ST_HHMM/matlab`. External compatibility code and compiled MEX files are excluded. If needed, supply matching versions of the toolbox functions `inivb_vhemco` and `find_degenerate_outliers` in `vbhem_compat` and native builds in `vbhem_compat_mex` alongside the wrapper. Historical runs used MATLAB R2024a. Confirm the functions resolved by MATLAB before running the large grids.

```sh
python -m AEC_ST_HHMM.simulation.matlab_emhmm_bridge export --replication-start 1 --replication-end 300 --output-dir outputs/matlab_inputs
```

In MATLAB, from the source root, with the prerequisites available, run

```matlab
addpath(fullfile(pwd,'AEC_ST_HHMM','matlab'))
run_original_vbhem_batch(fullfile(pwd,'outputs','matlab_inputs'), fullfile(pwd,'outputs','matlab_outputs'), fullfile(pwd,'emhmm-toolbox'), fullfile(pwd,'AEC_ST_HHMM','matlab','vbhem_compat_mex'), 100, 50, Inf, 4)
```

Then evaluate the outputs in the same order.

```sh
python -m AEC_ST_HHMM.simulation.matlab_emhmm_bridge evaluate --replication-start 1 --replication-end 300 --matlab-output-dir outputs/matlab_outputs --output-csv outputs/matlab_raw.csv
```

The final estimator is `vbhem_cocluster`. The older VHEM procedure participates in the documented initialization. The included comparator summaries allow numerical checks without the native software. The distribution check did not attempt to rebuild the external toolbox or rerun the full native fitting pipeline.

## Design checks

The unrestricted M3 fits in the main simulations use a single consensus start and ten initial HMM iterations. The eye application uses three consensus starts and five initial HMM iterations. In both applications each outer iteration uses two child updates followed by a final state pass. The preliminary consensus weight is 4 max(0, 1 − n/40) at outer iteration n. The convergence check starts at iteration 40 and requires five consecutive stable iterations. Simulation fits use fixed damping 0.5 and check the undamped proposal. The eye study uses adaptive damping. See [the implementation](../AEC_ST_HHMM/model/variational_inference.py) and [eye configuration](../AEC_ST_HHMM/real_data/run_peter_original_apc_only.py).

[The derived dataset index](../reference/nested/dataset_index.csv) joins 2,100 distinct setting–replication pairs to the shared protocol identifier. Each row gives the normalized training checksum and seed shared by M0–M3. The archived field `fit_seed_checksum` contains the integer seed. The [manifest](../reference/nested/nested_correspondence_manifest.json) holds the common configuration and identifies the varying correspondence restriction. The index adds a lookup without changing the original records.

The five dimension fits per dataset use seed 67000000 plus the replicate number. Minimum consensus mass is the minimum mean posterior membership over groups. Minimum parent-state occupancy uses forward–backward counts under each parent, weighted by the corresponding source memberships, normalized within that parent and minimized over sources, parents and states. The reported values average these minima over 30 datasets.
