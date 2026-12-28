# Verification and limits

For the ten eye-movement fits, see [results by holdout split](VALIDATION.md#results-by-holdout-split), [Table 3](VALIDATION.md#table-3-prediction) and [Table 4](VALIDATION.md#table-4-behavioral-contrasts). The [access requirements](VALIDATION.md#what-readers-can-reproduce) distinguish the public checks from the analysis with authorized data.

The package targets the revised PC-HMM manuscript and supplementary material. The source tree preserves the historical import namespace. The 18 Python files under `AEC_ST_HHMM/model/` match the recorded revision protocol byte for byte. The baseline and evaluation modules are unchanged from the working project. [Core hashes](../reference/core_hashes.json) identify the source files that also match the archived protocol. Packaging changes include relative input paths, command-line entry points, optional local parent export, checks, plotting and data-access instructions.

## What was checked

| Check | Evidence |
|---|---|
| Source integrity | SHA256SUMS covers all distribution files except itself. It can be checked by passing `--verify` to `reproduce.py` in an unchanged extracted directory. |
| Environment and tests | Installed the pinned NumPy and optional dependencies in an isolated CPython 3.12 environment. The synthetic demo and 123 tests passed, including display invariance and paired-score checks. |
| Main analyses | Recomputed the main, nested and dimension comparisons, including paired simulation intervals. Verified 900 shared M3 rows and 2,100 matched sets of four nested fits. |
| Simulation lineage | Regenerated the training data for replication 1 of systematic heterogeneity and T3. The M3 refit on the former stopped at iteration 52. Both ARIs matched and absolute LPD and SSKL differences were below 3 × 10⁻¹². Checked the 216-task diagnostic plan, 150 time-mask and prior tasks, and 20 pooling inputs. |
| Supplement | Recomputed S1–S7 from records, including the paired dataset intervals for S6 and medians from all 36 recorded runs for S7. The numerical counterexample has three factorizations of the same two-source joint distribution. |
| Figures | Checked Figure 2 directions, the distributions in Figure 3 and all five matrices in S1. Rebuilt Figure 4 from both saved split-one exports and the authorized photos. |
| Eye analysis | Recreated the ten masks, aggregated both methods' stored scores and recomputed Table 4 from the workbooks and ten aligned fits. Only aggregate records are distributed. |

The current checks used CPython 3.12.7, NumPy 2.3.5 and Matplotlib 3.11.0. The reference Figure 4 rendering used NumPy 2.5.0 and Pillow 12.0.0 with a different JPEG library. It matched the source rendering pixel for pixel in that environment. With Pillow 13.0.0 and libjpeg-turbo the PDF drawing commands matched and raster differences were confined to the photographs. The state labels, 12 two-standard-deviation ellipses, matrices and arrows passed the same checks. Panel (d) clips the top of the S3 contour at the original image boundary.

## Eye-movement refits

**All ten PC-HMM refits converged at the original iteration counts.** The refits reproduced every archived participant score, consensus probability, correspondence matrix entry and hard group label. The values in Tables 3 and 4 matched the revised manuscript at the reported precision.

### What was rerun

The following refit evidence predates the reporting update. The current checks reuse these saved results. The estimator and fitting budgets are unchanged.

We extracted the code into an empty directory and regenerated the ten holdout masks from the authorized workbooks. All ten masks matched the originals byte for byte. We ran `eye.py` with the original seeds, the default full correspondence model (K = 2, H = 3) and three consensus initialization starts. Each fit started without saved PC-HMM estimates. We used the archived MATLAB parameters to **rescore** VBHEM with co-clustering. We did not retrain that comparator.

We compared each refit with the archived fit for the same split **before label alignment**. The 61 participants contributed one score, two consensus probabilities and one hard label per split. Each of the 120 sources contributed a 2 × 2 correspondence matrix per split.

| Quantity compared across ten splits | Values checked | Differences |
|---|---:|---:|
| Participant-level predictive scores | 610 | 0 |
| Consensus posterior probabilities | 1,220 | 0 |
| Correspondence matrix entries | 4,800 | 0 |
| Hard group labels | 610 | 0 |

For each split, we compared four CSV files covering scores, group probabilities and labels, correspondence matrices, and iteration histories. All 40 files matched their archived counterparts byte for byte. No label permutation was needed to match a refit to its original. For the Figure 4 input, the parameters of all 240 parent HMMs exported for split 1 also matched the earlier recovery.

### Results by holdout split

The last two columns report held-out log predictive density (LPD) per fixation. The participant-averaged endpoint gives each participant equal weight. The pooled endpoint gives each held-out fixation equal weight. The [archived split summaries](../reference/eye/paired_replication_results.csv) retain the unrounded scores.

| Split | Mask seed | Fit seed | Iterations | Held-out fixations | Participant-averaged LPD | Pooled LPD |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20260814 | 20260815 | 106 | 19,303 | 1.632474766 | 1.613844548 |
| 2 | 20260815 | 20260816 | 157 | 19,399 | 1.608147117 | 1.585592101 |
| 3 | 20260816 | 20260817 | 261 | 19,536 | 1.630165995 | 1.617471196 |
| 4 | 20260817 | 20260818 | 226 | 19,384 | 1.637586644 | 1.617828486 |
| 5 | 20260818 | 20260819 | 117 | 19,443 | 1.567283245 | 1.552782712 |
| 6 | 20260819 | 20260820 | 76 | 19,593 | 1.575633718 | 1.555522813 |
| 7 | 20260820 | 20260821 | 218 | 19,452 | 1.598113622 | 1.581854894 |
| 8 | 20260821 | 20260822 | 95 | 19,548 | 1.654213563 | 1.638805086 |
| 9 | 20260822 | 20260823 | 87 | 19,445 | 1.641548917 | 1.625134218 |
| 10 | 20260823 | 20260824 | 140 | 19,321 | 1.632036020 | 1.614901740 |

### Table 3. Prediction

For VBHEM with co-clustering, all ten regenerated training inputs matched the original files. Rescoring changed 45 of 610 individual scores by at most 4.44 × 10⁻¹⁶ in absolute value. Both split-level endpoints were unchanged.

For each endpoint, the unit of the paired contrast is one holdout split. Both differences were positive on all ten splits. The SD uses the ten unrounded PC-HMM minus VBHEM differences and divisor nine.

| Endpoint | PC-HMM | VBHEM with co-clustering | Mean paired difference | Sample SD |
|---|---:|---:|---:|---:|
| Participant-averaged LPD | 1.618 | 1.321 | 0.297 | 0.027 |
| Pooled LPD | 1.600 | 1.303 | 0.298 | 0.028 |

All 100 adjusted Rand indices matched the [archived comparisons](../reference/eye/label_stability_pairs.csv). These comprise 45 pairs of splits within each method and ten comparisons between methods on the same split.

### Table 4. Behavioral contrasts

For the behavioral analysis, we aligned the two groups across splits using within-trial gaze dispersion. We averaged each participant's ten aligned probabilities and assigned participants with an exploratory probability of at least 0.5 to the exploratory group. The final groups comprised 27 focused and 34 exploratory participants. All 61 assignments matched the archive. The recognition analysis excluded the verified surplus hit and used 14,640 original trials.

The table gives means and sample standard deviations. Cohen's *d* uses the exploratory mean minus the focused mean divided by the pooled sample standard deviation. The 95% percentile intervals for *d* use 20,000 within-group bootstrap resamples.

| Outcome | Focused (n = 27) | Exploratory (n = 34) | Cohen's *d* | 95% CI for *d* |
|---|---:|---:|---:|---:|
| Fixations per trial | 12.76 (1.93) | 13.93 (1.55) | 0.68 | [0.16, 1.29] |
| Saccade distance (pixels) | 79.49 (14.16) | 89.38 (16.48) | 0.64 | [0.15, 1.23] |
| Scene-recognition sensitivity (d′) | 0.85 (0.61) | 1.18 (0.40) | 0.65 | [0.16, 1.14] |
| Congruent Flanker accuracy (%) | 99.81 (0.67) | 98.75 (2.15) | -0.64 | [-0.97, -0.28] |

For all four outcomes, the effect sizes, intervals and permutation counts matched the corrected analysis. With 20,000 two-sided permutations per outcome and Holm adjustment across the four outcomes, each adjusted *p* was 0.04580 (0.046 as reported). Extending the same streams to 200,000 and 1,000,000 permutations gave 0.04406 and 0.04433, respectively. These longer runs assessed Monte Carlo variability. The [behavioral analysis guide](EYE.md#corrected-table-4) gives the seeds and counting rule.

Weighting by the mean posterior probabilities preserved all four contrast directions. The absolute percentage change in contrast magnitude ranged from 1.46% to 4.13% relative to hard assignment. All 40 contrasts weighted separately by split retained their directions. The implementation uses the exploratory probability and its complement. Its contrasts differed from the original two-column calculation by less than 4.13 × 10⁻¹³ in absolute value. Applying the original summation to both columns of the new fits reproduced the archived weighted contrasts exactly.

### Source and environment

The [version record](../reference/eye/source_versions.json) preserves the two hashes for `AEC_ST_HHMM/model/inference.py`. The historical eye-study manifest records an earlier file. The current file matches the version used to recover the split 1 parents and to run all ten refits. The historical manifest remains unchanged. The comparisons above test the fitted outputs directly.

The earlier refit archive had SHA-256 `01c37f28d9b2c5dc18898812408d878360065e0c9cf3b8ee0de1797593722f3a`. The current version updates plotting, reporting, documentation, tests and aggregate records. Original fit records and all estimator modules are unchanged.

Exact matches describe the audit run with CPython 3.12.16, NumPy 2.3.5, pandas 2.2.3 and openpyxl 3.1.5, with one numerical-library thread per process. Other platforms or library versions may yield small floating-point differences.

## What readers can reproduce

- **With this archive**, `python reproduce.py --verify --full` checks file integrity, replays the simulation summaries and paired bootstrap comparisons, reconstructs Table 3 from split summaries, and checks Table 4 effects, weighted contrasts and Holm adjustments from aggregate records. This command does not refit the eye models.
- **With authorized study data**, follow the [eye-movement workflow](EYE.md) to refit PC-HMM, recompute trial scores, align participant probabilities and repeat the behavioral resampling. The archive excludes individual records, workbooks, model checkpoints and photographs.
- **For the native comparison**, rescoring requires the saved comparator fits. A fresh fit requires MATLAB, the external EMHMM toolbox and the [native comparison setup](SIMULATIONS.md). The audit did not repeat the full simulation fitting grid or train the MATLAB comparator from scratch.
