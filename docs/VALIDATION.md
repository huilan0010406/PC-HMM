# Verification and limits

For the ten eye-movement fits, see [results by holdout split](VALIDATION.md#results-by-holdout-split), [Table 3](VALIDATION.md#table-3-prediction) and [Table 4](VALIDATION.md#table-4-behavioral-contrasts). The [access requirements](VALIDATION.md#what-readers-can-reproduce) distinguish the public checks from the analysis with authorized data.

The package targets the revised PC-HMM manuscript and supplementary material. The source tree preserves the historical import namespace. The 18 Python files under `AEC_ST_HHMM/model/` match the recorded revision protocol byte for byte. The baseline and evaluation modules are unchanged from the working project. [Core hashes](../reference/core_hashes.json) identify the source files that also match the archived protocol. Packaging changes include relative input paths, command-line entry points, optional local parent export, checks, plotting and data-access instructions.

## What was checked

| Check | Evidence |
|---|---|
| Source integrity | SHA256SUMS covers all distribution files except itself. It can be checked by passing `--verify` to `reproduce.py` in an unchanged extracted directory. |
| Installation and synthetic test | Built and installed the Python distribution offline with an existing build toolchain. Imported the installed package outside the source tree. The small synthetic M3 example and all 110 unit tests passed. |
| Main analyses | Recomputed the main and nested model summaries and paired simulation bootstrap comparisons at their original budgets. Rechecked the 900 M3 records shared by the main and nested analyses. Recomputed dimension summaries and paired contrasts. |
| Simulation lineage | Verified input regeneration for replication 1 in systematic heterogeneity and T3. The 216 diagnostic tasks matched their original design. The 150 time-mask and prior tasks are enumerated explicitly. Regenerated all 20 training and label file pairs for the pooling experiments and compared 40 files by SHA-256. |
| Figures | Redrew the plots for Figures 2, 3 and S1 and two additional diagnostic plots using the included data. Confirmed the corrected directions of the four Figure 2 comparisons. The Figure 4 code was tested separately with authorized parameters and images. |
| Eye analysis | [Refit PC-HMM on all ten holdout splits](VALIDATION.md#eye-movement-refits), rescored the archived MATLAB fits and recomputed the behavioral contrasts using the new probabilities and authorized workbooks. |

The primary checks used CPython 3.12.16 and NumPy 2.3.5. We tested plotting with CPython 3.12.7, NumPy 2.5.0 and Matplotlib 3.11.0. Platform and font differences may affect runtime and figure layout.

## Eye-movement refits

**All ten PC-HMM refits converged at the original iteration counts.** The refits reproduced every archived participant score, consensus probability, correspondence matrix entry and hard group label. The values in Tables 3 and 4 matched the revised manuscript at the reported precision.

### What was rerun

We extracted the code into an empty directory and regenerated the ten holdout masks from the authorized workbooks. All ten masks matched the originals byte for byte. We ran `eye.py` with the original seeds, the default full correspondence model (K = 2, H = 3) and three consensus initialization starts. Each fit started without saved PC-HMM estimates. We used the archived MATLAB parameters to **rescore** VBHEM with co-clustering. We did not retrain that comparator.

We compared each refit with the archived fit for the same split **before label alignment**. The 61 participants contributed one score, two consensus probabilities and one hard label per split. Each of the 120 sources contributed a 2 × 2 correspondence matrix per split.

| Quantity compared across ten splits | Values checked | Differences |
|---|---:|---:|
| Participant-level predictive scores | 610 | 0 |
| Consensus posterior probabilities | 1,220 | 0 |
| Correspondence matrix entries | 4,800 | 0 |
| Hard group labels | 610 | 0 |

For each split, we compared four CSV files covering scores, group probabilities and labels, correspondence matrices, and iteration histories. All 40 files matched their archived counterparts byte for byte. No label permutation was needed to match a refit to its original. For Figure 4, the parameters of all 240 parent HMMs exported for split 1 also matched the earlier recovery.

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

For VBHEM with co-clustering, all ten regenerated training inputs matched the original files. Rescoring changed 45 of 610 individual scores by at most 4.44 × 10⁻¹⁶ in absolute value. Both split-level endpoints were unchanged. The lower bound of the participant-averaged contrast differed from the archived value by 5.55 × 10⁻¹⁷. Both values round to 0.281.

We calculated PC-HMM minus VBHEM with co-clustering within each split. Both differences were positive in all ten splits. The intervals use 200,000 paired bootstrap resamples of the ten splits, with seeds 20260825 and 20260826 in table order.

| Endpoint | PC-HMM | VBHEM with co-clustering | Mean paired difference | 95% bootstrap interval |
|---|---:|---:|---:|---:|
| Participant-averaged LPD | 1.618 | 1.321 | 0.297 | [0.281, 0.312] |
| Pooled LPD | 1.600 | 1.303 | 0.298 | [0.281, 0.314] |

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

The refits used the original code archive with SHA-256 `01c37f28d9b2c5dc18898812408d878360065e0c9cf3b8ee0de1797593722f3a`. This distribution also includes updated documentation, licensing and citation information, packaging metadata and a new checksum manifest. Its ZIP checksum differs from that of the original audit input. All 106 Python files, both MATLAB wrappers, experimental settings and numerical reference tables are byte-identical to those in the audited archive.

Exact matches describe the audit run with CPython 3.12.16, NumPy 2.3.5, pandas 2.2.3 and openpyxl 3.1.5, with one numerical-library thread per process. Other platforms or library versions may yield small floating-point differences.

## What readers can reproduce

- **With this archive**, `python reproduce.py --verify --full` checks file integrity, replays the simulation summaries and paired bootstrap comparisons, reconstructs Table 3 from split summaries, and checks Table 4 effects, weighted contrasts and Holm adjustments from aggregate records. This command does not refit the eye models.
- **With authorized study data**, follow the [eye-movement workflow](EYE.md) to refit PC-HMM, recompute trial scores, align participant probabilities and repeat the behavioral resampling. The archive excludes individual records, workbooks, model checkpoints and photographs.
- **For the native comparison**, rescoring requires the saved comparator fits. A fresh fit requires MATLAB, the external EMHMM toolbox and the [native comparison setup](SIMULATIONS.md). The audit did not repeat the full simulation fitting grid or train the MATLAB comparator from scratch.
