# Reproduction guide

Run commands from the repository root after [installation](../README.md#installation). The table uses the numbers in the compiled article. LaTeX labels and output stems identify the items independently of their numbers. Inputs below are relative to [reference](../reference/) unless a private path is shown. Numerical outputs go to `outputs/tables/` and public plots to `outputs/figures/`.

| Route | Inputs and scope |
|---|---|
| A | Recalculate statistics from the public records. No model fitting. |
| B | Regenerate simulated data and refit from seeds. See [simulation commands](SIMULATIONS.md). |
| C | Draw a figure from stored summaries or model parameters. |
| D | Use authorized eye and behavioral records for subject-level analyses or refits. |
| E | Use external software, including MATLAB and the EMHMM toolbox for the original comparator. |

## Main article

| Item and LaTeX label | Description | Command | Inputs | Output | Access and validation |
|---|---|---|---|---|---|
| Figure 1 · `fig:model` | Conditional dependencies | Compile the article with LaTeX | Inline TikZ | Diagram in article | Checked in the compiled article. Article source is separate. |
| Figure 2 · `fig:nested-overview` | Main and control ARI, ARI gains and MAE reductions | `python figures.py` | `nested/results/` summaries and truth contrasts | `nested_correspondence_overview.pdf` | C, public. Checked 28 means and four paired intervals. |
| Figure 3 · `fig:partition-stability` | Agreement between participant partitions | `python figures.py` | `eye/label_stability_pairs.csv` | `peter_label_stability.pdf` | C, public. Checked pair IDs, medians, quartiles and ranges. |
| Figure 4 · `fig:gaze-hmms` | Scene-specific parent HMMs, correspondence and transitions | [Render command](EYE.md#figure-4) | `private/formal/apc/rep_01/parents.npz`, two images | `private/figures/figure4_parent_hmms_2sigma_scene_labels.pdf` | C, requires authorization. Checked against two stored exports and the article. |
| Table 1 · `tab:main-sim` | Three methods in three main scenarios | `python reproduce.py --verify` | `main/main_raw.csv` | `table1.csv` | A, public. Checked all estimates, SDs and SSKL denominators. B and E for fresh fits. |
| Table 2 · `tab:dimension-sensitivity` | Sensitivity to fitted K and H | `python reproduce.py --verify` | `dimension/dimension_misspecification_raw.csv` | `dimension_misspecification_summary.csv` | A, public. All 150 valid fits included, 142 met the stopping criteria. |
| Table 3 · `tab:eye-prediction` | Paired LPD per fixation | `python reproduce.py --verify` | `eye/paired_replication_results.csv` | `table3.csv` | A, public. Ten shared splits, mean and sample SD of differences. D and E for new fits. |
| Table 4 · `tab:eye-behavior` | Gaze and behavioral contrasts | `python reproduce.py --verify` | `eye/Table4*.csv` | `table4.csv`, `table4_from_counts.csv`, `table4_weighting.csv` | A, public. Rechecked effects, Holm and aggregate weighting. Group summaries and intervals are archived. [D](EYE.md#corrected-table-4) regenerates them. |

The [plotting code](../figures.py) writes `outputs/plot_data/nested_correspondence_overview_data.csv`. Two optional plots for the main and dimension distributions are stored in `outputs/figures/diagnostics/`. They have no article figure numbers. The [gaze renderer](../analysis/gaze_parents.py) uses the saved parent identities for state matching before assigning scene-specific display labels. [The scene summary](../analysis/scene_preferences.py) uses the two unrounded rows of each fitted matrix.

## Supplementary Material

| Item and LaTeX label | Description | Command | Inputs | Output | Access and validation |
|---|---|---|---|---|---|
| Figure S1 · `fig:s-orientation` | Generating and aligned correspondence matrices | `python figures.py` | `nested/results/nested_correspondence_replications.csv` | `nested_correspondence_matrix_audit.pdf` | C, public. Checked source 1, replication 1 under systematic heterogeneity. |
| Table S1 · `tab:s-existing` | M0–M3 in the three main settings | `python reproduce.py --verify` | `nested/results/nested_correspondence_replications.csv` | `nested_correspondence_summary.csv` | A, public. All 3,600 fits and 12 summaries. |
| Table S2 · `tab:s-truth` | M0–M3 under T0–T3 | `python reproduce.py --verify` | `nested/results/nested_truth_replications.csv` | `nested_truth_summary.csv` | A, public. All 4,800 fits and 16 summaries. |
| Table S3 · `tab:s-correspondence` | Correspondence MAE given G and Z | `python reproduce.py --verify` | `controlled/known_GZ_conjugate_replications.csv` | `known_GZ_conjugate.csv` | A, public. M1–M3 overall, diagonal and off-diagonal means and Monte Carlo SEs. M0 is an extra diagnostic. |
| Table S4 · `tab:time-mask` | Missing observations within sequences | `python reproduce.py --verify` | `supplement/mnar/replicates.csv` | `mnar_summary.csv` | A, public. Three arms on 30 datasets. |
| Table S5 · `tab:whole-mask` | Whole-sequence missingness | `python reproduce.py --verify --full` | `missing/whole_sequence_missingness_per_rep.csv` | `whole_sequence.csv`, `fixed_grid_contrasts.csv` | A, public. Four conditions on ten paired test grids. |
| Table S6 · `tab:pooling` | Pooling and joint estimation | `python reproduce.py --verify --full` | `pooling/pooling_by_dataset.csv`, `joint/estimation_per_rep.csv` | `pooling_joint_contrasts.csv` | A, public. Paired estimates and intervals on 20 datasets. E for native first-stage fits. |
| Table S7 · `tab:runtime` | Recorded elapsed times | `python reproduce.py --verify` | `diagnostics/timing_runs.csv` | `timing.csv` | A, public. Recalculated twelve medians from 36 records. New timing requires B and E. |

## Methods and numerical checks

| Location | Method and implementation | Verification boundary |
|---|---|---|
| Algorithm 1 · `alg:pc`, A.1–A.3 | [Conditional child updates, allocations and parent updates](../AEC_ST_HHMM/model/variational_inference.py) | Unit tests and one M3 simulation refit. The article typesets the algorithm. |
| A.4 | `identifiability_example` in [the replay](../reproduce.py) writes `two_source_example.csv` | Verified three nonsingular factorizations numerically. The theorem and proof are analytical. |
| B.1–B.3 | [Nested protocol](../reference/nested/nested_correspondence_manifest.json) and [generator](../AEC_ST_HHMM/simulation/run_nested_correspondence_ablation.py) | M0 fixes complete agreement. M1 has scalar agreement per source. M2 allows group-specific agreement. M3 has unrestricted rows. T0–T3 use those four generating structures. |
| B.4–B.6 | [Paired analysis](../AEC_ST_HHMM/simulation/analyze_nested_correspondence_ablation.py) and [controlled allocations](../AEC_ST_HHMM/simulation/run_m3_correspondence_diagnostics.py) | Matched all models by dataset. [Effect directions](RESULTS.md#interpretation) depend on the metric. |
| C.1–C.3 | [Simulation settings](../AEC_ST_HHMM/simulation/submission_protocol.py), [eye settings](../AEC_ST_HHMM/real_data/run_peter_original_apc_only.py) and [initialization](../AEC_ST_HHMM/model/inference.py) | See [design checks](SIMULATIONS.md#design-checks) for application-specific starts, damping and stopping rules. |
| C.4 | [Predictive scoring](../AEC_ST_HHMM/evaluation/predictive.py) and [paired eye endpoints](../AEC_ST_HHMM/real_data/analyze_peter_formal_submission.py) | Simulation comparisons use paired bootstrap intervals. The current eye table reports split SDs. The original endpoint summary is retained for provenance. |
| C.5 | [Trial correction and weighting](../analysis/behavior.py), [resampling](../analysis/statistics.py) | Public replay uses aggregates. Trial checks and new bootstrap draws require authorized data. |
| C.6 | [Protocol index](../reference/nested/dataset_index.csv) and [validation](VALIDATION.md) | The index derives protocol membership from the original manifest. Private study files and external software are excluded. |
| D.1 | [Time masks and whole-sequence checks](SUPPLEMENT.md#archived-checks) | See S4 and S5. |
| D.2 | [Signal scoring](../analysis/signals.py) and `diagnostics/design_metrics.csv` | `signal.csv` and `diagnostic_contrasts.csv` check the published signal comparisons. |
| D.3 | [Pooling](../studies/pooling/summarize.py) and [joint estimation](../studies/joint/summaries.py) | See S6. |
| D.4 | `diagnostics/quality_*.json` and main records | `finalization.csv` checks ten paired starts and twenty fixed-parent updates. |
| D.5 | [Diagnostic protocol](../AEC_ST_HHMM/simulation/reviewer_revision_20261211.py) | See S7. Complexity is an analytical operation count. |

The public [replay](../reproduce.py) also writes `scene_summary.csv` and `partition_stability.csv`. The descriptive comparison of TV across the ten splits is documented as a [supplementary scene check](EYE.md#supplementary-scene-check). It is conditional on the selected pair.
