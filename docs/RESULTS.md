# Map from paper to files

Run the commands in the top-level README before using this guide. The default replay works offline after NumPy is installed. A fitted record is one method on one dataset. The number of independent generated datasets is smaller than the number of fitted records.

| Manuscript item | Inputs under `reference/` | Recalculation |
|---|---|---|
| Table 1 and Figure 2 | `main/main_raw.csv` | Consensus and source ARI, test LPD and evaluable source SSKL. The replay writes means and sample standard deviations, plus median and quartiles for SSKL. Full mode also verifies the paired comparisons and Monte Carlo summary. |
| Figure 3, Tables S1 and S2 | `nested/results/*replications.csv` | Three main settings and four controlled settings, each with four models on 300 matched datasets. Recompute all 28 summary rows. Full mode recomputes paired intervals. |
| Figure S1 | `nested/results/nested_correspondence_replications.csv` | Source 1, replication 1, systematic heterogeneity. Draw the generating C and four aligned estimates. Rows index consensus groups. Columns index source groups. |
| Table S3 | `controlled/` | Recalculate overall MAE and its Monte Carlo standard error for each controlled-allocation estimator. |
| Table 2 and Figure 4 | `dimension/` | Summaries for five model dimensions, paired contrasts in full mode and additional timing summaries. |
| Table 3 and Figure 5 | `eye/paired_replication_results.csv` and `eye/label_stability_pairs.csv` | Paired means and bootstrap intervals over ten holdout splits. Recheck mean and median ARI from 45 within-method pairs per method plus 10 matched comparisons. |
| Table 4 and weighting sensitivity | `eye/Table4*.csv` | The public replay checks Cohen's d from group means and SDs, all four Holm corrections from counts and soft contrasts from weighted means. Raw resampling, trial verification and probability weighting require authorized access. |
| Figure 6 | No photographs or fitted parents in this distribution | Run the private figure script described in [the eye guide](EYE.md). |
| Appendix D.1 and prior sensitivity | `supplement/mnar`, `missing`, `supplement/prior` | Matched medians from per-replication records. Whole-sequence ARI and full-grid parent LPD summaries. |
| Appendix D.2 | `supplement/archived_signal_diagnostics.csv` | Recalculate changes in test LPD using paired Markov and independent-time scores. |
| Appendix D.3 | `pooling/` and `joint/` | Recompute child SSKL and LPD across datasets and the main two-stage and joint estimates. |
| Appendices D.4 and D.5 | `diagnostics/`, `supplement/archived_stopping_counts.csv`, `dimension/` | Archived stopping, restart, finalization and timing evidence. Timings describe the measured environment. |

## Interpretation

- Higher ARI and LPD favor the first model in a difference. Lower MAE and SSKL are preferable. Figure 3(c) reports M2 − M1 in T2 and M3 − M2 in T3. Figure 3(d) reports M1 − M2 in T2 and M2 − M3 in T3. The archived contrast is a pair identifier. The benefit orientation determines the actual sign.
- The two ARI increases are 0.066 and 0.014. MAE reductions are 0.042 and 0.006. These are prespecified pairwise comparisons. Under T3, M1 has higher mean consensus ARI and lower MAE than M3.
- The main PC-HMM comparison uses the 900 M3 records in the current nested study, matched to 1,800 comparator records. M1 is the scalar correspondence model within PC-HMM. BCC-HMM is an external comparator.
- Retain all valid fits, including fits that reached their iteration limit. VBHEM with co-clustering had evaluable SSKL on 294, 298 and 286 datasets across the three main settings. The ARI and prediction summaries use all 300 datasets per setting. No SSKL imputation was performed.
- In Table 3 the participant-equal LPD averages the participant-specific values. Pooled LPD divides the sum of log densities by the total fixation count. The primary PC-HMM and VBHEM means round to 1.618 and 1.321.
- The code uses historical fields such as `global_ari` for consensus ARI and `test_pll` for per-observation test LPD. `Full-C AEC-ST-HHMM`, `APC-HMM` and `Full-C` refer to PC-HMM in the main comparisons. `EMHMM with co-clustering` is the archived method key for VBHEM with co-clustering.

## Model API

```python
from dataclasses import replace
from AEC_ST_HHMM import fit_apc_hmm
from AEC_ST_HHMM.simulation.submission_protocol import build_submission_config

config = replace(build_submission_config(62010001), correspondence_mode="M3")
# data[s][i] is a finite array of shape (sequence length, dimension)
# or None for a missing participant-source cell.
fit = fit_apc_hmm(data, config)
consensus = fit.global_responsibilities
correspondence = fit.correspondence_matrix
```

Keep participants in a common order across sources. Each participant needs at least one observed source. Use the time-mask study functions for missing observations inside a sequence. The default API configuration and the simulation protocol serve different purposes. Use `build_submission_config` for the paper settings. The eye application has its own configuration in `real_data/run_peter_original_apc_only.py`.
