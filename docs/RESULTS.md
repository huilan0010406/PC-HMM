# Results and model API

See the [figure and table map](REPRODUCIBILITY.md) for the commands and data requirements. The public replay works offline after installation. Each fitted record describes one model on one dataset. Multiple models use the same dataset.

## Interpretation

- Higher ARI and LPD favor the first model in a difference. Lower MAE and SSKL are preferable. Figure 2(c) reports M2 − M1 in T2 and M3 − M2 in T3. Figure 2(d) reports M1 − M2 in T2 and M2 − M3 in T3. The archived contrast is a pair identifier. The benefit orientation determines the actual sign.
- The two ARI increases are 0.066 and 0.014. MAE reductions are 0.042 and 0.006. These are prespecified pairwise comparisons. Under T3, M1 has higher mean consensus ARI and lower MAE than M3.
- The main PC-HMM comparison uses the 900 M3 records in the current nested study, matched to 1,800 comparator records. M1 is the scalar correspondence model within PC-HMM. BCC-HMM is an external comparator.
- Retain all valid fits, including fits that reached their iteration limit. VBHEM with co-clustering had evaluable SSKL on 294, 298 and 286 datasets across the three main settings. The ARI and prediction summaries use all 300 datasets per setting. No SSKL imputation was performed.
- In Table 3 the participant-equal LPD averages the participant-specific values. Pooled LPD divides the sum of log densities by the total fixation count. Subtract the VBHEM score from the PC-HMM score in each split before computing the mean and sample SD. The paired estimates are 0.297 (0.027) and 0.298 (0.028).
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

Keep participants in a common order across sources. Each participant needs at least one observed source. Use the time-mask study functions for missing observations inside a sequence. The default API configuration and the simulation protocol serve different purposes. Use `build_submission_config` for the paper settings. The eye application has its own configuration in `AEC_ST_HHMM/real_data/run_peter_original_apc_only.py`.

## Figure statistics

Across 45 split pairs, median ARI was 0.810 for PC-HMM (quartiles 0.751 and 0.871, range 0.640–1.000) and 0.694 for VBHEM with co-clustering (0.587 and 0.810, range 0.443–0.934). The ten same-split comparisons had median 0.587 (0.536 and 0.751, range 0.443–0.751).

The [scene check](EYE.md#supplementary-scene-check) uses aggregate split-level counts. The 59 different preferences include both directions. The first split has 28 different preferences among vehicles and 31 among animals. Both consensus groups favor display P1 for the illustrated animal.
