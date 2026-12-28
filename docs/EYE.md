# Eye-movement analysis

## Access and scope

The participant data come from Hsiao, Lan, Zheng and Chan (2021), *Eye movement analysis with hidden Markov models (EMHMM) with co-clustering*, Behavior Research Methods 53, 2473–2486. The conditions of the original study apply. Obtain the original workbooks and stimuli through an authorized route. This distribution includes only aggregate eye-analysis records, statistical code and plotting code.

The public replay reads ten split summaries, 100 agreement values, scene preference summaries and outcome-level behavioral statistics. It reconstructs both Table 3 endpoints, checks group effects and applies the four-test Holm adjustment. Individual labels, trial counts, raw bootstrap samples and permutations cannot be recovered from these aggregate summaries.

We [refitted PC-HMM on all ten holdout splits](VALIDATION.md#eye-movement-refits) with authorized data. Before alignment, all scores, posterior probabilities, correspondence matrices and hard labels matched the archived PC-HMM outputs exactly. We rescored the archived MATLAB fits for the comparator. See the [split-level results](VALIDATION.md#results-by-holdout-split) and [source history](VALIDATION.md#source-and-environment).

## Authorized local workflow

Keep your data outside the source tree, or in the ignored directory `private/eye/`. The example commands below assume that directory. Do not commit your data, newly generated masks, participant-level outputs or images. Use the optional Python dependencies listed at the top of the project.

Expected layout for the original data files

```text
private/eye/
  fixations-new.xlsx
  stimuli-info.xlsx
  metadata_original/
    AllData-original.xlsx
    SR-1002-1063_original.xlsx
  images/
    m43.jpg
    n22.jpg
```

The gaze loader needs the fixations sheet with StimuliID, TrialID, SubjectID, FixX and FixY, plus the image bounds Xlo, Xhi, Ylo and Yhi. It removes nonfinite and out-of-bounds coordinates, centers and scales them by the corresponding image box, and keeps stimulus identity as the source. Masking uses complete participant–stimulus cells. The repeated splits have mask seeds 20260814–20260823 and fit seeds 20260815–20260824.

```sh
python eye.py --data private/eye
python eye.py --data private/eye --fit
```

The first command creates the ten holdout masks and a local manifest. The second runs all ten PC-HMM fits. A single fit can be requested using `--fit --split 1`, then run each remaining split separately. The runner refuses to overwrite an existing split. The eye application has K = 2, H = 3 and a maximum of 300 iterations. The first split also exports the fitted parents for Figure 4.

To include the native MATLAB comparator, install the external prerequisites in [the simulation guide](SIMULATIONS.md) before generating the manifest. Export the held-out tasks and run the same MATLAB wrapper, replacing its simulation input and output directories with `private/formal/matlab_inputs` and `private/formal/matlab_outputs`.

```sh
python -m AEC_ST_HHMM.real_data.peter_formal_matlab_vbhem export --data-dir private/eye --masks-dir private/formal/masks --output-dir private/formal/matlab_inputs
```

After the MATLAB tasks finish, run

```sh
python -m AEC_ST_HHMM.real_data.peter_formal_matlab_vbhem evaluate --data-dir private/eye --masks-dir private/formal/masks --matlab-output-dir private/formal/matlab_outputs --output-dir private/formal/matlab_evaluation
python -m AEC_ST_HHMM.real_data.analyze_peter_formal_submission --formal-dir private/formal --output-dir private/comparison
```

## Table 3 and Figure 3

For each split, divide each participant's held-out log predictive density by their held-out fixation count and average the ratios equally. The pooled score divides the sum of log predictive densities by the total fixation count. Pair the methods within the same split. The last column of Table 3 reports the mean and sample SD of those ten differences (divisor nine). For example, the pooled difference is 0.298 when computed before rounding. Split records contain 5,849 training and 1,462 test cells each.

Figure 3 uses single-fit partitions. There are 45 unordered pairs of splits per method and ten between-method comparisons on identical splits. Diamonds mark medians, thick segments the interquartile ranges and thin segments the full ranges. ARI is invariant to label permutations.

## Corrected Table 4

```sh
python -m analysis.behavior --data private/eye --formal private/formal
python -m analysis.behavior --data private/eye --formal private/formal --permutations 200000 --output private/results/table4_200k.csv
python -m analysis.behavior --data private/eye --formal private/formal --permutations 1000000 --output private/results/table4_1m.csv
```

The output reports the final mean-probability comparison, per-split hard contrasts (`hard_split_01` to `hard_split_10`) and weighted contrasts (`split_01` to `split_10`). The procedure orients the consensus groups separately in each split using average within-trial spatial spread. The larger group mean spread defines exploratory. After alignment, 52 participants retained their hard label across all ten fits and 56 in at least nine. For each participant it averages the ten aligned posterior probabilities. An exploratory probability of at least 0.5 assigns the participant to the exploratory group. The fixed cohort comprises 27 focused and 34 exploratory participants. The four outcomes are FixAVG, SacDistanceAVG, SR_Dprime_overall and Flanker_Congruent_ACC.

Appendix C.5 describes the recognition correction, tests and weighting. For recognition sensitivity the code reads 14,640 raw trials and matches each trial to the processing sheet. In the historical file there is a single surplus hit at the end of that sheet. The script checks the one-to-one trial match before correcting the affected score from 120 targets and 120 distractors. It also accepts a previously corrected sheet with an exact one-to-one match. A different mismatch, ambiguous trial key or boundary rate triggers a diagnostic. No workbook is modified.

The effect is exploratory minus focused divided by the pooled sample standard deviation. Each of the four outcomes uses 20,000 within-group bootstrap resamples, with NumPy seeds 20260900 through 20260903. Two-sided permutations use 20261000 through 20261003, the absolute mean contrast and a tie tolerance of 1e-15. At 20,000 permutations the exceedances were 228, 293, 289 and 400. Applying Holm to the four unrounded (count + 1)/(B + 1) values gives 0.0457977101 for each. The longer streams are separate Monte Carlo checks. The weighted analysis uses each participant's mean probability, its complement and the ten separate fits. Flanker is scaled to percentage units for display.

## Figure 4

Use the first holdout split (mask seed 20260814 and fit seed 20260815). These commands require permission for the source data. The first reads the fitted parents, and the second summarizes all ten sets of correspondence matrices.

```sh
python -m analysis.gaze_parents --parameters private/formal/apc/rep_01/parents.npz --images private/eye/images --output private/figures/figure4_parent_hmms_2sigma_scene_labels.pdf --png private/figures/preview.png
python -m analysis.scene_preferences --formal private/formal --output private/results/scene_preferences.csv
```

Each output must be a new file. The optional PNG uses 600 dpi. The public test command requires only NumPy.

```sh
python -m unittest AEC_ST_HHMM.tests.test_gaze_display -v
```

### Parameter file

Use a NumPy archive without pickled objects (`np.savez` with numeric arrays and Unicode names). Let S be the number of scenes. The renderer requires two unique names in the archive, `m43.jpg` and `n22.jpg`, and reads the corresponding unmodified 4:3 images. A first-split export from [the eye runner](../eye.py) has S = 120. A local subset containing only those two scenes also works.

| Key | Shape | Axis order |
|---|---|---|
| `stimulus` | S | Image filenames, including extensions |
| `initial` | S × 2 × 3 | Scene, fitted parent, state |
| `transition` | S × 2 × 3 × 3 | Scene, fitted parent, current state, next state |
| `means` | S × 2 × 3 × 2 | Scene, fitted parent, state, x and y |
| `covariances` | S × 2 × 3 × 2 × 2 | Scene, fitted parent, state, covariance axes |
| `correspondence` | S × 2 × 2 | Scene, consensus group, fitted parent |

Supply finite probabilities with unit row sums and positive definite emission covariances. Coordinates run from −0.5 to 0.5 on each axis. The origin is the image center, x increases to the right and y increases downwards. The renderer uses the photograph's aspect ratio. To reproduce the same JPEG decoding exactly, use the original image library and decoder described in [Validation](VALIDATION.md).

The usual export uses the original fitted order. A separately aligned export can supply zero-based gather indices `archive_global_order` (2,) and `archive_parent_order` (S, 2) to recover the archived row and parent orders. Both default to the identity. The first split has G1 focused and G2 exploratory. For a different labeling of a refit, establish the group orientation from gaze dispersion before plotting. The renderer cannot infer behavioral orientation from two HMMs. Do not pre-sort the input by spatial spread.

### State matching and display labels

1. Sort the states of fitted parent 1 by x, breaking ties by y. Enumerate all six permutations of fitted parent 2. Minimize the sum of Gaussian Bhattacharyya distances to the reference. Apply the permutation to the initial distribution, both transition axes, means and covariances. Matched states share colors within a scene.
2. Compute the mean of the three pairwise Euclidean distances between the state means of each parent in normalized coordinates. Display the smaller value as P1 on the left and the larger as P2 on the right. Carry the complete matched models and the corresponding columns together. Rows remain G1 and G2. This convention applies only to the figure. Neither the fit nor the participant assignments impose this ordering.
3. For covariance eigenvalues λ, the ellipse has semi-axes 2√λ and full axes 4√λ. Its squared Mahalanobis radius is four. The enclosed bivariate normal probability is 1 − exp(−2), about 86.47%. Clip at the original image boundary. Draw off-diagonal transitions of at least 0.12.
4. Subtract the left transition matrix from the right at full precision and multiply by 100. Round the resulting percentage-point contrasts only for display. The heatmaps share a symmetric scale of −25 to +25.

| Scene | Fitted IDs in display order | Distances in fitted order | G1 probabilities in display order | G2 probabilities in display order | TV |
|---|---|---|---|---|---:|
| Vehicle (a, b) | 1, 2 | 0.179530, 0.390230 | 0.74, 0.26 | 0.32, 0.68 | 0.421008 |
| Animal (c, d) | 2, 1 | 0.313281, 0.135387 | 0.60, 0.40 | 0.72, 0.28 | 0.114606 |

The displayed columns identify localized and dispersed patterns within the scene. Diagonal entries after reordering have no general agreement interpretation. The vehicle transition contrasts for S1→S1 and S1→S3 are +23 and −22 percentage points. The animal contrasts for S2→S2 and S3→S2 are −21 and −20.

### Supplementary scene check

For each scene, compare the maximizing columns of the two unrounded posterior mean rows. Report exact ties separately. With two columns, opposite signs of the first-column deviations from 0.5 indicate different preferences. TV is half the sum of absolute row differences. Both measures are invariant to a simultaneous column swap.

The first split has 59 different and 61 shared preferences among all 120 scenes. The selected vehicle has higher TV than the selected animal in eight of ten overlapping splits. This descriptive comparison uses the selected scenes and provides no independent validation. The [public summaries](../reference/eye/scene_preferences.csv) give counts and distances by split. Recomputing the rows requires `apc/rep_01` through `apc/rep_10`, each with a `correspondence.csv` containing method `Full-C`, source filename, zero-based `global_cluster` and `source_cluster`, and `posterior_mean`.
