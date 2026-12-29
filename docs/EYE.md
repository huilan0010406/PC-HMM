# Eye-movement analysis

## Access and scope

The participant data come from Hsiao, Lan, Zheng and Chan (2021), *Eye movement analysis with hidden Markov models (EMHMM) with co-clustering*, Behavior Research Methods 53, 2473–2486. The conditions of the original study apply. Obtain the original workbooks and stimuli through an authorized route. This distribution includes only aggregate eye-analysis records, statistical code and plotting code.

The public replay reads ten split summaries, 100 agreement values and outcome-level behavioral statistics. It reconstructs both Table 3 endpoints, checks group effects and applies the four-test Holm adjustment. Individual labels, trial counts, raw bootstrap samples and permutations cannot be recovered from these aggregate summaries.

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

The first command creates the ten holdout masks and a local manifest. The second runs all ten PC-HMM fits. A single fit can be requested using `--fit --split 1`, then run each remaining split separately. The runner refuses to overwrite an existing split. The eye application has K = 2, H = 3 and a maximum of 300 iterations. The first split also exports the parents for Figure 4.

To include the native MATLAB comparator, install the external prerequisites in [the simulation guide](SIMULATIONS.md) before generating the manifest. Export the held-out tasks and run the same MATLAB wrapper, replacing its simulation input and output directories with `private/formal/matlab_inputs` and `private/formal/matlab_outputs`.

```sh
python -m AEC_ST_HHMM.real_data.peter_formal_matlab_vbhem export --data-dir private/eye --masks-dir private/formal/masks --output-dir private/formal/matlab_inputs
```

After the MATLAB tasks finish, run

```sh
python -m AEC_ST_HHMM.real_data.peter_formal_matlab_vbhem evaluate --data-dir private/eye --masks-dir private/formal/masks --matlab-output-dir private/formal/matlab_outputs --output-dir private/formal/matlab_evaluation
python -m AEC_ST_HHMM.real_data.analyze_peter_formal_submission --formal-dir private/formal --output-dir private/comparison
```

## Corrected Table 4

```sh
python -m analysis.behavior --data private/eye --formal private/formal
python -m analysis.behavior --data private/eye --formal private/formal --permutations 200000 --output private/results/table4_200k.csv
python -m analysis.behavior --data private/eye --formal private/formal --permutations 1000000 --output private/results/table4_1m.csv
```

The procedure orients the two consensus groups using average within-trial spatial spread. For each participant it averages the ten aligned posterior probabilities. An exploratory probability of at least 0.5 assigns the participant to the exploratory group. The fixed cohort comprises 27 focused and 34 exploratory participants. The four outcomes are FixAVG, SacDistanceAVG, SR_Dprime_overall and Flanker_Congruent_ACC.

For recognition sensitivity the code reads 14,640 raw trials and matches each trial to the processing sheet. In the historical file there is a single surplus hit at the end of that sheet. The script checks the one-to-one trial match before correcting the affected score from 120 targets and 120 distractors. It also accepts a previously corrected sheet with an exact one-to-one match. A different mismatch, ambiguous trial key or boundary rate triggers a diagnostic. No workbook is modified.

The effect is exploratory minus focused divided by the pooled sample standard deviation. Each of the four outcomes uses 20,000 within-group bootstrap resamples, with NumPy seeds 20260900 through 20260903. Two-sided permutations use 20261000 through 20261003, the absolute mean contrast and a tie tolerance of 1e-15. At 20,000 permutations the exceedances were 228, 293, 289 and 400. Applying Holm to the four unrounded (count + 1)/(B + 1) values gives 0.0457977101 for each. The longer streams are separate Monte Carlo checks. The weighted analysis uses each participant's mean probability, its complement and the ten separate fits. Flanker is scaled to percentage units for display.

## Figure 4

The plotting module retains its original name, `analysis.figure6`. The example below uses the current manuscript number for the output file.

```sh
python -m analysis.figure6 --parameters private/formal/apc/rep_01/parents.npz --images private/eye/images --output private/figure4.pdf
```

The script uses the two stimuli selected in the study. Within each stimulus P1 is ordered by state center and P2 is aligned by Gaussian Bhattacharyya distance. Displayed differences use 100 times the unrounded transition probabilities of P2 minus P1. The colors identify states within a stimulus. Group and state labels may permute under refitting. The illustration was selected using split-wise differences in total variation, so the eight-in-ten comparison is descriptive for this pair. Keep the rendered figure private unless permission for the original photographs permits its use.
