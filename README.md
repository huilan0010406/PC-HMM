# PC-HMM

## Overview

Software for *Partial-Consensus Hierarchical Hidden Markov Models for Short and Incomplete Multi-Source Time Series*. PC-HMM links a consensus partition to source-specific partitions through correspondence matrices. Group-level hidden Markov models (HMMs) supply priors for individual HMMs.

The [reproduction guide](docs/REPRODUCIBILITY.md) maps every figure, table and appendix to its inputs, commands and validation results. The [model API](docs/RESULTS.md#model-api) retains the historical Python namespace.

## Installation

Use CPython 3.12. Run the examples at the repository root in a fresh checkout. The first two commands below use a POSIX shell. On Windows, activate the environment with `.venv\Scripts\activate`.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The estimator and statistical replay require only NumPy. For plots, authorized eye analyses and MATLAB file exchange, also run

```sh
python -m pip install -r requirements.txt -r requirements-optional.txt
```

Use `python -m pip install .` to install the computational modules for a separate project. Keep this source tree for the paper analyses.

## Quick start

```sh
python demo.py
python reproduce.py --verify
```

The example fits a small synthetic model and checks the 12 × 3 posterior array. The second command checks file hashes and recalculates summaries in `outputs/tables/` from the included records. It fits no models.

## Reproducing the main results

```sh
python reproduce.py --verify --full
python figures.py
```

Full replay includes the paired simulation bootstrap analyses. The graphics command produces Figures 2, 3 and S1 in `outputs/figures/` and the Figure 2 data in `outputs/plot_data/`. Figure 1 is a diagram in the article. Figure 4 uses restricted inputs. The optional `python figures.py --diagnostics` adds two distribution plots in a separate directory.

To regenerate one training dataset, verify its checksum and fit M3, run

```sh
python refit.py --setting systematic_heterogeneity --rep 1 --model M3 --fit
```

Run each refit in a fresh checkout or move its previous output to a safe location first. The [simulation protocol](docs/SIMULATIONS.md) describes the full designs and external VBHEM with co-clustering comparisons.

## Reproducing the supplementary results

```sh
python supplement.py plan
python refit.py --setting T3 --rep 1
```

These commands list the time-mask and prior designs and check one control dataset. The [supplementary guide](docs/SUPPLEMENT.md) describes optional refits and external software. The full replay covers Tables S1–S7 and the numerical example in Appendix A.4.

## Eye-movement application

Table 3 reports the mean and sample SD of the ten paired LPD differences. Table 4 compares 27 focused and 34 exploratory participants. Public records support split-level calculations, effect-size checks and Holm adjustment. The [eye guide](docs/EYE.md) explains the additional inputs for trial scoring, resampling and refitting.

With authorized data in the layout specified there, the following command redraws Figure 4 from saved parameters. Display labels are local to each scene. The Gaussian ellipses have semi-axes of two standard deviations, with 86.47% probability in two dimensions.

```sh
python -m analysis.gaze_parents --parameters private/formal/apc/rep_01/parents.npz --images private/eye/images
```

## Data availability

This repository distributes the estimator, analysis and plotting scripts, simulation records and aggregate eye-study results. Access to individual records and images is subject to the original study conditions. Obtain third-party software separately. Keep all restricted inputs and generated study files outside version control.

## Validation and reproducibility

```sh
python -m unittest discover -s AEC_ST_HHMM/tests -t .
```

The [validation record](docs/VALIDATION.md) separates the present replay from the earlier ten authorized PC-HMM refits and rescoring of saved MATLAB fits. Platform, numerical libraries, fonts and JPEG decoders can affect exact numerical or pixel comparisons.

## Citation and license

Hui Lan, Janet H. Hsiao and Antoni B. Chan. *Partial-Consensus Hierarchical Hidden Markov Models for Short and Incomplete Multi-Source Time Series*. Manuscript under revision.

Cite the [software](CITATION.cff) and record the commit or version (0.9.0). The original code uses the [BSD 3-Clause License](LICENSE). [NOTICE.md](NOTICE.md) describes external rights and data conditions.
