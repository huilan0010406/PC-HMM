# PC-HMM

Research implementation for **Partial-Consensus Hierarchical Hidden Markov Models for Short and Incomplete Multi-Source Time Series**.

PC-HMM links a participant's consensus group to source-specific groups through a correspondence matrix. Each observed source supplies a sequence. A child HMM borrows information from a group-level parent HMM. The package contains the hierarchical variational estimator, comparison methods, simulation generators, evaluation functions and the data-analysis scripts used in the revision.

**Eye-movement verification.** All ten PC-HMM refits reproduced the archived scores, consensus probabilities, correspondence matrices and group labels exactly. For VBHEM with co-clustering, we rescored the saved MATLAB fits. Tables 3 and 4 matched the manuscript at the reported precision. See the [refit results and verification limits](docs/VALIDATION.md#eye-movement-refits) and the [data requirements](docs/EYE.md).

## Start here

Use CPython 3.12 and run the following commands from the unpacked directory containing this file. The example and statistical replay need only NumPy. Use a fresh virtual environment for the pinned version.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python reproduce.py --verify
```

On Windows activate the environment with `.venv\Scripts\activate`. The example uses 12 synthetic subjects, four sources and a five-iteration cap. A successful run reports a 12 by 3 posterior array and normalized probabilities. It is a check of the program and has no inferential interpretation.

The default replay verifies 900 matched datasets, 2,700 main-comparison fits, 8,400 nested-model fits and other reported summaries. The 900 main PC-HMM rows overlap with the nested study. See [the result map](docs/RESULTS.md) for exactly what is recalculated. Results go to `outputs/tables/`. No part of this replay fits a model or reads personal data.

```sh
python -m unittest discover -s AEC_ST_HHMM/tests -t .
python reproduce.py --verify --full
python -m pip install -r requirements.txt -r requirements-optional.txt
python figures.py
```

The full replay also runs the archived paired simulation bootstrap routines. It takes longer than the default replay.

Figure 1 is a diagram in the manuscript. `python figures.py` writes plots for Figures 2, 3 and S1 to `outputs/figures/`, along with two additional diagnostic plots. [Figure 4](docs/EYE.md#figure-4) shows the parent HMMs for the vehicle and animal scenes. It requires authorized access to the stimulus images and fitted parameters. Decimal displays in a figure can differ from differences computed on unrounded values.

## Choose a task

| Goal | Entry point | Required inputs |
|---|---|---|
| Use the estimator | [Example](demo.py) and [model API](docs/RESULTS.md#model-api) | Source-by-subject arrays |
| Restore a particular input and optionally fit a model | [Simulation guide](docs/SIMULATIONS.md) | Synthetic generator and seeds |
| Understand the exact estimator settings | [Submission protocol](AEC_ST_HHMM/simulation/submission_protocol.py) and [frozen configuration](reference/nested/nested_correspondence_manifest.json) | Included |
| Reproduce additional simulations | [Supplement guide](docs/SUPPLEMENT.md) | Included for Python methods, external software for native comparisons |
| Analyze gaze or behavioral data | [Authorized analysis](docs/EYE.md) | Restricted original data and optional comparator |
| Check scope and provenance | [Validation notes](docs/VALIDATION.md) and [distribution notice](NOTICE.md) | Included |

To install the computational modules for use in another Python project, run `python -m pip install .`. The manuscript scripts and reference tables run from this source tree. Keep the full tree when reproducing the paper. The module name `AEC_ST_HHMM`, the `APCHMMConfig` alias and older method keys are retained for compatibility. PC-HMM is the name used in the paper.

The distribution contains simulation records and selected aggregate summaries. It excludes participant-level records, original eye or behavior files, photographs, fitted checkpoints, journal correspondence and third-party toolbox sources. Keep all locally obtained study inputs and generated outputs outside version control. Do not upload a working copy containing private inputs.

## License

The original PC-HMM software is available under the [BSD 3-Clause License](LICENSE). See [NOTICE.md](NOTICE.md) for the scope of the license and the separate terms for external study data, images and software.

## Citation

If you use PC-HMM in your research, please cite the manuscript and identify the software version or commit. The [citation file](CITATION.cff) contains the software metadata and preferred manuscript citation.

Hui Lan, Janet H. Hsiao and Antoni B. Chan. *Partial-Consensus Hierarchical Hidden Markov Models for Short and Incomplete Multi-Source Time Series*. Manuscript under revision.

The Python module reports version 0.8.0. For an exact release, record the commit or the SHA-256 of the distributed ZIP.
