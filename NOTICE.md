# Distribution and attribution

This research snapshot accompanies *Partial-Consensus Hierarchical Hidden Markov Models for Short and Incomplete Multi-Source Time Series*. The Python package retains its original import namespace and historical result keys to preserve archived experiments.

The [BSD 3-Clause License](LICENSE) covers the original PC-HMM software, including this project's Python code and MATLAB wrappers. The tables in `reference/` provide simulation records and aggregate checks for the paper. The software license grants no rights to external datasets, stimulus photographs, the manuscript or third-party software. External libraries and toolboxes retain their own terms.

The eye study uses the original data described by Hsiao et al. (2021), subject to the conditions of that study. Obtain any required permission and files separately. Do not infer access to individual data from the availability of aggregate results.

VBHEM with co-clustering used the EMHMM toolbox (v0.80) in MATLAB. Only project wrappers are supplied. The toolbox, any locally modified toolbox functions and compiled MEX libraries must be obtained or built separately under the applicable terms. The Python comparator in the legacy benchmark is distinct from the native MATLAB estimator. BCC-HMM uses a Gaussian-HMM adaptation of Bayesian consensus clustering. See the algorithm references in the source and manuscript.

The local data-processing and validation entry points use trusted files that you create or obtain from the original study. Only load checkpoints that you generated in your own trusted analysis environment.

The scene-preference file contains split-level counts and two distances per split. It contains neither participant records nor fitted HMMs. The drawing program reads local files supplied by an authorized user. Its output contains the original photographs and remains subject to their terms.
