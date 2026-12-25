"""APC-HMM: adaptive partial-consensus parent--child HMM.

Configure :class:`AECSTHHMMConfig` and call :func:`fit_aec_st_hhmm` with
source-by-subject sequence data.

The shorter :class:`APCHMMConfig` and :func:`fit_apc_hmm` names are the
paper-facing API.  The original names remain available for compatibility with
archived experiments.
"""

from .model.hmm_update import GaussianHMM
from .model.inference import AECSTHHMMConfig, AECSTHHMMResult, fit_aec_st_hhmm

APCHMMConfig = AECSTHHMMConfig
APCHMMResult = AECSTHHMMResult
fit_apc_hmm = fit_aec_st_hhmm

__all__ = [
    "AECSTHHMMConfig",
    "AECSTHHMMResult",
    "APCHMMConfig",
    "APCHMMResult",
    "GaussianHMM",
    "fit_aec_st_hhmm",
    "fit_apc_hmm",
]

__version__ = "0.8.0"
