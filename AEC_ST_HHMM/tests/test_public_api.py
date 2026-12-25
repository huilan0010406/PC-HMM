import unittest

from AEC_ST_HHMM import (
    AECSTHHMMConfig,
    AECSTHHMMResult,
    APCHMMConfig,
    APCHMMResult,
    fit_aec_st_hhmm,
    fit_apc_hmm,
)


class APCHMMPublicAPITests(unittest.TestCase):
    def test_paper_facing_aliases_preserve_backward_compatibility(self):
        self.assertIs(APCHMMConfig, AECSTHHMMConfig)
        self.assertIs(APCHMMResult, AECSTHHMMResult)
        self.assertIs(fit_apc_hmm, fit_aec_st_hhmm)

    def test_apc_hmm_defaults_to_full_correspondence(self):
        config = APCHMMConfig(n_clusters=3, n_states=2)
        self.assertEqual(config.correspondence_structure, "full")


if __name__ == "__main__":
    unittest.main()
