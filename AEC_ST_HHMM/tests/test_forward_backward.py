import unittest

import numpy as np

from AEC_ST_HHMM.model.forward_backward import forward_backward
from AEC_ST_HHMM.model.hmm_update import GaussianHMM, update_hmm


class ForwardBackwardTests(unittest.TestCase):
    def setUp(self):
        self.model = GaussianHMM(
            initial=np.array([0.7, 0.3]),
            transition=np.array([[0.9, 0.1], [0.2, 0.8]]),
            means=np.array([[0.0], [3.0]]),
            covariances=np.array([[[0.5]], [[0.8]]]),
        )
        self.sequence = np.array([[0.1], [-0.1], [0.2], [2.8], [3.1]])

    def test_posteriors_are_normalized(self):
        result = forward_backward(self.sequence, self.model)
        self.assertEqual(result.gamma.shape, (5, 2))
        self.assertEqual(result.xi.shape, (4, 2, 2))
        np.testing.assert_allclose(result.gamma.sum(axis=1), 1.0, atol=1e-10)
        np.testing.assert_allclose(result.xi.sum(axis=(1, 2)), 1.0, atol=1e-10)
        self.assertTrue(np.isfinite(result.log_likelihood))

    def test_weighted_update_keeps_valid_hmm(self):
        updated, likelihood = update_hmm(
            [self.sequence, self.sequence + 0.1],
            self.model,
            weights=[1.0, 0.5],
            prior=self.model,
            prior_strength=0.5,
        )
        np.testing.assert_allclose(updated.initial.sum(), 1.0)
        np.testing.assert_allclose(updated.transition.sum(axis=1), 1.0)
        self.assertTrue(np.all(np.linalg.eigvalsh(updated.covariances) > 0.0))
        self.assertTrue(np.isfinite(likelihood))


if __name__ == "__main__":
    unittest.main()
