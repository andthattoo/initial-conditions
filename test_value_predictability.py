import json
import unittest

import numpy as np

from value_predictability import _fit_fold, diagnostic


class ValuePredictabilityTest(unittest.TestCase):
    def test_smooth_table_and_permutation_control(self):
        rng = np.random.default_rng(42)
        t = np.arange(192)
        angle = t[:, None] * (2*np.pi/192) * [1,3,7]
        signal = np.column_stack((np.cos(angle), np.sin(angle)))
        table = (signal @ rng.standard_normal((6,512))).reshape(192,4,128)
        report = diagnostic(table, 11*t)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["folds"]*report["held_out_per_fold"], 192)
        self.assertGreater(min(report["methods"]["fourier_8"]["r2"]), .9999)
        self.assertLess(report["methods"]["permuted_fourier_8"]["mean_r2"], .1)

    def test_holdout_cannot_change_predictions_or_baseline(self):
        rng = np.random.default_rng(88)
        x = rng.normal(size=(192,18))
        table = rng.normal(size=(192,4,128))
        test = rng.permutation(192)[:32]
        before, mean = _fit_fold(x,table,test)
        table[test] = np.nan
        after, new_mean = _fit_fold(x,table,test)
        np.testing.assert_array_equal(before,after)
        np.testing.assert_array_equal(mean,new_mean)
        np.testing.assert_allclose(mean,np.nanmean(table,axis=0))


if __name__ == "__main__":
    unittest.main()
