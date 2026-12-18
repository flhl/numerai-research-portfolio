from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from research import AVAILABILITY_LAG, development_folds, numerai_corr, run, synthetic_inputs


class ResearchTests(unittest.TestCase):
    def test_corr_perfect_order(self):
        scores = np.arange(5, dtype=float)
        self.assertGreater(numerai_corr(scores, scores), 0.99)
        self.assertAlmostEqual(numerai_corr(-scores, scores), -numerai_corr(scores, scores))

    def test_strict_purge_excludes_boundary(self):
        start = pd.Timestamp("2019-01-04")
        cutoff = start - AVAILABILITY_LAG
        history_dates = pd.Series([cutoff - pd.Timedelta(days=1), cutoff])
        history = pd.DataFrame({"date": history_dates.dt.strftime("%Y-%m-%d")})
        dev_dates = pd.Series([start])
        dev = pd.DataFrame({"date": dev_dates.dt.strftime("%Y-%m-%d")})
        _, _, train, _, validation = next(development_folds(history, history_dates, dev, dev_dates))
        self.assertEqual(len(train), 1)
        self.assertEqual(len(validation), 1)

    def test_synthetic_end_to_end(self):
        with TemporaryDirectory() as scratch:
            output = Path(scratch) / "results"
            summary = run(synthetic_inputs(), output, synthetic=True)
            scores = pd.read_csv(output / "corr-by-date.csv")
            self.assertEqual(summary["source"], "synthetic")
            self.assertEqual(summary["folds"], 7)
            self.assertTrue(scores["date"].is_unique)
            self.assertEqual(len(scores), summary["metrics"]["lightgbm"]["dates"])
            self.assertTrue(np.isfinite(scores[["ridge", "lightgbm"]]).all().all())
            self.assertEqual({p.name for p in output.iterdir()},
                             {"summary.json", "fold-coverage.csv", "corr-by-date.csv"})


if __name__ == "__main__":
    unittest.main()
