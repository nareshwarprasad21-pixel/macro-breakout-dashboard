import unittest
import numpy as np
import pandas as pd
from dual_rs_engine import week_cutoff, benchmark_sessions, relative_series, classify_history


class DualRSTests(unittest.TestCase):
    def test_week_cutoff(self):
        self.assertEqual(week_cutoff("2026-12-18 15:10"), pd.Timestamp("2026-12-11"))
        self.assertEqual(week_cutoff("2026-12-18 16:01"), pd.Timestamp("2026-12-18"))
        self.assertEqual(week_cutoff("2026-12-16 12:00", True), pd.Timestamp("2026-12-18"))
        self.assertEqual(week_cutoff("2026-12-19 12:00"), pd.Timestamp("2026-12-18"))

    def test_ratios_and_missing_weeks(self):
        dates = pd.date_range("2023-01-06", periods=90, freq="W-FRI")
        n = pd.Series(np.full(90, 100.0), index=dates)
        s = pd.Series(np.arange(100.0, 190.0), index=dates)
        weeks = benchmark_sessions(n, dates[-1])
        result = relative_series(s, n, weeks)
        self.assertAlmostEqual(result["RS 16W"].iloc[-1], 189/173-1)
        self.assertAlmostEqual(result["RS 52W"].iloc[-1], 189/137-1)
        result = relative_series(s.drop(dates[-17]), n, weeks)
        self.assertTrue(pd.isna(result["RS 16W"].iloc[-1]))
        result = relative_series(s.drop(dates[-1]), n, weeks)
        self.assertTrue(pd.isna(result["RS 52W"].iloc[-1]))

    def test_signals(self):
        values = [(-.1, -.2), (.1, -.2), (.1, .2), (.2, .1), (0, .1),
                  (.3, .1), (.1, -.1), (-.1, -.1), (np.nan, .1), (.1, .1)]
        frame = pd.DataFrame(values, columns=["RS 16W", "RS 52W"],
                             index=pd.date_range("2025-01-03", periods=len(values), freq="W-FRI"))
        result = classify_history(frame)
        self.assertEqual(result.Signal.tolist(), ["AVOID", "WAIT", "FRESH BUY", "HOLD",
                         "NEUTRAL", "HOLD", "FRESH SELL", "AVOID", "DATA UNAVAILABLE", "HOLD"])
        self.assertEqual(result["Signal Week"].iloc[5], frame.index[2])
        self.assertEqual(result["Signal Week"].iloc[7], frame.index[6])
        self.assertTrue(pd.isna(result["Signal Week"].iloc[-1]))


if __name__ == "__main__":
    unittest.main()
