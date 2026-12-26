import unittest
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from abc_scanner import classify, indicators, detect_abc, simulate, completed_daily, DEFAULTS

def fixture():
    c = [100+i%2 for i in range(25)] + [96,92,85,79,72,81,86,89,87,83,78,80,84,87,91,95,99,103]
    return pd.DataFrame(dict(Open=np.array(c)+.1, High=np.array(c)+1, Low=np.array(c)-.5, Close=c), index=pd.date_range("2020-01-01", periods=len(c)))

class ScannerTests(unittest.TestCase):
    def test_class_boundaries(self):
        for change, cls in [(1,"B"),(-1,"B"),(1.001,"A"),(-1.001,"C"),(11,None)]:
            self.assertEqual(classify(change,1,10),cls)
    def test_indicators(self):
        prices=np.arange(100.,130.)
        d=pd.DataFrame(dict(Close=prices))
        r=indicators(d)
        self.assertAlmostEqual(r["BB Mid"].iloc[19],109.5)
        self.assertAlmostEqual(r["BB Lower"].iloc[19],109.5-2*np.sqrt(33.25))
        self.assertEqual(r.RSI.iloc[14],100)
    def test_all_three_classes_and_confirmation(self):
        cfg=dict(left=1,right=1,max_change=20)
        for cls, low in [("A",76),("B",71.5),("C",69)]:
            d=fixture()
            d.iloc[35,d.columns.get_loc("Low")]=low
            found=detect_abc(d,cfg)
            g=next(x for x in found if x["Bottom 2"]==d.index[35].date())
            self.assertEqual(g["Class"],cls)
            self.assertEqual(g["Confirmed"],d.index[36].date())
            self.assertLess(g["Close 1"],g["Lower BB 1"])
            self.assertTrue(g["Lower BB 2"]<g["Close 2"]<g["Upper BB 2"])
            self.assertTrue(g["RSI 1"]<30<100 and g["RSI 2"]>g["RSI 1"])
            self.assertEqual(detect_abc(d.iloc[:36],cfg),[])
    def test_reject_first_wick_only(self):
        d=fixture()
        d.iloc[29,d.columns.get_loc("Close")]=99
        d.iloc[29,d.columns.get_loc("High")]=100
        self.assertEqual(detect_abc(d,dict(left=1,right=1,max_change=20)),[])
    def test_intraday_candle_and_collision(self):
        d=pd.DataFrame(dict(Open=[100,100],High=[101,130],Low=[99,85],Close=[100,110]),index=pd.date_range("2020-01-01",periods=2))
        self.assertEqual(len(completed_daily(d,datetime(2020,1,2,14,0,tzinfo=ZoneInfo("Asia/Kolkata")))),1)
        self.assertEqual(simulate(d,0,90,95,DEFAULTS)["Outcome"],"Stop")

if __name__ == "__main__":
    unittest.main()
