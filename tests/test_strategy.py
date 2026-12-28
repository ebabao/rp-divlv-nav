# -*- coding: utf-8 -*-
"""回归测试：锁定策略绩效基准与关键工程约束。"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine"))

import strategy as S  # noqa: E402

RAW = os.path.join(ROOT, "data", "raw")

# 研究报告基准（2006-01-04 ~ 2026-12-25，月调仓，单边成本 0.05%）
BASELINE = {
    "start": "2006-01-04",
    "end": "2026-12-25",
    "years": 21.0,
    "cagr": 5.80,
    "vol": 2.24,
    "mdd": -3.48,
    "sharpe": 2.62,
    "calmar": 1.67,
    "total": 226.2,
    "pos_years": 20,
    "n_years": 20,
}


CUTOFF = "2026-12-25"


class TestBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 固定区间口径：锁定研究报告基准，避免每日新增行情导致回归失败
        raw = {
            S.STOCKS: S.load_index(os.path.join(RAW, "H20269.csv")),
            S.BONDS: S.load_index(os.path.join(RAW, "H11001.csv")),
        }
        cut = pd.Timestamp(CUTOFF)
        raw = {k: v.loc[:cut] for k, v in raw.items()}
        df, ret = S.build_frame(raw)
        cls.out = S.backtest(df, ret)
        cls.m = S.perf(cls.out["equity"])

    def test_metrics_match_research(self):
        for k, v in BASELINE.items():
            got = self.m[k]
            if isinstance(v, str):
                self.assertEqual(got, v, k)
            else:
                self.assertAlmostEqual(float(got), float(v), places=2, msg=k)

    def test_weights_sum_to_one(self):
        w = self.out[["w_divlv", "w_bond"]].sum(axis=1)
        self.assertTrue(np.allclose(w, 1.0, atol=1e-9))

    def test_weights_within_bounds(self):
        self.assertGreater(self.out["w_divlv"].min(), 0.0)
        self.assertLess(self.out["w_divlv"].max(), 1.0)

    def test_equity_positive_and_finite(self):
        self.assertTrue((self.out["equity"] > 0).all())
        self.assertTrue(np.isfinite(self.out["equity"]).all())

    def test_no_lookahead_first_rebalance(self):
        # 首日历史不足 60 日 → 等权 50/50
        first = self.out.iloc[0]
        self.assertAlmostEqual(first["w_divlv"], 0.5)
        self.assertAlmostEqual(first["w_bond"], 0.5)

    def test_rebalance_monthly(self):
        changes = self.out["w_divlv"].diff().abs() > 1e-12
        # 每月最多一次调仓变化（首日之后）
        months = self.out.index[changes].to_period("M")
        self.assertEqual(len(months), len(set(months)))


class TestInvVolLogic(unittest.TestCase):
    def test_inverse_vol_direction(self):
        # 构造股票波动大、债券波动小的收益率，股票权重应更小
        idx = pd.date_range("2020-01-01", periods=80, freq="B")
        r = pd.DataFrame({
            "divlv": np.random.RandomState(1).normal(0, 0.02, 80),
            "bond": np.random.RandomState(2).normal(0, 0.001, 80),
        }, index=idx)
        w = S.risk_parity_weights(r, window=60)
        self.assertLess(w["divlv"], w["bond"])

    def test_short_history_returns_none(self):
        idx = pd.date_range("2020-01-01", periods=10, freq="B")
        r = pd.DataFrame({"divlv": 0.0, "bond": 0.0}, index=idx)
        self.assertIsNone(S.risk_parity_weights(r, window=60))


class TestCost(unittest.TestCase):
    def test_cost_reduces_equity(self):
        raw = {S.STOCKS: S.load_index(os.path.join(RAW, "H20269.csv")),
               S.BONDS: S.load_index(os.path.join(RAW, "H11001.csv"))}
        df, ret = S.build_frame(raw)
        free = S.backtest(df, ret, cost=0.0)
        paid = S.backtest(df, ret, cost=0.001)
        self.assertLess(paid["equity"].iloc[-1], free["equity"].iloc[-1])


if __name__ == "__main__":
    unittest.main()
