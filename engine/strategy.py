# -*- coding: utf-8 -*-
"""股债风险平价策略引擎（逆波动60日 · 红利低波 / 中证全债）。

策略逻辑：
  - 每月首个交易日调仓；
  - 用过去 60 个交易日两资产收益率的标准差估计年化波动率；
  - 权重 ∝ 1/波动率（逆波动），归一化后得到股票/债券权重；
  - 单边交易成本 0.05%（合计 0.10%），按权重变动的一半 × 成本计；
  - 起始日 2006-01-04（红利低波全收益指数基期后首个交易日）。

该引擎为纯函数式实现，数据通过参数传入，便于测试与每日增量回放。
"""
from __future__ import annotations

import pandas as pd
import numpy as np

STOCKS = "divlv"
BONDS = "bond"
ASSETS = [STOCKS, BONDS]

TRADING_DAYS = 252
VOL_WINDOW = 60
COST = 0.0005
START = "2006-01-04"


def load_index(path: str) -> pd.Series:
    """读取中证指数 CSV，返回收盘价序列（日期索引）。"""
    d = pd.read_csv(path)
    d["日期"] = pd.to_datetime(d["日期"])
    s = d.set_index("日期")["收盘"].astype(float).sort_index()
    return s.dropna()


def build_frame(raw: dict[str, pd.Series], start: str = START) -> tuple[pd.DataFrame, pd.DataFrame]:
    """对齐两资产，返回 (价格, 日收益率)。"""
    idx = raw[STOCKS].index.union(raw[BONDS].index)
    idx = idx[idx >= pd.Timestamp(start)]
    df = pd.DataFrame({a: raw[a].reindex(idx).ffill() for a in ASSETS}).dropna()
    ret = df.pct_change().fillna(0.0)
    return df, ret


def risk_parity_weights(hist: pd.DataFrame, window: int = VOL_WINDOW) -> pd.Series:
    """逆波动风险平价权重；历史不足时返回 None（首日等权）。"""
    if len(hist) < window:
        return None
    r = hist[ASSETS].iloc[-window:]
    vol = r.std() * np.sqrt(TRADING_DAYS)
    inv = 1.0 / vol.clip(lower=1e-6)
    return inv / inv.sum()


def backtest(df: pd.DataFrame, ret: pd.DataFrame, window: int = VOL_WINDOW,
             cost: float = COST, freq: str = "M") -> pd.DataFrame:
    """按月调仓回测，返回含 equity / w_divlv / w_bond 的 DataFrame。"""
    periods = ret.index.to_period(freq)
    eq = pd.Series(1.0, index=ret.index)
    w_divlv = pd.Series(np.nan, index=ret.index)
    w_bond = pd.Series(np.nan, index=ret.index)
    cur = 1.0
    vals = None
    wprev = None

    for i, t in enumerate(ret.index):
        if i == 0 or periods[i] != periods[i - 1]:
            w = risk_parity_weights(ret.iloc[:i], window)
            if w is None:
                w = pd.Series({a: 1.0 / len(ASSETS) for a in ASSETS})
            w = w.reindex(ASSETS).fillna(0.0)
            if w.sum() <= 0:
                w = pd.Series({a: 1.0 / len(ASSETS) for a in ASSETS})
            w = w / w.sum()
            if cost > 0 and wprev is not None:
                cur *= 1.0 - cost * 0.5 * float(abs(w - wprev).sum())
            wprev = w.copy()
            vals = cur * w
            w_divlv.iloc[i] = w[STOCKS]
            w_bond.iloc[i] = w[BONDS]
        vals = vals * (1.0 + ret.loc[t])
        cur = float(vals.sum())
        eq.iloc[i] = cur

    out = pd.DataFrame({"equity": eq, "w_divlv": w_divlv, "w_bond": w_bond})
    out["w_divlv"] = out["w_divlv"].ffill()
    out["w_bond"] = out["w_bond"].ffill()
    return out


def perf(eq: pd.Series) -> dict:
    """绩效指标（与研究报告口径一致：夏普按无风险利率 0）。"""
    eq = eq.dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    r = eq.pct_change().dropna()
    dd = eq / eq.cummax() - 1.0
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    ann = eq.resample("YE").last().pct_change().dropna()
    return {
        "start": str(eq.index[0].date()),
        "end": str(eq.index[-1].date()),
        "years": round(yrs, 1),
        "cagr": round(cagr * 100, 2),
        "vol": round(float(r.std() * np.sqrt(TRADING_DAYS) * 100), 2),
        "mdd": round(float(dd.min() * 100), 2),
        "sharpe": round(float(r.mean() / r.std() * np.sqrt(TRADING_DAYS)), 2),
        "calmar": round(float(cagr / abs(dd.min())), 2),
        "total": round(float((eq.iloc[-1] / eq.iloc[0] - 1) * 100), 1),
        "pos_years": int((ann > 0).sum()),
        "n_years": len(ann),
    }


def run_all(raw_dir: str = "data/raw", start: str = START) -> tuple[pd.DataFrame, dict]:
    """读取原始数据 → 回测 → 返回 (日频结果, 绩效指标)。"""
    raw = {
        STOCKS: load_index(f"{raw_dir}/H20269.csv"),
        BONDS: load_index(f"{raw_dir}/H11001.csv"),
    }
    df, ret = build_frame(raw, start)
    out = backtest(df, ret)
    return out, perf(out["equity"])
