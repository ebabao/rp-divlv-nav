# -*- coding: utf-8 -*-
"""生成静态看板所需 data/ 同源接口（nav / meta / yearly）。"""
from __future__ import annotations

import json
import os
import sys
import datetime as dt

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine"))
import strategy as S  # noqa: E402

DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
TZ = dt.timezone(dt.timedelta(hours=8))


def main():
    out, m = S.run_all(RAW)
    eq = out["equity"]

    # 基准：100% 红利低波 / 100% 中证全债（同区间）
    raw = {S.STOCKS: S.load_index(os.path.join(RAW, "H20269.csv")),
           S.BONDS: S.load_index(os.path.join(RAW, "H11001.csv"))}
    df, _ = S.build_frame(raw)
    bench_div = df[S.STOCKS] / df[S.STOCKS].iloc[0]
    bench_bond = df[S.BONDS] / df[S.BONDS].iloc[0]

    # 净值曲线（每日）
    nav = {
        "dates": [d.strftime("%Y-%m-%d") for d in out.index],
        "equity": [round(float(x), 6) for x in eq.values],
        "bench_div": [round(float(x), 6) for x in bench_div.values],
        "bench_bond": [round(float(x), 6) for x in bench_bond.values],
        "w_divlv": [round(float(x), 6) for x in out["w_divlv"].values],
        "w_bond": [round(float(x), 6) for x in out["w_bond"].values],
    }
    with open(os.path.join(DATA, "nav.json"), "w", encoding="utf-8") as f:
        json.dump(nav, f, ensure_ascii=False, separators=(",", ":"))

    # 年度收益
    s = eq.resample("YE").last()
    s.iloc[0] = eq.iloc[0]
    yr = (s.pct_change() * 100).round(2)
    yearly = {
        "years": [str(i.year) for i in yr.index[1:]],
        "returns": [float(v) for v in yr.values[1:]],
    }
    with open(os.path.join(DATA, "yearly.json"), "w", encoding="utf-8") as f:
        json.dump(yearly, f, ensure_ascii=False)

    # 汇总指标
    summary = dict(m)
    summary.update({
        "name": "股债风险平价（逆波动60日）· 红利低波 / 中证全债",
        "rule": "每月首日按过去60交易日逆波动率分配红利低波与中证全债，单边成本0.05%",
        "latest_w_divlv": round(float(out["w_divlv"].iloc[-1]), 4),
        "latest_w_bond": round(float(out["w_bond"].iloc[-1]), 4),
        "avg_w_divlv": round(float(out["w_divlv"].mean()), 4),
        "max_w_divlv": round(float(out["w_divlv"].max()), 4),
    })
    with open(os.path.join(DATA, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    meta = {
        "schema": "rp-divlv-nav/v1",
        "name": summary["name"],
        "version": "v1.0",
        "start": m["start"],
        "end": m["end"],
        "bars": len(out),
        "as_of": m["end"],
        "synced_at": dt.datetime.now(TZ).strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "params": {"window": S.VOL_WINDOW, "cost": S.COST, "freq": "monthly", "start": S.START},
    }
    with open(os.path.join(DATA, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(json.dumps(m, ensure_ascii=False))
    print("latest weights:", summary["latest_w_divlv"], summary["latest_w_bond"])


if __name__ == "__main__":
    main()
