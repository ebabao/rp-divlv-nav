# -*- coding: utf-8 -*-
"""生成参考看板风格的同源数据接口（nav / weights / signal / meta / sync_audit）。

幂等：接口内容（含数据指纹）未变化时不重写文件，避免每日无意义提交。
同步审计：读取 scripts/update_data.py 写出的 data/_update_result.json 并追加到
data/sync_audit.json，保留最近 60 条记录。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import datetime as dt

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine"))
import strategy as S  # noqa: E402

DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
TZ = dt.timezone(dt.timedelta(hours=8))
AUDIT_MAX = 60
UPDATE_RESULT = os.path.join(DATA, "_update_result.json")


def _canon(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _dump(name, obj, fingerprint=None) -> bool:
    """写入接口文件；内容未变化时跳过。返回是否写入。"""
    path = os.path.join(DATA, name)
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if fingerprint is not None:
        payload = '{"_fp":"' + fingerprint + '",' + payload.lstrip("{")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                if f.read() == payload:
                    return False
        except OSError:
            pass
    with open(path, "w", encoding="utf-8") as f:
        f.write(payload)
    return True


def _metrics(eq: pd.Series) -> dict:
    eq = eq.dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    r = eq.pct_change().dropna()
    dd = eq / eq.cummax() - 1.0
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    monthly = eq.resample("ME").last().pct_change().dropna()
    return {
        "total_return": round(float((eq.iloc[-1] / eq.iloc[0] - 1) * 100), 4),
        "cagr": round(float(cagr * 100), 4),
        "vol_ann": round(float(r.std() * np.sqrt(S.TRADING_DAYS) * 100), 4),
        "sharp": round(float(r.mean() / r.std() * np.sqrt(S.TRADING_DAYS)), 4),
        "max_drawdown": round(float(-dd.min() * 100), 4),
        "calmar": round(float(cagr / abs(dd.min())), 4),
        "final_nav": round(float(eq.iloc[-1] / eq.iloc[0]), 4),
        "month_win": round(float((monthly > 0).mean() * 100), 2),
        "trades": 0,
        "turnover": 0.0,
    }


def _rebalance_table(out: pd.DataFrame) -> list[dict]:
    """每月首个交易日（引擎调仓日）的完整调仓历史。"""
    wd = out["w_divlv"]
    # 调仓日：权重发生变化或每月首个交易日
    periods = wd.index.to_period("M")
    rows = []
    prev = None
    for i, t in enumerate(wd.index):
        is_first = (i == 0) or (periods[i] != periods[i - 1])
        if not is_first:
            continue
        v = float(wd.iloc[i])
        if prev is None:
            kind, turn = "首次建仓", 0.0
        elif abs(v - prev) > 1e-9:
            kind, turn = "月调仓", abs(v - prev)
        else:
            kind, turn = "月调仓（权重不变）", 0.0
        rows.append({"date": t.strftime("%Y-%m-%d"), "w_divlv": round(v, 4),
                     "w_bond": round(1.0 - v, 4), "turnover": round(turn * 100, 2),
                     "kind": kind})
        prev = v
    return rows


def _data_fingerprint() -> str:
    h = hashlib.sha256()
    for name in ("H20269.csv", "H11001.csv"):
        p = os.path.join(RAW, name)
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def _load_audit() -> dict:
    p = os.path.join(DATA, "sync_audit.json")
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict) and isinstance(d.get("runs"), list):
                return d
        except Exception:  # noqa: BLE001
            pass
    return {"runs": [], "last_run": None}


def _append_audit(audit: dict, result: dict | None) -> dict:
    now = dt.datetime.now(TZ).strftime("%Y-%m-%dT%H:%M:%S+08:00")
    if result:
        status = "ok" if result.get("status") == "ok" else result.get("status", "error")
        run_id = result.get("run_id") or ("sync-" + str(result.get("date", now[:10])).replace("-", ""))
        entry = {
            "run_id": run_id,
            "at": result.get("at") or now,
            "status": status,
            "source": result.get("source", "中证指数"),
            "new": int(result.get("new_rows_total", 0)),
            "fallback": bool(result.get("fallback", False)),
            "reconcile_pp": result.get("reconcile_pp", 0),
        }
    else:
        # 本地手动重建（无更新结果文件）：仅当审计为空时补一条基线记录，避免刷屏
        if audit.get("runs"):
            return audit
        run_id = "manual-" + now[:10].replace("-", "")
        entry = {"run_id": run_id, "at": now, "status": "ok", "source": "中证指数",
                 "new": 0, "fallback": False, "reconcile_pp": 0}
    runs = list(audit.get("runs", []))
    old = next((r for r in runs if r.get("run_id") == run_id), None)
    if old is not None and all(old.get(k) == entry[k] for k in
                               ("status", "source", "new", "fallback", "reconcile_pp")):
        entry["at"] = old.get("at", entry["at"])
    runs = [r for r in runs if r.get("run_id") != run_id]
    runs.append(entry)
    runs = runs[-AUDIT_MAX:]
    return {"schema": "rp-divlv-nav/sync_audit/v1", "runs": runs,
            "last_run": runs[-1]["at"] if runs else None}


def main():
    out, m = S.run_all(RAW)
    eq = out["equity"]
    raw = {S.STOCKS: S.load_index(os.path.join(RAW, "H20269.csv")),
           S.BONDS: S.load_index(os.path.join(RAW, "H11001.csv"))}
    df, ret = S.build_frame(raw)

    # 基准：50/50 等权月度再平衡（同成本口径）
    bench_eq = pd.Series(1.0, index=ret.index)
    w = pd.Series({S.STOCKS: 0.5, S.BONDS: 0.5})
    cur, vals, wprev = 1.0, None, None
    periods = ret.index.to_period("M")
    for i, t in enumerate(ret.index):
        if i == 0 or periods[i] != periods[i - 1]:
            if wprev is not None:
                cur *= 1.0 - S.COST * 0.5 * float(abs(w - wprev).sum())
            wprev = w.copy()
            vals = cur * w
        vals = vals * (1.0 + ret.loc[t])
        cur = float(vals.sum())
        bench_eq.iloc[i] = cur

    dates = [d.strftime("%Y-%m-%d") for d in out.index]
    nav_series = eq / eq.iloc[0]
    bench_series = bench_eq / bench_eq.iloc[0]
    dd = (nav_series / nav_series.cummax() - 1.0) * 100

    metrics = _metrics(nav_series)
    bench_metrics = _metrics(bench_series)

    monthly = nav_series.resample("ME").last().pct_change().dropna() * 100
    monthly_list = [{"month": i.strftime("%Y-%m"), "ret_pct": round(float(v), 2)}
                    for i, v in monthly.items()]

    yearly_list = []
    for y in sorted(set(nav_series.index.year)):
        sub = nav_series[nav_series.index.year == y]
        if len(sub) < 2:
            continue
        y_total = (sub.iloc[-1] / sub.iloc[0] - 1) * 100
        y_r = sub.pct_change().dropna()
        y_dd = (sub / sub.cummax() - 1.0).min() * 100
        yearly_list.append({
            "year": int(y),
            "total_return_pct": round(float(y_total), 2),
            "annual_return_pct": round(float(y_total), 2),
            "max_drawdown_pct": round(float(-y_dd), 2),
            "return_dd_ratio": round(float(y_total / abs(y_dd)), 2) if y_dd < 0 else None,
            "std_pct": round(float(y_r.std() * np.sqrt(S.TRADING_DAYS) * 100), 2),
            "sharpe": round(float(y_r.mean() / y_r.std() * np.sqrt(S.TRADING_DAYS)), 2),
        })

    rebal = _rebalance_table(out)
    turns = [r["turnover"] for r in rebal if r["kind"].startswith("月调仓")]
    metrics["trades"] = max(len(rebal) - 1, 0)
    metrics["turnover"] = round(float(np.mean(turns)) if turns else 0.0, 2)

    fp = _data_fingerprint()
    written = []

    nav = {
        "schema": "rp-divlv-nav/v2",
        "as_of": m["end"],
        "start": m["start"],
        "bars": len(out),
        "fingerprint": fp,
        "dates": dates,
        "nav": [round(float(x), 6) for x in nav_series.values],
        "dd": [round(float(x), 4) for x in dd.values],
        "bench": [round(float(x), 6) for x in bench_series.values],
        "metrics": metrics,
        "benchmark_equal_weight": bench_metrics,
        "monthly": monthly_list,
        "yearly": yearly_list,
    }
    if _dump("nav.json", nav):
        written.append("nav.json")

    weights = {
        "schema": "rp-divlv-nav/weights/v1",
        "as_of": m["end"],
        "fingerprint": fp,
        "wmean_asset": {
            "红利低波全收益": round(float(out["w_divlv"].mean() * 100), 2),
            "中证全债": round(float(out["w_bond"].mean() * 100), 2),
        },
        "class_weight": {
            "股票": round(float(out["w_divlv"].mean() * 100), 2),
            "债券": round(float(out["w_bond"].mean() * 100), 2),
        },
        "L_mean": 1.0,
        "n_rebalance": metrics["trades"],
        "avg_turnover": metrics["turnover"],
        "series": {
            "dates": dates,
            "w_divlv": [round(float(x) * 100, 2) for x in out["w_divlv"].values],
            "w_bond": [round(float(x) * 100, 2) for x in out["w_bond"].values],
        },
    }
    if _dump("weights.json", weights):
        written.append("weights.json")

    latest_w = out["w_divlv"].iloc[-1]
    latest_rebal = rebal[-1]
    signal = {
        "schema": "rp-divlv-nav/signal/v2",
        "as_of": m["end"],
        "fingerprint": fp,
        "current": [
            {"name": "红利低波全收益", "code": "H20269", "role": "股票",
             "weight": round(float(latest_w * 100), 2),
             "price": round(float(raw[S.STOCKS].iloc[-1]), 2),
             "date": raw[S.STOCKS].index[-1].strftime("%Y-%m-%d")},
            {"name": "中证全债", "code": "H11001", "role": "债券",
             "weight": round(float((1 - latest_w) * 100), 2),
             "price": round(float(raw[S.BONDS].iloc[-1]), 2),
             "date": raw[S.BONDS].index[-1].strftime("%Y-%m-%d")},
        ],
        "current_exposure": 1.0,
        "reason": "每月首个交易日按过去60交易日逆波动率再平衡",
        "drawdown": round(float(dd.iloc[-1]), 2),
        "latest_rebalance": {"date": latest_rebal["date"],
                             "kind": latest_rebal["kind"],
                             "turnover": latest_rebal["turnover"]},
        "rebalances": [{"date": r["date"],
                        "names": f"红利低波 {r['w_divlv']*100:.1f}% / 中证全债 {r['w_bond']*100:.1f}%",
                        "w_divlv": round(r["w_divlv"] * 100, 2),
                        "w_bond": round(r["w_bond"] * 100, 2),
                        "turnover": r["turnover"],
                        "exposure": 100.0, "kind": r["kind"]} for r in rebal],
        "n_rebalances": len(rebal),
    }
    if _dump("signal.json", signal):
        written.append("signal.json")

    # 同步审计
    update = None
    if os.path.exists(UPDATE_RESULT):
        try:
            with open(UPDATE_RESULT, encoding="utf-8") as f:
                update = json.load(f)
        except Exception:  # noqa: BLE001
            update = None
    audit = _append_audit(_load_audit(), update)
    if _dump("sync_audit.json", audit):
        written.append("sync_audit.json")

    sync_ok = bool(update is None or update.get("status") == "ok")
    meta = {
        "schema": "rp-divlv-nav/meta/v2",
        "name": "股债风险平价（逆波动60日）· 红利低波 / 中证全债",
        "version": "v1.1",
        "source": "中证指数 H20269 / H11001",
        "basis": "月频调仓 · 过去60交易日逆波动风险平价 · 单边成本0.05%",
        "as_of": m["end"],
        "start": m["start"],
        "bars": len(out),
        "fingerprint": fp,
        "params_fp": "win60_cost5bp_monthly",
        "target_assessment": {"sharpe_min": 1.5, "mdd_max": 0.05, "cagr_min": 0.04},
        "sync": {"last_sync": m["end"],
                 "status": "ok" if sync_ok else "partial_error",
                 "source": "中证指数", "fallback": False,
                 "last_data_update": (update or {}).get("date", m["end"]),
                 "new_rows": (update or {}).get("new_rows_total", 0)},
        "policy": {"idempotency": "数据指纹未变则不重写接口"},
    }
    if _dump("meta.json", meta):
        written.append("meta.json")

    print(json.dumps(metrics, ensure_ascii=False))
    print("bench:", json.dumps(bench_metrics, ensure_ascii=False))
    print("rebalance count:", metrics["trades"], "written:", written)


if __name__ == "__main__":
    main()
