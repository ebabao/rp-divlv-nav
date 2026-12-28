# -*- coding: utf-8 -*-
"""每日增量更新中证指数原始行情（H20269 红利低波全收益 / H11001 中证全债）。

流程：
  1. 读取 data/raw/*.csv 的本地最后日期；
  2. 通过中证指数官方接口（经 akshare index_hist_csindex）拉取该日期之后的增量；
  3. 校验（日期单调、收盘价为正、无重复）后合并写回；
  4. 输出机器可读结果 JSON，供 feed.py 写入 sync_audit.json。

幂等：接口暂无新数据时不做任何写入。失败时默认不覆盖本地数据（安全回退），
并把失败原因写入结果文件，由上游 workflow 记录。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
TZ = dt.timezone(dt.timedelta(hours=8))

# 指数代码 -> 本地文件
INDEXES = {
    "H20269": "H20269.csv",
    "H11001": "H11001.csv",
}

COLUMNS = [
    "日期", "指数代码", "指数中文全称", "指数中文简称", "指数英文全称", "指数英文简称",
    "开盘", "最高", "最低", "收盘", "涨跌", "涨跌幅", "成交量", "成交金额",
    "样本数量", "滚动市盈率",
]


def _last_date(path: str) -> pd.Timestamp:
    d = pd.read_csv(path, usecols=["日期"])
    return pd.to_datetime(d["日期"]).max()


def fetch_increment(code: str, start: str, end: str) -> pd.DataFrame:
    """拉取 (start, end] 区间行情；无数据返回空表。"""
    import akshare as ak

    df = ak.index_hist_csindex(symbol=code, start_date=start, end_date=end)
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=COLUMNS)
    return df


def validate(df: pd.DataFrame, name: str) -> None:
    if df.empty:
        return
    d = pd.to_datetime(df["日期"])
    if not d.is_monotonic_increasing:
        raise ValueError(f"{name}: 日期非单调递增")
    if d.duplicated().any():
        raise ValueError(f"{name}: 存在重复日期")
    close = pd.to_numeric(df["收盘"], errors="coerce")
    if close.isna().any() or (close <= 0).any():
        raise ValueError(f"{name}: 收盘价缺失或非正")


def update_one(code: str, fname: str, today: str, dry_run: bool = False) -> dict:
    path = os.path.join(RAW, fname)
    res = {"code": code, "file": fname, "status": "ok", "new_rows": 0,
           "last_before": None, "last_after": None, "error": None}
    if not os.path.exists(path):
        res["status"] = "error"
        res["error"] = f"本地文件不存在: {path}"
        return res
    last = _last_date(path)
    res["last_before"] = last.strftime("%Y-%m-%d")
    res["last_after"] = res["last_before"]
    start = last.strftime("%Y%m%d")
    end = today.replace("-", "")
    try:
        inc = fetch_increment(code, start, end)
    except Exception as e:  # noqa: BLE001
        res["status"] = "error"
        res["error"] = f"拉取失败: {type(e).__name__}: {str(e)[:200]}"
        return res
    if inc is None or len(inc) == 0:
        res["status"] = "noop"
        return res
    # 只保留本地最后日期之后的记录，避免重复
    inc = inc.copy()
    inc["日期"] = pd.to_datetime(inc["日期"]).dt.strftime("%Y-%m-%d")
    inc = inc[pd.to_datetime(inc["日期"]) > last]
    if len(inc) == 0:
        res["status"] = "noop"
        return res
    try:
        validate(inc, code)
    except Exception as e:  # noqa: BLE001
        res["status"] = "error"
        res["error"] = str(e)
        return res
    # 列对齐：缺失列补空
    for c in COLUMNS:
        if c not in inc.columns:
            inc[c] = None
    inc = inc[COLUMNS]
    res["new_rows"] = int(len(inc))
    res["last_after"] = str(inc["日期"].iloc[-1])
    if dry_run:
        res["status"] = "dry_run"
        return res
    old = pd.read_csv(path, dtype=str)
    merged = pd.concat([old, inc.astype(str)], ignore_index=True)
    merged.to_csv(path, index=False)
    res["status"] = "updated"
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=dt.datetime.now(TZ).strftime("%Y-%m-%d"),
                    help="拉取截止日期 YYYY-MM-DD（默认今天）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "_update_result.json"))
    args = ap.parse_args()

    results = []
    ok_all = True
    for code, fname in INDEXES.items():
        r = update_one(code, fname, args.date, args.dry_run)
        if r["status"] == "error":
            ok_all = False
        results.append(r)
        print(f"[{code}] {r['status']} new={r['new_rows']} "
              f"{r['last_before']} -> {r['last_after']}"
              + (f" ERR={r['error']}" if r["error"] else ""))

    payload = {
        "at": dt.datetime.now(TZ).strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "date": args.date,
        "run_id": "sync-" + args.date.replace("-", ""),
        "status": "ok" if ok_all else "partial_error",
        "source": "中证指数",
        "results": results,
        "new_rows_total": sum(r["new_rows"] for r in results),
    }
    if not args.dry_run:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
