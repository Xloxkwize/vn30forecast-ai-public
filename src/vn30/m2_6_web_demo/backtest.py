"""Backtest một dải ngày bằng chính engine của bước 5 (phí, trượt giá, thuế) và ba chuẩn so sánh.

Dùng cho Web Demo khi người dùng chọn khoảng ngày trên dữ liệu mẫu / dữ liệu upload.
Kết quả chính thức của đề tài KHÔNG tính lại ở đây — xem `results.py` (đọc CSV đã lưu).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vn30.m2_4_du_bao.metrics import compute_metrics
from vn30.m2_5_giao_dich.strategy import backtest, benchmark_signals, execution_table
from vn30.m2_6_web_demo import forecast as fc_mod
from vn30.m2_6_web_demo import signals as sig_mod

BENCHMARKS = ("EMA9_21", "Daily_BuyHold", "NoTrade")


def _futures_frame(fut_raw: pd.DataFrame) -> pd.DataFrame:
    """Khung phái sinh cho `execution_table`: Date, Open, Close (số)."""
    f = fut_raw[["Date", "Open", "Close"]].copy()
    f["Date"] = pd.to_datetime(f["Date"], errors="coerce")
    f["Open"] = pd.to_numeric(f["Open"], errors="coerce")
    f["Close"] = pd.to_numeric(f["Close"], errors="coerce")
    return f.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)


def run(bundle: dict, df: pd.DataFrame, feats_raw: np.ndarray, fut_raw: pd.DataFrame,
        start, end, slippage_ticks=None, tax=True) -> dict:
    """Backtest mô hình và ba chuẩn trên [start, end). Trả về dict sẵn cho giao diện."""
    tc = bundle["trading"]
    fc = fc_mod.forecast_frame(bundle, df, feats_raw, start, end)
    if fc.empty:
        return {"summary": pd.DataFrame(), "equity": pd.DataFrame(), "trades": pd.DataFrame(),
                "forecast": fc, "metrics": {}, "signals": pd.DataFrame()}

    tab = execution_table(df, fc["j"].to_numpy(), _futures_frame(fut_raw))
    r_hat = fc["pred_logret"].to_numpy()
    sig = sig_mod.signals_from_logret(bundle, r_hat, tab["ref_price"].to_numpy())

    rows, details = [], {}
    for name, s in {"model": sig, **benchmark_signals(df, tab)}.items():
        res, det = backtest(tab, s, tc, slippage_ticks=slippage_ticks, tax=tax, keep_detail=True)
        rows.append({"strategy": name, **res})
        details[name] = det

    f_hat = sig_mod.f_hat_bps_batch(bundle, r_hat)
    metrics = {
        "model": compute_metrics(fc["actual_close"], fc["pred_close"], fc["prev_close"]),
        "naive": compute_metrics(fc["actual_close"], fc["prev_close"], fc["prev_close"], has_direction=False),
    }
    return {"summary": pd.DataFrame(rows), "equity": pd.DataFrame({"Date": tab["Date"],
                                                                   "equity": details["model"]["equity_bar"]}),
            "trades": details["model"]["trades"], "forecast": fc, "metrics": metrics,
            "signals": pd.DataFrame({"Date": tab["Date"], "signal": sig, "f_hat_bps": f_hat,
                                     "ref_price": tab["ref_price"].to_numpy()})}
