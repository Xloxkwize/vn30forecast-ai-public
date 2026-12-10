"""Tín hiệu giao dịch VN30F1M từ dự báo của mô hình (dùng lại đúng luật của bước 5).

f̂ (bps) = (a + b·r̂) · 10^4, với a, b của calibration Spot→F1M trong gói mô hình.
Ngưỡng (bps) = chi phí khứ hồi (phí + trượt giá + thuế) + buffer + z × độ lệch chuẩn phần dư.
f̂ > +ngưỡng: BUY; f̂ < −ngưỡng: SELL; còn lại: HOLD (giữ vị thế).
"""
from __future__ import annotations

import numpy as np

from vn30.m2_5_giao_dich.bundle import signal_from_logret
from vn30.m2_5_giao_dich.strategy import make_signals, roundtrip_cost_bps

DIRECTION = {1: "MUA", -1: "BÁN", 0: "GIỮ VỊ THẾ"}


def f_hat_bps(bundle: dict, r_hat) -> float:
    return float(f_hat_bps_batch(bundle, np.atleast_1d(r_hat))[0])


def f_hat_bps_batch(bundle: dict, r_hat: np.ndarray) -> np.ndarray:
    c = bundle["calibration"]
    return (c["a"] + c["b"] * np.asarray(r_hat, float)) * 1e4


def threshold_bps(bundle: dict, ref_price: float) -> float:
    tc = bundle["trading"]
    return float(roundtrip_cost_bps(ref_price, tc) + tc["safety_buffer_bps"]
                 + bundle["z"] * bundle["calibration"]["resid_std_bps"])


def signals_from_logret(bundle: dict, r_hat: np.ndarray, ref_price: np.ndarray) -> np.ndarray:
    c = bundle["calibration"]
    tc = bundle["trading"]
    f = (c["a"] + c["b"] * np.asarray(r_hat, float)) * 1e4
    return make_signals(f, np.asarray(ref_price, float), bundle["z"], c["resid_std_bps"], tc)


def signal_for_last_bar(bundle: dict, r_hat: float, ref_price: float) -> dict:
    """Thẻ tín hiệu của nến cần dự báo gần nhất."""
    f = f_hat_bps(bundle, r_hat)
    sig = int(signal_from_logret(bundle, r_hat, ref_price))
    return {"direction": DIRECTION[sig], "signal": sig, "f_hat_bps": f,
            "threshold_bps": threshold_bps(bundle, ref_price), "ref_price": float(ref_price),
            "stop_loss": None, "take_profit": None}  # môđun 2.5 chưa xuất SL/TP
