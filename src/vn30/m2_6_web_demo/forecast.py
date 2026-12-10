"""Dự báo giá đóng cửa nến kế tiếp bằng gói mô hình (môđun 2.5), dùng cho Web Demo.

Cửa sổ bám đúng `SplitData.windows` của lúc train:
- nến cần dự báo j phải có `pos >= 1` (không dự báo nến đầu phiên);
- `cross_day_window = False` (bước 5): chỉ dùng nến trong CÙNG NGÀY trước j;
- `cross_day_window = True` (bước 5b): dùng L nến liền trước j, được vượt qua ngày;
- `ln = min(số nến được dùng, L)`, dữ liệu thật đặt ở ĐẦU cửa sổ, phần thiếu đệm 0 ở CUỐI;
- chuẩn hóa bằng `feat_mu/feat_sd` của gói mô hình (fit trên Train lúc train), dự báo = trung bình các seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

N_SAME_DAY = 0  # tài liệu hóa: cross_day_window = False nghĩa là chỉ dùng nến trong ngày


def predict_logret_batch(bundle: dict, windows: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Dự báo log-return VN30 đã chuẩn hóa, giải chuẩn. windows: (n, L, n_features) ĐẶC TRƯNG GỐC."""
    mu = np.asarray(bundle["feat_mu"], dtype=np.float64)
    sd = np.asarray(bundle["feat_sd"], dtype=np.float64)
    x = ((np.asarray(windows, dtype=np.float64) - mu) / sd).astype(np.float32)
    xt = torch.from_numpy(x)
    ln = torch.from_numpy(np.asarray(lengths, dtype=np.int64))
    with torch.no_grad():
        preds = np.mean([net(xt, ln).numpy() for net in bundle["nets"]], axis=0)
    return preds.astype(np.float64) * float(bundle["y_std"]) + float(bundle["y_mean"])


def target_windows(df: pd.DataFrame, feats_raw: np.ndarray, bundle: dict,
                   start=None, end=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cửa sổ cho các nến cần dự báo trong [start, end). Trả về (vidx, windows, lengths)."""
    L = int(bundle["hp"]["lookback"])
    cross_day = bool(bundle.get("cross_day_window", False))
    pos = df["pos"].to_numpy()
    idx = np.flatnonzero(pos >= 1)
    if start is not None or end is not None:
        d = df["Date"].to_numpy()[idx]
        keep = np.ones(len(idx), dtype=bool)
        if start is not None:
            keep &= d >= np.datetime64(pd.Timestamp(start))
        if end is not None:
            keep &= d < np.datetime64(pd.Timestamp(end))
        idx = idx[keep]
    avail = idx if cross_day else pos[idx]
    lengths = np.minimum(avail, L).astype(np.int64)
    X = np.zeros((len(idx), L, feats_raw.shape[1]), dtype=np.float32)
    for k, (j, ln) in enumerate(zip(idx, lengths)):
        X[k, :ln] = feats_raw[j - ln:j]
    return idx, X, lengths


def forecast_frame(bundle: dict, df: pd.DataFrame, feats_raw: np.ndarray,
                   start=None, end=None) -> pd.DataFrame:
    """Bảng dự báo: Date, j, prev_close, pred_logret, pred_close, actual_close (nếu đã có giá thật)."""
    idx, X, lengths = target_windows(df, feats_raw, bundle, start, end)
    if len(idx) == 0:
        return pd.DataFrame(columns=["Date", "j", "prev_close", "pred_logret", "pred_close", "actual_close"])
    r_hat = predict_logret_batch(bundle, X, lengths)
    close = df["Close"].to_numpy(float)
    return pd.DataFrame({"Date": df["Date"].to_numpy()[idx], "j": idx,
                         "prev_close": close[idx - 1], "pred_logret": r_hat,
                         "pred_close": close[idx - 1] * np.exp(r_hat), "actual_close": close[idx]})


def naive_frame(df: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Chuẩn Naive (giữ nguyên giá nến trước) trên cùng tập nến, để so sánh."""
    pos = df["pos"].to_numpy()
    idx = np.flatnonzero(pos >= 1)
    if start is not None or end is not None:
        d = df["Date"].to_numpy()[idx]
        keep = np.ones(len(idx), dtype=bool)
        if start is not None:
            keep &= d >= np.datetime64(pd.Timestamp(start))
        if end is not None:
            keep &= d < np.datetime64(pd.Timestamp(end))
        idx = idx[keep]
    close = df["Close"].to_numpy(float)
    return pd.DataFrame({"Date": df["Date"].to_numpy()[idx], "j": idx, "prev_close": close[idx - 1],
                         "pred_close": close[idx - 1], "actual_close": close[idx]})
