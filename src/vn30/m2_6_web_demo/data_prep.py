"""Chuẩn bị dữ liệu cho Web Demo: kiểm tra cột, nối lịch sử, tính đặc trưng đúng thứ tự của gói mô hình.

Quy tắc:
- Dữ liệu chỉ được đi qua đúng đường của lúc train: `load_prices` (làm sạch, thêm `day`/`pos`) rồi
  `build_features` với bốn nhóm đặc trưng của bước 5. Nhờ vậy dự báo của web trùng dự báo của pipeline.
- Thứ tự cột lấy theo `bundle["features"]` (24 cột), không tự sắp lại.
- File upload/live được nối vào lịch sử mẫu trước khi tính đặc trưng, để các chỉ báo liên tục qua phiên
  (SMA50, Ichimoku Span B 52 nến, EMA26, RSI Wilder 14) có đủ dữ liệu khởi động.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from vn30.m2_2_du_lieu.data import load_prices
from vn30.m2_2_du_lieu.features import build_features

REPO = Path(__file__).resolve().parents[3]
SPOT_CSV = REPO / "data" / "processed" / "VN30_Spot_5m_2023_2026_ext.csv"
FUTURES_CSV = REPO / "data" / "processed" / "VN30F1M_5m_2023_2026_ext.csv"
SPOT_LIVE_CSV = REPO / "data" / "live" / "VN30_Spot_5m_live.csv"
FUTURES_LIVE_CSV = REPO / "data" / "live" / "VN30F1M_5m_live.csv"
GROUPS = ["ohlcv", "context", "technical", "futures"]
REQUIRED = ["Date", "Open", "High", "Low", "Close", "Volume"]
# Bốn đặc trưng phụ thuộc dữ liệu phái sinh; thiếu file futures thì không dựng được cửa sổ đúng lúc train.
FUTURES_FEATURES = ["futures.basis", "futures.fut_ret", "futures.fut_log_volume", "futures.fut_missing"]


def read_csv(source, kind: str) -> pd.DataFrame:
    """Đọc CSV (đường dẫn hoặc file upload) và kiểm tra cột bắt buộc. `kind`: "VN30" hoặc "VN30F1M"."""
    df = pd.read_csv(source)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"File {kind} thiếu cột {missing}; các cột hiện có: {list(df.columns)}")
    if "Date" not in df.columns or df.empty:
        raise ValueError(f"File {kind} không có dòng dữ liệu nào.")
    return df


def load_builtin(live: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dữ liệu VN30 và VN30F1M, 5 phút.

    `live=True` đọc `data/live/` (dữ liệu đã nối thêm nến mới, do `m2_2_du_lieu/live.py` cập nhật);
    thiếu tệp live thì quay về `data/processed/` để web không vỡ.
    """
    if live and SPOT_LIVE_CSV.exists() and FUTURES_LIVE_CSV.exists():
        return pd.read_csv(SPOT_LIVE_CSV), pd.read_csv(FUTURES_LIVE_CSV)
    return pd.read_csv(SPOT_CSV), pd.read_csv(FUTURES_CSV)


def _ensure_oi(fut: pd.DataFrame) -> pd.DataFrame:
    """API DNSE không có OpenInterest; thêm cột rỗng như `build_extended_data.py` (bước 5 không dùng OI)."""
    return fut if "OpenInterest" in fut.columns else fut.assign(OpenInterest=np.nan)


def _first_date(df: pd.DataFrame) -> pd.Timestamp:
    return pd.to_datetime(df["Date"], errors="coerce").min()


def combine_with_history(new_spot: pd.DataFrame, new_fut: pd.DataFrame,
                         history_spot: pd.DataFrame, history_fut: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ghép dữ liệu mới vào SAU lịch sử mẫu để đủ nến khởi động cho chỉ báo kỹ thuật.

    Chỉ lấy phần lịch sử TRƯỚC ngày đầu tiên của dữ liệu mới; trùng `Date` thì bản mới thắng.
    """
    start = _first_date(new_spot)

    def join(history: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
        h = history[pd.to_datetime(history["Date"]) < start]
        out = pd.concat([h, new], ignore_index=True)
        return out

    return join(history_spot, new_spot), join(_ensure_oi(history_fut), _ensure_oi(new_fut))


def build_matrix(spot_raw: pd.DataFrame, fut_raw: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, np.ndarray]:
    """Trả về (df đã làm sạch, ma trận đặc trưng GỐC) với cột đúng thứ tự `bundle["features"]`."""
    fut_raw = _ensure_oi(fut_raw)
    with tempfile.TemporaryDirectory(prefix="vn30web_") as tmp:
        tmp = Path(tmp)
        spot_raw.to_csv(tmp / "spot.csv", index=False)
        fut_raw.to_csv(tmp / "futures.csv", index=False)
        df = load_prices(tmp / "spot.csv")
        X, names = build_features(df, GROUPS, {"data": {"futures": "futures.csv"}}, tmp)

    order = list(bundle["features"])
    missing = [n for n in order if n not in names]
    if missing:
        raise ValueError(f"Đặc trưng của gói mô hình không có trong ma trận vừa tính: {missing}")
    idx = [names.index(n) for n in order]
    return df, np.asarray(X[:, idx], dtype=float)


def segment_label(dates, split: dict) -> str:
    """Nhãn đoạn của một ngày theo mốc chia của gói mô hình (Train / Validation / Test / sau Test)."""
    d = pd.to_datetime(dates)
    marks = [("Train", None, split.get("train_end")),
             ("Validation", split.get("train_end"), split.get("test_end")),
             ("Test", split.get("strategy_end"), split.get("test_end"))]
    if isinstance(d, pd.Series):
        out = pd.Series("sau Test", index=d.index, dtype=object)
        out[d < pd.Timestamp(marks[0][2])] = "Train"
        out[(d >= pd.Timestamp(marks[0][2])) & (d < pd.Timestamp(marks[1][2]))] = "Validation"
        out[(d >= pd.Timestamp(marks[2][1])) & (d < pd.Timestamp(marks[2][2]))] = "Test"
        return out
    if d < pd.Timestamp(marks[0][2]):
        return "Train"
    if d < pd.Timestamp(marks[1][2]):
        return "Validation"
    if pd.Timestamp(marks[2][1]) <= d < pd.Timestamp(marks[2][2]):
        return "Test"
    return "sau Test"
