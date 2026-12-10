"""Nạp gói mô hình (theo biến môi trường VN30_BUNDLE) và dựng payload JSON dùng chung.

Cả hai chế độ đều đi qua đây:
- chế độ nhúng: giao diện gọi thẳng các hàm payload (cùng tiến trình);
- chế độ HTTP: api.py trả các hàm payload dưới dạng JSON.
Nhờ vậy không có hai đường tính khác nhau.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from vn30.m2_4_du_bao.metrics import compute_metrics
from vn30.m2_5_giao_dich.bundle import load_bundle
from vn30.m2_6_web_demo import backtest as bt
from vn30.m2_6_web_demo import data_prep, forecast, results, signals

REPO = Path(__file__).resolve().parents[3]
DEFAULT_BUNDLE = REPO / "models" / "m2_5_bilstm_vn30_5m"
BAR = pd.Timedelta(minutes=5)


def bundle_path() -> Path:
    p = Path(os.environ.get("VN30_BUNDLE") or DEFAULT_BUNDLE)
    return p if p.is_absolute() else REPO / p


@lru_cache(maxsize=2)
def _load(path_str: str) -> dict:
    return load_bundle(path_str)


def bundle() -> dict:
    return _load(str(bundle_path()))


@lru_cache(maxsize=1)
def _builtin_impl(mode: str):
    spot, fut = data_prep.load_builtin(live=(mode == "live"))
    df, X = data_prep.build_matrix(spot, fut, bundle())
    return spot, fut, df, X


_DATA_MODE = "replay"


def set_data_mode(mode: str) -> None:
    """Chọn nguồn dữ liệu cho cả phiên: "live" (`data/live/`) hoặc "replay" (`data/processed/`)."""
    global _DATA_MODE
    _DATA_MODE = "live" if str(mode).startswith("live") else "replay"


def data_mode() -> str:
    return _DATA_MODE


def clear_cache() -> None:
    """Xoá cache dữ liệu/ma trận đặc trưng (gọi sau khi nối thêm nến live)."""
    _builtin_impl.cache_clear()


def builtin_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """(spot gốc, futures gốc, df đã làm sạch, ma trận đặc trưng) theo nguồn dữ liệu đang chọn."""
    return _builtin_impl(_DATA_MODE)


def _clean(v):
    """Chuyển numpy/NaN sang kiểu JSON được."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if not np.isfinite(f) else round(f, 10)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(v).isoformat(sep=" ")
    if v is None or isinstance(v, (str, int, bool)):
        return v
    return str(v)


def meta() -> dict:
    b = bundle()
    return _clean({"fingerprint": b["fingerprint"], "experiment": b["experiment"], "variant": b["variant"],
                   "features": b["features"], "hp": b["hp"], "seeds": b["seeds"], "arch": b["arch"],
                   "calibration": b["calibration"], "z": b["z"],
                   "cross_day_window": bool(b.get("cross_day_window", False)),
                   "split": b["split"], "data_last_bar": b.get("data_last_bar"),
                   "trading": b["trading"],
                   "bundle_path": str(bundle_path())[len(str(REPO)) + 1:]})


def _range_mask(dates: pd.Series, start, end) -> pd.Series:
    m = pd.Series(True, index=dates.index)
    if start is not None:
        m &= dates >= pd.Timestamp(start)
    if end is not None:
        m &= dates < pd.Timestamp(end)
    return m


def _forecast_dict(b: dict, df: pd.DataFrame, X: np.ndarray, start, end) -> dict:
    fc = forecast.forecast_frame(b, df, X, start, end)
    naive = forecast.naive_frame(df, start, end)
    m = _range_mask(df["Date"], start, end)
    bars = df.loc[m, ["Date", "Open", "High", "Low", "Close", "Volume"]]
    model_metrics = compute_metrics(fc["actual_close"], fc["pred_close"], fc["prev_close"]) if len(fc) else {}
    naive_metrics = (compute_metrics(naive["actual_close"], naive["pred_close"], naive["prev_close"],
                                     has_direction=False) if len(naive) else {})
    segments = data_prep.segment_label(df.loc[m, "Date"], b["split"])
    last = pd.Timestamp(df["Date"].iloc[-1]) if len(df) else None
    test_end = pd.Timestamp(b["split"]["test_end"])
    return {"meta": meta(), "range": {"start": str(start), "end": str(end)},
            "data_mode": _DATA_MODE,
            "data_last_bar": last.isoformat(sep=" ") if last is not None else None,
            "outside_eval": bool(last is not None and last >= test_end),
            "bars": bars.to_dict("records"), "forecast": fc.to_dict("records"),
            "metrics": {"model": model_metrics, "naive": naive_metrics},
            "segment_counts": segments.value_counts().to_dict()}


def _backtest_dict(b: dict, df: pd.DataFrame, X: np.ndarray, fut_raw: pd.DataFrame,
                   start, end, slippage_ticks=None, tax=True) -> dict:
    out = bt.run(b, df, X, fut_raw, start, end, slippage_ticks=slippage_ticks, tax=tax)
    last = pd.Timestamp(df["Date"].iloc[-1]) if len(df) else None
    return {"meta": meta(), "range": {"start": str(start), "end": str(end)},
            "data_mode": _DATA_MODE,
            "data_last_bar": last.isoformat(sep=" ") if last is not None else None,
            "summary": out["summary"].to_dict("records"),
            "equity": out["equity"].to_dict("records"),
            "trades": out["trades"].to_dict("records") if len(out["trades"]) else [],
            "metrics": out["metrics"],
            "signal_counts": out["signals"]["signal"].value_counts().to_dict() if len(out["signals"]) else {}}


def _upload_range(spot_raw: pd.DataFrame, start, end):
    days = pd.to_datetime(spot_raw["Date"], errors="coerce").dropna()
    if days.empty:
        raise ValueError("File VN30 không có ngày hợp lệ.")
    return (start or days.min()), (end or (days.dt.normalize().max() + pd.Timedelta(days=1)))


def _with_history(spot_raw: pd.DataFrame, fut_raw: pd.DataFrame):
    hs, hf = data_prep.load_builtin()
    return data_prep.combine_with_history(spot_raw, fut_raw, hs, hf)


# ------------------------------------------------------------------------------------- dự báo
def forecast_payload(start=None, end=None) -> dict:
    b = bundle()
    _, _, df, X = builtin_frames()
    return _clean(_forecast_dict(b, df, X, start, end))


def forecast_payload_upload(spot_raw: pd.DataFrame, fut_raw: pd.DataFrame, start=None, end=None) -> dict:
    b = bundle()
    start, end = _upload_range(spot_raw, start, end)
    spot2, fut2 = _with_history(spot_raw, fut_raw)
    df, X = data_prep.build_matrix(spot2, fut2, b)
    return _clean(_forecast_dict(b, df, X, start, end))


# ------------------------------------------------------------------------------------- backtest
def backtest_payload(start, end, slippage_ticks=None, tax: bool = True) -> dict:
    b = bundle()
    _, fut, df, X = builtin_frames()
    return _clean(_backtest_dict(b, df, X, fut, start, end, slippage_ticks, tax))


def backtest_payload_upload(spot_raw: pd.DataFrame, fut_raw: pd.DataFrame, start=None, end=None,
                            slippage_ticks=None, tax: bool = True) -> dict:
    b = bundle()
    start, end = _upload_range(spot_raw, start, end)
    spot2, fut2 = _with_history(spot_raw, fut_raw)
    df, X = data_prep.build_matrix(spot2, fut2, b)
    return _clean(_backtest_dict(b, df, X, fut2, start, end, slippage_ticks, tax))


# ------------------------------------------------------------------------------------- tín hiệu
def latest_signal_payload() -> dict:
    """Thẻ tín hiệu của quyết định đã hoàn tất gần nhất trong dữ liệu mẫu (không giữ qua đêm)."""
    b = bundle()
    _, fut, df, X = builtin_frames()
    day = df["Date"].iloc[-1].normalize()
    out = bt.run(b, df, X, fut, start=day, end=day + pd.Timedelta(days=1))
    sig = out["signals"]
    if len(sig) == 0:
        raise ValueError("Không có tín hiệu nào trong phiên cuối của dữ liệu mẫu.")
    last = sig.iloc[-1]
    i = int(last["signal"])
    return _clean({"meta": meta(), "banner": results.banner(b),
                   "date": last["Date"], "decision_time": pd.Timestamp(last["Date"]) - BAR,
                   "direction": signals.DIRECTION[i], "signal": i,
                   "f_hat_bps": float(last["f_hat_bps"]),
                   "threshold_bps": signals.threshold_bps(b, float(last["ref_price"])),
                   "ref_price": float(last["ref_price"]), "stop_loss": None, "take_profit": None,
                   "timeline": sig.to_dict("records"),
                   "note": "Quyết định lấy lúc nến trước đóng; vị thế đóng cuối phiên, không giữ qua đêm."})


# ------------------------------------------------------------------------------------- kết quả chính thức
def results_payload() -> dict:
    """Kết quả chính thức của đề tài: đọc CSV/PNG đã lưu, không tính lại."""
    b = bundle()
    d = results.run_dir(b)
    payload = {
        "meta": meta(), "strategy": results.strategy_name(b), "banner": results.banner(b),
        "test_summary": results.test_summary(b).to_dict("records"),
        "model_row": results.model_test_row(b).to_dict(),
        "best_benchmark_pnl": results.best_benchmark_pnl(b),
        "equity": results.table(b, "equity", parse_dates=["Date"]).to_dict("records"),
        "trades": results.table(b, "trades").to_dict("records"),
        "monthly": results.table(b, "monthly").to_dict("records"),
        "sensitivity": results.table(b, "sensitivity").to_dict("records"),
        "per_seed": results.table(b, "per_seed").to_dict("records"),
        "forecast_metrics": results.table(b, "forecast_metrics").to_dict("records"),
        "dm": results.table(b, "dm").to_dict("records"),
        "conclusion": results.conclusion_text(b),
        "ablation_md": results.ablation_markdown(),
        "figures": [f.name for f in results.figures()],
        "run_dir": str(d)[len(str(REPO)) + 1:],
    }
    return _clean(payload)
