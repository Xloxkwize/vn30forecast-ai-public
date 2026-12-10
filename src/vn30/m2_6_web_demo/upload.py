"""Đọc, kiểm tra và chạy dự báo cho file CSV người dùng tải lên (một file, một schema).

Schema (đúng thứ tự này):
timestamp,vn30_open,vn30_high,vn30_low,vn30_close,vn30_volume,
f1m_open,f1m_high,f1m_low,f1m_close,f1m_volume,is_expiry_day

Quy ước:
- `timestamp` là giờ Việt Nam, thời điểm BẮT ĐẦU nến 5 phút.
- `is_expiry_day` (0/1) CHỈ dùng để đối chiếu. Đặc trưng `futures.is_expiry_day` của mô hình do
  `m2_2_du_lieu/features/futures.py` tính theo lịch (thứ Năm tuần thứ ba), không lấy từ cột của người dùng.
- Mọi lỗi nêu SỐ DÒNG EXCEL (index + 2: dòng 1 là header) và tên cột, để người dùng mở file là sửa được.
- Lỗi chặn và cảnh báo cùng nằm trong danh sách `validate()` trả về; cảnh báo bắt đầu bằng "Cảnh báo".
  `is_warning()` tách hai loại. Cảnh báo không chặn chạy dự báo.

Không lưu file người dùng: `read_upload` đọc vào bộ nhớ, `run` tính trên bộ nhớ; chỉ `data_prep.build_matrix`
dùng thư mục tạm (tự xoá) vì nó gọi pipeline đọc CSV của lúc train.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from vn30.m2_6_web_demo import data_prep

REPO = Path(__file__).resolve().parents[3]
BAR = pd.Timedelta(minutes=5)
MIN_CANDLES = 100
ROWS_SHOWN = 5
WARNING_PREFIX = "Cảnh báo"

REQUIRED = ["timestamp", "vn30_open", "vn30_high", "vn30_low", "vn30_close", "vn30_volume",
            "f1m_open", "f1m_high", "f1m_low", "f1m_close", "f1m_volume", "is_expiry_day"]
PRICE_COLUMNS = ["vn30_open", "vn30_high", "vn30_low", "vn30_close", "vn30_volume",
                 "f1m_open", "f1m_high", "f1m_low", "f1m_close", "f1m_volume"]
SAMPLE_COLUMNS = ",".join(REQUIRED)
SAMPLE_ROW = ("2026-12-09 09:15:00,1756.42,1765.60,1756.38,1763.20,8344895,"
              "1758.20,1762.40,1756.70,1757.70,8595,0")


# ------------------------------------------------------------------------------------- kiểm tra
def is_warning(message: str) -> bool:
    """Cảnh báo không chặn (bước thời gian lệch) khác lỗi chặn."""
    return str(message).startswith(WARNING_PREFIX)


def blocking(errors: list[str]) -> list[str]:
    """Chỉ các lỗi phải sửa trước khi chạy dự báo."""
    return [e for e in errors if not is_warning(e)]


def _short(exc: BaseException, limit: int = 240) -> str:
    text = " ".join(str(exc).split())
    return text[:limit] + ("…" if len(text) > limit else "")


def _rows_text(idx) -> str:
    """Danh sách số dòng Excel (index + 2), tối đa ROWS_SHOWN dòng rồi ghi phần còn lại."""
    rows = list(idx)
    shown = ", ".join(str(int(i) + 2) for i in rows[:ROWS_SHOWN])
    rest = len(rows) - min(len(rows), ROWS_SHOWN)
    return shown + (f" (và {rest} dòng khác)" if rest > 0 else "")


def _is_session_edge(prev: pd.Timestamp, cur: pd.Timestamp) -> bool:
    """Ranh giới phiên bình thường: nghỉ trưa (13:00) và nến ATC (14:45) nên không cảnh báo."""
    if pd.isna(prev) or pd.isna(cur):
        return True
    return (int(cur.hour), int(cur.minute)) in {(13, 0), (14, 45)}


def validate(df: pd.DataFrame) -> list[str]:
    """Danh sách lỗi/cảnh báo tiếng Việt; rỗng nghĩa là file dùng được."""
    if df is None or len(df) == 0:
        return [f"File không có dòng dữ liệu nào. Cần header và ít nhất {MIN_CANDLES} nến 5 phút."]

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return [f"File thiếu cột: {', '.join(missing)}. Các cột đang có: {', '.join(map(str, df.columns))}. "
                f"Schema cần đúng thứ tự: {SAMPLE_COLUMNS}"]

    out: list[str] = []
    ts = pd.to_datetime(df["timestamp"], errors="coerce")

    bad_ts = ts[ts.isna()]
    if len(bad_ts):
        i = df.index.get_loc(bad_ts.index[0])
        out.append(f"Dòng {i + 2}: cột timestamp = {df['timestamp'].iloc[i]!r} không đọc được. "
                   f"Cần dạng YYYY-MM-DD HH:MM:SS, giờ Việt Nam (ví dụ {SAMPLE_ROW.split(',')[0]}).")

    valid = ts.dropna()
    if len(valid) > 1:
        step = valid.diff()
        back = (step <= pd.Timedelta(0)).to_numpy()
        if back.any():
            pos = int(np.argmax(back))
            out.append(f"Dòng {df.index.get_loc(valid.index[pos]) + 2}: timestamp {valid.iloc[pos]} không tăng so "
                       f"với dòng trước ({valid.iloc[pos - 1]}); file phải sắp tăng dần theo thời gian.")

        same_day = valid.dt.normalize().eq(valid.dt.normalize().shift())
        odd = same_day & (step != BAR)
        edge = pd.Series(False, index=valid.index)
        for i in valid.index[odd]:
            edge.loc[i] = _is_session_edge(ts.shift().loc[i], ts.loc[i])
        odd = odd & ~edge
        if odd.any():
            rows = [df.index.get_loc(i) for i in valid.index[odd]]
            out.append(f"{WARNING_PREFIX} (không chặn): bước thời gian khác 5 phút trong cùng ngày tại dòng "
                       f"{_rows_text(rows)}. Máy vẫn chạy, nhưng nến quanh chỗ thiếu có thể bị lệch.")

    for col in PRICE_COLUMNS:
        values = pd.to_numeric(df[col], errors="coerce")
        bad = values[values.isna() | (values <= 0)]
        if len(bad):
            out.append(f"Dòng {_rows_text([df.index.get_loc(i) for i in bad.index])}: cột {col} có giá ≤ 0 "
                       f"hoặc để trống; giá và khối lượng phải là số dương.")

    expiry = pd.to_numeric(df["is_expiry_day"], errors="coerce")
    bad = expiry[~expiry.isin([0, 1])]
    if len(bad):
        values = ", ".join(str(v) for v in bad.head(ROWS_SHOWN).tolist())
        out.append(f"Dòng {_rows_text([df.index.get_loc(i) for i in bad.index])}: cột is_expiry_day phải là 0 hoặc 1 "
                   f"(đang có {values}).")

    if len(df) < MIN_CANDLES:
        out.append(f"File chỉ có {len(df)} nến. Cần ≥ {MIN_CANDLES} nến để đủ warm-up cho SMA50/Ichimoku và "
                   f"cửa sổ 24 nến của mô hình — hãy gửi file dài hơn.")
    return out


def read_upload(filelike) -> tuple[pd.DataFrame, list[str]]:
    """Đọc CSV (UploadedFile/BytesIO/đường dẫn) và kiểm tra. Trả (df, danh sách lỗi); không raise."""
    if hasattr(filelike, "seek"):
        try:
            filelike.seek(0)
        except (OSError, ValueError):
            pass
    try:
        df = pd.read_csv(filelike, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return pd.DataFrame(), ["File CSV trống hoặc không có dòng tiêu đề."]
    except Exception as exc:  # CSV hỏng, sai encoding, file không phải CSV...
        return pd.DataFrame(), [f"Không đọc được file CSV: {_short(exc)}"]
    return df, validate(df)


# ------------------------------------------------------------------------------------- đổi schema
def to_frames(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tách file upload thành (spot, fut) đúng cột `data_prep.load_builtin()` trả về."""
    spot = pd.DataFrame({"Date": pd.to_datetime(df["timestamp"], errors="coerce"),
                         **{c: pd.to_numeric(df[f"vn30_{c.lower()}"], errors="coerce")
                            for c in ("Open", "High", "Low", "Close", "Volume")}})
    fut = pd.DataFrame({"Date": pd.to_datetime(df["timestamp"], errors="coerce"),
                        **{c: pd.to_numeric(df[f"f1m_{c.lower()}"], errors="coerce")
                           for c in ("Open", "High", "Low", "Close", "Volume")}})
    return spot[data_prep.REQUIRED], fut[data_prep.REQUIRED]


# ------------------------------------------------------------------------------------- chạy dự báo
def attach_signals(payload: dict) -> dict:
    """Gắn tín hiệu từng nến + thẻ tín hiệu nến cuối vào payload dự báo (dùng chung với chế độ phát lại)."""
    from vn30.m2_6_web_demo import service, signals

    records = payload.get("forecast") or []
    if not records:
        return payload
    bundle = service.bundle()
    r_hat = np.array([r["pred_logret"] for r in records], dtype=float)
    ref = np.array([r["prev_close"] for r in records], dtype=float)
    sig = signals.signals_from_logret(bundle, r_hat, ref)
    f_hat = signals.f_hat_bps_batch(bundle, r_hat)
    payload["signals"] = [{"Date": r["Date"], "signal": int(s), "f_hat_bps": float(f)}
                          for r, s, f in zip(records, sig, f_hat)]
    payload["signal_counts"] = {signals.DIRECTION[k]: int((sig == k).sum()) for k in (1, -1, 0)}
    last = records[-1]
    payload["signal"] = signals.signal_for_last_bar(bundle, last["pred_logret"], last["prev_close"])
    return payload


def run(df: pd.DataFrame, start=None, end=None) -> dict:
    """Dự báo toàn bộ file bằng đúng đường của service; kèm tín hiệu từng nến và thẻ tín hiệu cuối."""
    from vn30.m2_6_web_demo import service

    bad = blocking(validate(df))
    if bad:
        raise ValueError(bad[0])

    spot, fut = to_frames(df)
    # service._upload_range dùng `days.normalize()` (Series không có), nên truyền sẵn khoảng để tránh nhánh đó.
    start = start or spot["Date"].min()
    end = end or (spot["Date"].dt.normalize().max() + pd.Timedelta(days=1))
    payload = service.forecast_payload_upload(spot, fut, start, end)
    return attach_signals(payload)


# ------------------------------------------------------------------------------------- dữ liệu mẫu
def _expiry_flag(dates: pd.Series) -> pd.Series:
    """Thứ Năm tuần thứ ba của tháng, cùng công thức `features/futures.py` (chỉ để tạo file mẫu)."""
    d = pd.to_datetime(dates)
    return ((d.dt.day_of_week == 3) & d.dt.day.between(15, 21)).astype(int)


def sample_dataframe(n: int = 300) -> pd.DataFrame:
    """`n` nến cuối của dữ liệu mẫu trong `data/processed`, đúng schema upload (để "Dùng dữ liệu mẫu")."""
    spot, fut = data_prep.load_builtin()
    s = spot.tail(int(n)).copy()
    s["Date"] = pd.to_datetime(s["Date"])
    f = fut[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
    f["Date"] = pd.to_datetime(f["Date"])
    m = s.merge(f, on="Date", how="left", suffixes=("", "_f"))

    # Nến phái sinh thiếu trong phiên ATC (14:30) lấy nến trước cùng ngày, chỉ cho file mẫu.
    fut_cols = ["Open_f", "High_f", "Low_f", "Close_f", "Volume_f"]
    day = m["Date"].dt.normalize()
    m[fut_cols] = m.groupby(day)[fut_cols].transform(lambda g: g.ffill().bfill())
    m = m.dropna(subset=fut_cols).reset_index(drop=True)

    out = pd.DataFrame({
        "timestamp": m["Date"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "vn30_open": m["Open"], "vn30_high": m["High"], "vn30_low": m["Low"],
        "vn30_close": m["Close"], "vn30_volume": m["Volume"].astype("int64"),
        "f1m_open": m["Open_f"], "f1m_high": m["High_f"], "f1m_low": m["Low_f"],
        "f1m_close": m["Close_f"], "f1m_volume": m["Volume_f"].astype("int64"),
        "is_expiry_day": _expiry_flag(m["Date"]),
    })
    return out[REQUIRED]


def sample_csv_bytes() -> bytes:
    """Nội dung file mẫu cho nút "Tải file mẫu" (UTF-8, Excel mở được)."""
    return sample_dataframe().to_csv(index=False).encode("utf-8-sig")


def result_csv_bytes(payload: dict) -> bytes:
    """Bảng dự báo của file upload cho nút "Tải kết quả" (kèm sai số)."""
    fc = pd.DataFrame(payload.get("forecast") or [])
    cols = {"Thời điểm": [], "Giá dự báo": [], "Giá thực": [], "Sai số": []}
    if not fc.empty:
        cols = {"Thời điểm": fc["Date"], "Giá dự báo": fc["pred_close"],
                "Giá thực": fc["actual_close"], "Sai số": fc["pred_close"] - fc["actual_close"]}
    return pd.DataFrame(cols).to_csv(index=False).encode("utf-8-sig")
