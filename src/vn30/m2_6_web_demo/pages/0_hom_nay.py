"""Trang chủ "Hôm nay": kết luận trước — tín hiệu VN30F1M, dự báo VN30, lý do, rồi mới tới số liệu.

Thứ tự đọc: nến mới nhất đang ở đâu → thẻ tín hiệu → vì sao → dự báo VN30 → hai chỉ số đúng hướng.
Mọi con số đọc từ `client` / `web_common`; không gõ tay số liệu nghiên cứu.
"""
from __future__ import annotations

import sys
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # .../src

import pandas as pd
import streamlit as st

from vn30.m2_6_web_demo import client, live_mode, explain, signal_ui, terms, ui, web_common

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
MORNING = (time(9, 15), time(11, 30))
AFTERNOON = (time(13, 0), time(14, 45))


def _trading_now(now: datetime | None = None) -> bool:
    """Giờ Việt Nam trong phiên sáng/chiều của ngày làm việc."""
    now = now or datetime.now(VN_TZ)
    if now.weekday() >= 5:
        return False
    clock = now.time()
    return MORNING[0] <= clock <= MORNING[1] or AFTERNOON[0] <= clock <= AFTERNOON[1]


def _status(now: datetime | None = None) -> str:
    return "Đang giao dịch" if _trading_now(now) else "Ngoài giờ – chế độ phát lại"


def _fmt_ts(value) -> str:
    try:
        return pd.Timestamp(value).strftime("%d/%m/%Y %H:%M")
    except (TypeError, ValueError):
        return "—"


def _signed(value, digits: int = 1) -> str:
    sign = "+" if float(value) >= 0 else "−"
    return f"{sign}{ui.fmt_num(abs(float(value)), digits)}"


ui.sidebar()

st.title("VN30Forecast AI")

try:
    meta = client.meta()
except Exception:  # gói mô hình thiếu/hỏng: báo ngắn, không lộ traceback
    st.error("Không đọc được gói mô hình. Xem mục Nguồn & đóng góp ở khung bên trái.")
    ui.footer()
    st.stop()

last_bar_raw = meta.get("data_last_bar")
live_ts = live_mode.last_bar_ts() if st.session_state.get("data_mode") == "live" else None
if live_ts is not None:
    last_bar_raw = live_ts
st.markdown(
    f"Nến mới nhất: **{_fmt_ts(last_bar_raw)}** · Trạng thái: **{_status()}**")
if live_ts is not None and live_ts >= pd.Timestamp(meta.get("split", {}).get("test_end", live_ts)):
    st.caption("Dữ liệu mới nối sau 04/12/2026: ngoài giai đoạn kiểm định, chỉ để hiển thị. "
               "Độ tin cậy của mô hình vẫn là kết quả Test 01/06–04/12/2026.")

# ------------------------------------------------------------------------------------- tín hiệu
try:
    signal = client.latest_signal()
except Exception:
    st.error("Chưa đọc được tín hiệu VN30F1M của phiên gần nhất.")
    signal = None

if signal:
    signal_ui.card(signal)
    st.caption("Màu xanh = Mua, đỏ = Bán, xám = Đứng ngoài.")
    try:
        st.plotly_chart(signal_ui.compare_chart(signal.get("f_hat_bps"), signal.get("threshold_bps")),
                        width="stretch")
        st.caption("Hai thanh so sánh |f̂| với ngưỡng θ: |f̂| chưa vượt θ thì đứng ngoài.")
    except Exception:
        st.warning("Chưa vẽ được thanh so sánh |f̂| với θ.")

# ------------------------------------------------------------------------------------- dự báo VN30
day = pd.Timestamp(last_bar_raw).normalize() if last_bar_raw else pd.Timestamp.today().normalize()
st.subheader("Dự báo VN30")
try:
    payload = client.forecast_sample(day.isoformat(), (day + pd.Timedelta(days=1)).isoformat())
    fc = pd.DataFrame(payload.get("forecast", []))
    if fc.empty:
        st.caption("Không có điểm dự báo cho phiên cuối.")
    else:
        last = fc.iloc[-1]
        pred = float(last["pred_close"])
        prev = float(last["prev_close"])
        delta = pred - prev
        pct = (pred / prev - 1) * 100
        c1, c2, c3 = st.columns(3)
        c1.metric("Giá dự báo", ui.fmt_num(pred, 1))
        c2.metric("Thay đổi", f"{_signed(delta)} điểm")
        c3.metric("Thay đổi (%)", f"{_signed(pct, 2)}%")
        st.caption(f"Dự báo cho nến {_fmt_ts(last['Date'])} (quyết định lúc nến trước đóng), "
                   f"so với giá {ui.fmt_num(prev, 1)} điểm.")
except Exception:
    st.caption("Chưa đọc được dự báo VN30 của phiên cuối.")

# ------------------------------------------------------------------------------------- vì sao?
st.subheader("Vì sao?")
try:
    last_bar_data: dict = {"ret_pct": None, "close": None}
    basis_points = None
    if client.mode() == "nhúng":
        from vn30.m2_6_web_demo import service

        spot_raw, fut_raw, _, _ = service.builtin_frames()
        fut = (fut_raw.dropna(subset=["Date", "Close"]).assign(Date=lambda d: pd.to_datetime(d["Date"]))
               .sort_values("Date"))
        spot = (spot_raw.dropna(subset=["Date", "Close"]).assign(Date=lambda d: pd.to_datetime(d["Date"]))
                .sort_values("Date"))
        if len(fut) >= 2:
            ret_pct = (float(fut["Close"].iloc[-1]) / float(fut["Close"].iloc[-2]) - 1) * 100
            last_bar_data = {"ret_pct": ret_pct, "close": float(fut["Close"].iloc[-1])}
        if len(fut) and len(spot):
            basis_points = float(fut["Close"].iloc[-1]) - float(spot["Close"].iloc[-1])
    if last_bar_data["close"] is None and signal:
        last_bar_data["close"] = signal.get("ref_price")

    expiry = explain.is_expiry_day(last_bar_raw)
    for line in explain.reasons(last_bar_data, signal or {}, basis_points, expiry):
        st.markdown(f"- {line}")
    if client.mode() != "nhúng":
        st.caption("Chế độ HTTP chưa có endpoint nến phái sinh nên basis và lợi suất VN30F1M "
                   "chưa hiển thị được.")
except Exception:
    st.caption("Chưa đọc được dữ liệu nến vừa đóng để giải thích.")

# ------------------------------------------------------------------------------------- hướng dẫn vào lệnh
if signal and int(signal.get("signal", 0) or 0) != 0:
    max_contracts = int(meta.get("trading", {}).get("max_contracts", 5))
    st.markdown(f"**Vào lệnh:** giá mở nến VN30F1M kế tiếp; **thoát:** cuối phiên; "
                f"**số hợp đồng** theo quy tắc vốn (tối đa {max_contracts}).")
    st.caption("Chiến lược trong nghiên cứu không dùng Stop-loss / Take-profit.")

# ------------------------------------------------------------------------------------- hai chỉ số
try:
    brief = web_common.metrics_brief()
    c1, c2 = st.columns(2)
    c1.metric("Đúng hướng VN30", f"{round(float(brief['spot_da']))}/100 nến")
    c2.metric("Đúng hướng VN30F1M", f"{round(float(brief['f1m_da']))}/100 nến")
except Exception:
    st.caption("Chưa đọc được hai chỉ số đúng hướng từ kết quả chính thức.")

# ------------------------------------------------------------------------------------- chuyên gia
if web_common.expert():
    st.markdown("#### Chi tiết cho chuyên gia")
    try:
        brief = web_common.metrics_brief()
        st.markdown(
            f"- {terms.tt('mae')} mô hình: **{ui.fmt_num(brief['spot_mae'])}** điểm · "
            f"Naive: **{ui.fmt_num(brief['naive_mae'])}** điểm "
            f"(giảm **{ui.fmt_pct(brief['mae_gain_pct'])}**)\n"
            f"- p {terms.tt('dm')}: **{ui.fmt_num(brief['dm_p'], 4)}**",
            unsafe_allow_html=True)
    except Exception:
        st.caption("Chưa đọc được MAE/p Diebold–Mariano.")
    st.markdown(web_common.OFFICIAL_BANNER)

st.caption("Kết quả nghiên cứu, không phải khuyến nghị đầu tư. Sau phí, mô hình chưa tạo ra lợi nhuận.")

ui.footer()
