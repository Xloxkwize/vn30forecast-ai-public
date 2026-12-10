"""Trang "Biểu đồ và lịch sử tín hiệu": nến 5 phút trong một phiên, chỉ báo kỹ thuật tự chọn,
marker tại các nến có tín hiệu, và bảng lịch sử tín hiệu đọc từ CSV chính thức của bước 5.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # .../src

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vn30.m2_6_web_demo import client, signal_ui, ui, web_common

SIGNALS_FILE = "test_tin_hieu_va_von.csv"
TRADES_FILE = "test_danh_sach_lenh.csv"
INDICATORS = ["SMA 20", "MACD", "RSI", "Ichimoku"]


def _xmap(fig: go.Figure, bars: pd.DataFrame) -> dict:
    """Vị trí trục x của `ui.price_chart` theo từng mốc thời gian, để chồng thêm đường/marker."""
    trace = fig.data[0]
    out = {}
    for x, custom in zip(trace.x, trace.customdata):
        try:
            out[pd.Timestamp(custom[0])] = float(x)
        except (TypeError, ValueError, IndexError):
            continue
    return out


def _add_line(fig: go.Figure, bars: pd.DataFrame, xmap: dict, series: pd.Series,
              name: str, color: str, dash: str = "solid") -> None:
    xs, ys = [], []
    for date, value in zip(bars["Date"], series):
        key = pd.Timestamp(date)
        if key in xmap and pd.notna(value):
            xs.append(xmap[key])
            ys.append(float(value))
    if xs:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=name,
                                 line={"color": color, "width": 1.3, "dash": dash}, hoverinfo="skip"))


def _add_markers(fig: go.Figure, bars: pd.DataFrame, xmap: dict, sig: pd.DataFrame) -> int:
    """Marker tại các nến có tín hiệu Mua/Bán; trả về số marker đã vẽ."""
    close = {pd.Timestamp(d): float(c) for d, c in zip(bars["Date"], bars["Close"])}
    rows = []
    for _, row in sig[sig["signal"] != 0].iterrows():
        key = pd.Timestamp(row["Date"])
        if key in xmap and key in close:
            rows.append((xmap[key], close[key], int(row["signal"])))
    if not rows:
        return 0
    colors = [signal_ui.color(code) for _, _, code in rows]
    symbols = ["triangle-up" if code > 0 else "triangle-down" for _, _, code in rows]
    fig.add_trace(go.Scatter(
        x=[r[0] for r in rows], y=[r[1] for r in rows], mode="markers",
        marker={"size": 13, "color": colors, "symbol": symbols,
                "line": {"width": 1, "color": "white"}},
        name="Nến có tín hiệu",
        text=[signal_ui.label(code) for _, _, code in rows],
        hovertemplate="%{text}<extra></extra>"))
    return len(rows)


def _macd(close: pd.Series) -> pd.DataFrame:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    return pd.DataFrame({"macd": macd, "signal": signal, "hist": macd - signal})


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).rolling(window).mean()
    down = (-delta.clip(upper=0)).rolling(window).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _ichimoku(bars: pd.DataFrame) -> pd.DataFrame:
    high, low = bars["High"].astype(float), bars["Low"].astype(float)
    mid = (high + low) / 2
    return pd.DataFrame({"tenkan": mid.rolling(9).mean(), "kijun": mid.rolling(26).mean()})


def _theta_by_date(meta: dict, dates) -> dict:
    """θ (bps) từng nến, tính từ giá tham chiếu F1M đã đóng lúc quyết định (chỉ chế độ nhúng)."""
    if client.mode() != "nhúng" or not len(dates):
        return {}
    from vn30.m2_6_web_demo import service

    _, fut_raw, _, _ = service.builtin_frames()
    fut = (fut_raw.dropna(subset=["Date", "Close"])
           .assign(Date=lambda d: pd.to_datetime(d["Date"]))
           .assign(close_ts=lambda d: d["Date"] + pd.Timedelta(minutes=5),
                   day=lambda d: d["Date"].dt.normalize()))
    query = pd.DataFrame({"Date": pd.to_datetime(list(dates))})
    query["day"] = query["Date"].dt.normalize()
    ref = pd.merge_asof(query.sort_values("Date"), fut.sort_values("close_ts")[["close_ts", "day", "Close"]],
                        left_on="Date", right_on="close_ts", by="day", direction="backward")
    return {pd.Timestamp(d): (signal_ui.threshold_bps(meta, float(p)) if pd.notna(p) else None)
            for d, p in zip(ref["Date"], ref["Close"])}


ui.sidebar()

st.title("Biểu đồ và lịch sử tín hiệu")

try:
    meta = client.meta()
except Exception:
    st.error("Không đọc được gói mô hình. Xem mục Nguồn & đóng góp ở khung bên trái.")
    ui.footer()
    st.stop()

split = meta.get("split", {})
last_raw = meta.get("data_last_bar")
last_day = pd.Timestamp(last_raw).normalize() if last_raw else pd.Timestamp.today().normalize()
min_day = pd.Timestamp(split.get("strategy_end", last_day)).date()

choice = st.radio("Chuỗi dữ liệu", ["VN30", "VN30F1M"], horizontal=True,
                  help="VN30: chỉ số cơ sở. VN30F1M: hợp đồng tương lai đáo hạn gần nhất.")
day = st.date_input("Ngày xem", value=last_day.date(), min_value=min_day, max_value=last_day.date())
start = pd.Timestamp(day)
end = start + pd.Timedelta(days=1)

sig_df = web_common.study_csv("5_giao_dich_f1m", SIGNALS_FILE, parse_dates=["Date"])
bars = pd.DataFrame()
fc = pd.DataFrame()

if choice == "VN30":
    try:
        payload = client.forecast_sample(start.isoformat(), end.isoformat())
        bars = pd.DataFrame(payload.get("bars", []))
        fc = pd.DataFrame(payload.get("forecast", []))
    except Exception:
        st.error("Chưa đọc được nến VN30 cho ngày đã chọn.")
elif client.mode() == "HTTP":
    st.caption("Chế độ HTTP chưa có endpoint nến phái sinh, đang hiển thị VN30.")
    try:
        payload = client.forecast_sample(start.isoformat(), end.isoformat())
        bars = pd.DataFrame(payload.get("bars", []))
        fc = pd.DataFrame(payload.get("forecast", []))
    except Exception:
        st.error("Chưa đọc được nến VN30 cho ngày đã chọn.")
else:
    try:
        from vn30.m2_6_web_demo import service

        _, fut_raw, _, _ = service.builtin_frames()
        fut = (fut_raw.dropna(subset=["Date", "Open", "High", "Low", "Close"])
               .assign(Date=lambda d: pd.to_datetime(d["Date"])).sort_values("Date"))
        day_fut = fut[(fut["Date"] >= start) & (fut["Date"] < end)]
        bars = day_fut[["Date", "Open", "High", "Low", "Close", "Volume"]].reset_index(drop=True)
        # Đường dự báo F1M: giá đóng nến trước × exp(f̂/10⁴), dùng đúng f̂ của bước 5.
        sig_day = sig_df[(sig_df["Date"] >= start) & (sig_df["Date"] < end)].copy()
        query = sig_day[["Date"]].assign(day=sig_day["Date"].dt.normalize())
        ref = fut.assign(close_ts=fut["Date"] + pd.Timedelta(minutes=5),
                         day=fut["Date"].dt.normalize())
        prev = pd.merge_asof(query.sort_values("Date"),
                             ref.sort_values("close_ts")[["close_ts", "day", "Close"]],
                             left_on="Date", right_on="close_ts", by="day", direction="backward")
        merged = sig_day.merge(prev[["Date", "Close"]], on="Date", how="left")
        merged["pred_close"] = merged["Close"] * np.exp(merged["f_hat_bps"] / 1e4)
        fc = merged[["Date", "pred_close"]].dropna()
    except Exception:
        st.error("Chưa đọc được nến VN30F1M cho ngày đã chọn.")

if bars.empty:
    st.warning("Không có nến nào trong ngày đã chọn. Hãy chọn một ngày giao dịch khác.")
    ui.footer()
    st.stop()

bars = bars.reset_index(drop=True)
fig, chart_note = ui.price_chart(bars, fc)
if choice == "VN30F1M" and len(fig.data):
    fig.data[0].name = "VN30F1M 5 phút"
try:
    xmap = _xmap(fig, bars)
    n_markers = _add_markers(fig, bars, xmap, sig_df)
except Exception:
    xmap, n_markers = {}, 0

st.plotly_chart(fig, width="stretch")
if chart_note:
    st.caption(chart_note)
if n_markers == 0:
    signal_days = sig_df.loc[sig_df["signal"] != 0, "Date"].dt.strftime("%d/%m").unique()
    hint = (f" Chọn ngày {' hoặc '.join(signal_days[:2])} để xem marker." if len(signal_days) else "")
    st.caption("Ngày này không có nến nào phát tín hiệu Mua/Bán." + hint)
else:
    st.caption(f"{n_markers} nến có tín hiệu (tam giác xanh = Mua, đỏ = Bán).")

# ------------------------------------------------------------------------------------- chỉ báo kỹ thuật
picked = st.multiselect("Chỉ báo kỹ thuật (mặc định ẩn)", INDICATORS, default=[],
                        help="Tự tính bằng pandas trên đúng các nến đang xem; không cần TA-Lib.")
if picked:
    close = bars["Close"].astype(float)
    if "SMA 20" in picked:
        _add_line(fig, bars, xmap, close.rolling(20).mean(), "SMA 20", "#0969da")
    if "Ichimoku" in picked:
        ichi = _ichimoku(bars)
        _add_line(fig, bars, xmap, ichi["tenkan"], "Ichimoku Tenkan (9)", "#8250df")
        _add_line(fig, bars, xmap, ichi["kijun"], "Ichimoku Kijun (26)", "#bf3989", dash="dash")
    if "SMA 20" in picked or "Ichimoku" in picked:
        st.plotly_chart(fig, width="stretch")
        st.caption("Đường chỉ báo vẽ chồng lên nến, cùng trục giá.")

    if "MACD" in picked:
        macd = _macd(close)
        xs = [xmap.get(pd.Timestamp(d)) for d in bars["Date"]]
        fig_macd = go.Figure()
        fig_macd.add_trace(go.Bar(x=xs, y=macd["hist"], name="MACD histogram",
                                  marker_color=np.where(macd["hist"] >= 0, "#1a7f37", "#d1242f")))
        fig_macd.add_trace(go.Scatter(x=xs, y=macd["macd"], mode="lines", name="MACD",
                                      line={"color": "#0969da", "width": 1.3}))
        fig_macd.add_trace(go.Scatter(x=xs, y=macd["signal"], mode="lines", name="Signal",
                                      line={"color": "#9a6700", "width": 1.3}))
        fig_macd.update_layout(height=230, margin={"l": 45, "r": 15, "t": 10, "b": 10},
                               legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
                               xaxis={"visible": False})
        st.plotly_chart(fig_macd, width="stretch")
        st.caption("MACD (12/26/9) tính trên nến đang xem.")

    if "RSI" in picked:
        rsi = _rsi(close)
        xs = [xmap.get(pd.Timestamp(d)) for d in bars["Date"]]
        fig_rsi = go.Figure(go.Scatter(x=xs, y=rsi, mode="lines", name="RSI (14)",
                                       line={"color": "#8250df", "width": 1.4}))
        for level in (30, 70):
            fig_rsi.add_hline(y=level, line_width=1, line_dash="dot",
                              line_color="rgba(140,140,140,0.6)")
        fig_rsi.update_layout(height=200, margin={"l": 45, "r": 15, "t": 10, "b": 10},
                              showlegend=False, xaxis={"visible": False},
                              yaxis={"range": [0, 100]})
        st.plotly_chart(fig_rsi, width="stretch")
        st.caption("RSI (14) trên nến đang xem; vạch chấm là 30 và 70.")

# ------------------------------------------------------------------------------------- lịch sử tín hiệu
st.subheader("Lịch sử tín hiệu")
try:
    trades = web_common.study_csv("5_giao_dich_f1m", TRADES_FILE, parse_dates=["entry_date", "exit_date"])
    signals = sig_df[sig_df["signal"] != 0].copy()
    if signals.empty:
        st.caption("Không có tín hiệu Mua/Bán nào trong tập Test.")
    else:
        lo, hi = signals["Date"].min().date(), signals["Date"].max().date()
        picked_range = st.date_input("Lọc theo ngày", value=(lo, hi), min_value=lo, max_value=hi)
        if isinstance(picked_range, (tuple, list)):
            date_lo, date_hi = picked_range[0], picked_range[-1]
        else:
            date_lo = date_hi = picked_range
        mask = ((signals["Date"] >= pd.Timestamp(date_lo))
                & (signals["Date"] < pd.Timestamp(date_hi) + pd.Timedelta(days=1)))
        table_rows = signals[mask].copy()
        if table_rows.empty:
            st.caption("Không có tín hiệu nào trong khoảng ngày đã chọn.")
        else:
            by_date = (trades.rename(columns={"entry_date": "Date"})[["Date", "entry", "exit", "pnl"]])
            table_rows = table_rows.merge(by_date, on="Date", how="left")
            theta = _theta_by_date(meta, table_rows["Date"])
            show = pd.DataFrame({
                "Thời điểm": table_rows["Date"].dt.strftime("%d/%m %H:%M"),
                "Tín hiệu": table_rows["signal"].map({1: "Mua", -1: "Bán"}),
                "f̂ (bps)": table_rows["f_hat_bps"].map(ui.fmt_num),
                "θ (bps)": [ui.fmt_num(theta.get(pd.Timestamp(d))) for d in table_rows["Date"]],
                "Giá vào": table_rows["entry"].map(lambda v: ui.fmt_num(v, 1)),
                "Giá ra": table_rows["exit"].map(lambda v: ui.fmt_num(v, 1)),
                "Lãi/lỗ sau phí": table_rows["pnl"].map(ui.fmt_money),
            })
            st.dataframe(show, hide_index=True, width="stretch")
            st.caption("θ là ngưỡng tại đúng nến phát tín hiệu; lãi/lỗ đã trừ phí, trượt giá và thuế.")
            if client.mode() != "nhúng":
                st.caption("Chế độ HTTP chưa có endpoint nến phái sinh nên cột θ để trống.")
except Exception:
    st.caption("Chưa đọc được lịch sử tín hiệu từ kết quả chính thức.")

ui.footer()
