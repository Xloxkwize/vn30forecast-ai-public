"""Thành phần dùng chung cho các trang Streamlit: sidebar, hộp thông báo lần đầu, chân trang, định dạng số."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vn30.m2_6_web_demo import client, live_mode, service
from vn30.utils import git_commit

REPO = Path(__file__).resolve().parents[3]
DISCLAIMER = "Công cụ minh họa kết quả nghiên cứu, không phải khuyến nghị đầu tư."
DEFAULT_FEEDBACK = "https://github.com/huyennguyenkhanh876-hash/we-i-tech-/issues/new"
SESSION_GAP = 1.0  # khoảng chèn giữa hai phiên (sáng/chiều) tính theo bề rộng một nến

NOTICE_TITLE = "VN30 Forecast – Công cụ phân tích định lượng cho nhà đầu tư phái sinh VN30"
NOTICE_PARAGRAPHS = (
    "Trang này cung cấp dự báo chỉ số VN30, tín hiệu tham khảo cho hợp đồng VN30F1M và kết quả kiểm thử chiến "
    "lược. Tất cả được tạo tự động từ mô hình học sâu đã kiểm định thống kê.",
    "Thông tin trên trang chỉ nhằm hỗ trợ phân tích, không phải lời khuyến mua hay bán cho bất kỳ cá nhân nào. "
    "Hiệu quả trong quá khứ không bảo đảm kết quả tương lai. Giao dịch phái sinh có rủi ro cao. Bạn tự quyết định "
    "và tự chịu trách nhiệm với giao dịch của mình.",
    "Sản phẩm thuộc đề tài nghiên cứu khoa học \"Dự đoán chỉ số VN30 nhằm phục vụ cho các nhà đầu tư phái sinh\", "
    "Trường Đại học Ngoại thương.",
)
FOOTER_WARNING = ("Chỉ nhằm hỗ trợ phân tích, không phải lời khuyến mua bán. Hiệu quả quá khứ không bảo đảm kết quả "
                  "tương lai. Giao dịch phái sinh có rủi ro cao; người dùng tự quyết định và tự chịu trách nhiệm.")
FOOTER_CREDITS = ("Sản phẩm thuộc đề tài nghiên cứu khoa học, Khoa Công nghệ và Khoa học Dữ liệu, Trường Đại học "
                  "Ngoại thương. Biểu đồ: Plotly (giấy phép MIT) · Giao diện: Streamlit (giấy phép Apache 2.0).")


# ------------------------------------------------------------------------------------- định dạng
def _vi_number(text: str) -> str:
    """Đổi dấu phân cách kiểu Anh (1,234.56) sang kiểu Việt (1.234,56)."""
    return text.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def fmt_num(value, digits: int = 2) -> str:
    """Số thực kiểu Việt Nam; None/NaN thành dấu gạch ngang."""
    if value is None:
        return "—"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if f != f:  # NaN
        return "—"
    return _vi_number(f"{f:,.{digits}f}")


def fmt_vnd(value, digits: int = 0) -> str:
    """Tiền đồng kiểu Việt Nam, kèm hậu tố `đ`."""
    text = fmt_num(value, digits)
    return text if text == "—" else f"{text} đ"


def fmt_money(value, digits: int = 1) -> str:
    """Tiền theo NGHÌN đồng, kiểu Việt Nam (mục 9 của bản yêu cầu: "tiền theo nghìn VND")."""
    if value is None:
        return "—"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if f != f:
        return "—"
    return _vi_number(f"{f / 1000:,.{digits}f}") + " nghìn đ"


def fmt_pct(value, digits: int = 2) -> str:
    """Giá trị đã ở đơn vị phần trăm (ví dụ -0,76) cộng hậu tố `%`."""
    text = fmt_num(value, digits)
    return text if text == "—" else f"{text}%"


# ------------------------------------------------------------------------------------- thông báo lần đầu
@st.dialog("Lưu ý khi sử dụng")
def _notice_dialog() -> None:
    st.markdown(f"**{NOTICE_TITLE}**")
    for p in NOTICE_PARAGRAPHS:
        st.markdown(p)
    if st.button("Tôi đã hiểu", type="primary"):
        st.session_state["notice_ok"] = True
        st.rerun()


def show_notice() -> None:
    """Hộp thông báo hiện ở đầu mỗi phiên cho tới khi người dùng bấm "Tôi đã hiểu"."""
    if os.environ.get("VN30_NO_NOTICE") == "1":
        return
    if not st.session_state.get("notice_ok"):
        _notice_dialog()


def footer() -> None:
    """Chân trang dùng chung: cảnh báo ngắn + bảng thuật ngữ + ghi công (mục 9 và 12 của bản yêu cầu)."""
    from vn30.m2_6_web_demo import terms

    st.divider()
    st.caption(FOOTER_WARNING)
    with st.expander("Thuật ngữ (rê chuột vào thuật ngữ trong bài để xem nhanh)"):
        for item in terms.glossary():
            st.markdown(f"- **{item['Thuật ngữ']}** — {item['Giải thích']}")
    st.caption(FOOTER_CREDITS)


# ------------------------------------------------------------------------------------- biểu đồ giá
def price_chart(bars: pd.DataFrame, fc: pd.DataFrame) -> tuple[go.Figure, str | None]:
    """Biểu đồ nến theo thứ tự nến, tách PHIÊN SÁNG / PHIÊN CHIỀU trong cùng ngày.

    Quy ước: một "phiên" là một buổi giao dịch (sáng 09:15–11:30, chiều 13:00–14:45); nghỉ trưa và qua đêm
    ngăn cách hai phiên. Trục x đánh số theo nến và chèn một khoảng nhỏ ở mỗi ranh giới phiên, nên không có
    khoảng trống thời gian thật nhưng vẫn thấy rõ hai buổi của mỗi ngày.
    Đường dự báo bị ngắt ở mỗi ranh giới và chỉ vẽ khi khoảng không quá 300 nến.
    """
    bars = bars.reset_index(drop=True).copy()
    bars["_ts"] = pd.to_datetime(bars["Date"])
    bars = bars.sort_values("_ts").reset_index(drop=True)

    new_day = bars["_ts"].dt.normalize().ne(bars["_ts"].dt.normalize().shift())
    lunch = bars["_ts"].diff() > pd.Timedelta(minutes=15)     # nghỉ trưa, qua đêm, hoặc thiếu nến
    new_session = (new_day | lunch).fillna(True)
    session_id = new_session.cumsum() - 1
    boundary = new_session & (bars.index > 0)

    bars["_session"] = session_id
    bars["_i"] = np.arange(len(bars), dtype=float) + SESSION_GAP * session_id.to_numpy()

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=bars["_i"], open=bars["Open"], high=bars["High"], low=bars["Low"], close=bars["Close"],
        name="VN30 5 phút", customdata=bars[["Date"]].to_numpy(),
        hovertemplate="%{customdata[0]}<br>Mở %{open:.2f} · Cao %{high:.2f} · Thấp %{low:.2f} · "
                      "Đóng %{close:.2f}<extra></extra>"))

    note = None
    if not fc.empty:
        pos = dict(zip(bars["Date"], bars["_i"]))
        sess = dict(zip(bars["Date"], bars["_session"]))
        fc = fc.assign(_i=fc["Date"].map(pos), _s=fc["Date"].map(sess)).dropna(subset=["_i"])
        fc = fc.assign(_ts=pd.to_datetime(fc["Date"])).sort_values("_i")
        if len(fc) <= 300:
            xs, ys, cur = [], [], None
            for i, y, s in zip(fc["_i"], fc["pred_close"], fc["_s"]):
                if cur is not None and s != cur:      # ngắt ở mỗi ranh giới phiên (nghỉ trưa lẫn qua đêm)
                    xs.append(None)
                    ys.append(None)
                xs.append(float(i))
                ys.append(float(y))
                cur = s
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Dự báo nến kế tiếp",
                                     line={"color": "#d1242f", "width": 1.4, "dash": "dot"},
                                     hoverinfo="skip", connectgaps=False))
        else:
            note = (f"Khoảng dài ({len(fc):,} nến) nên biểu đồ không vẽ đường dự báo từng nến để khỏi che nến; "
                    "chất lượng dự báo xem ở khung \"Độ tin cậy\" bên dưới.")

    # Vạch ngăn cách giữa các phiên (nghỉ trưa và qua đêm)
    edges = bars.index[boundary]
    if len(edges):
        x_before = bars.loc[edges - 1, "_i"].to_numpy()
        x_after = bars.loc[edges, "_i"].to_numpy()
        for x in (x_before + x_after) / 2:
            fig.add_vline(x=float(x), line_width=1, line_dash="dot",
                          line_color="rgba(140,140,140,0.45)")

    starts = bars.index[new_session]
    tickvals = [float(bars.loc[i, "_i"]) for i in starts]
    ticktext = [bars.loc[i, "_ts"].strftime("%d/%m") if new_day.iloc[i]
                else bars.loc[i, "_ts"].strftime("%H:%M") for i in starts]
    fig.update_xaxes(tickvals=tickvals, ticktext=ticktext, showgrid=False, zeroline=False,
                     ticklabeloverflow="allow")
    fig.update_layout(height=520, xaxis_rangeslider_visible=False,
                      margin={"l": 45, "r": 15, "t": 30, "b": 10},
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.02})
    return fig, note


# ------------------------------------------------------------------------------------- sidebar
@st.cache_data(ttl=300, max_entries=2, show_spinner=False)
def _commit() -> str:
    return git_commit(REPO)


@st.fragment(run_every=300)
def _live_refresh_block() -> None:
    """Cập nhật `data/live/` mỗi 5 phút trong giờ giao dịch; lỗi thì báo ngắn và tự dùng dữ liệu phát lại."""
    if os.environ.get("VN30_NO_LIVE_FETCH") == "1":   # chốt cho test: không gọi mạng
        st.caption("Live: đã tắt gọi mạng trong môi trường kiểm thử.")
        return
    now = pd.Timestamp.now()
    last = st.session_state.get("live_refreshed")
    due = last is None or (now - pd.Timestamp(last)).total_seconds() >= 300
    if due:
        ok, msg = live_mode.fetch_live()
        st.session_state["live_refreshed"] = str(now.floor("s"))
        st.session_state["live_ok"] = ok
        st.session_state["live_message"] = msg
        if ok:
            service.clear_cache()
            st.rerun(scope="app")      # nến mới đã nối vào data/live: vẽ lại toàn bộ trang
    ok = bool(st.session_state.get("live_ok", True))
    msg = st.session_state.get("live_message") or "Đang chờ lần cập nhật đầu tiên."
    st.caption(("✓ " if ok else "⚠ ") + msg)


def sidebar() -> None:
    """Khung bên trái dùng chung: tên app, công tắc Cơ bản/Chuyên gia, trạng thái dữ liệu, miễn trừ."""
    from vn30.m2_6_web_demo import web_common

    web_common.init_state()
    with st.sidebar:
        st.title("VN30Forecast AI")
        st.caption(web_common.say("Kết quả nghiên cứu đã kiểm định thống kê; đọc Chuyên gia để xem protocol.",
                                  "Đọc nhanh: mô hình dự báo gì, tín hiệu hiện tại, và sau phí có lãi không."))

        st.radio("Chế độ xem", ["Cơ bản", "Chuyên gia"], horizontal=True, key="view_mode",
                 help="Cơ bản: kết luận bằng lời thường. Chuyên gia: thêm bảng MAE/DM, ablation, protocol.")
        st.session_state["expert"] = st.session_state["view_mode"] == "Chuyên gia"

        st.radio("Nguồn dữ liệu", ["Phát lại", "Live DNSE"], horizontal=True, key="data_choice",
                 help="Live: lấy nến mới từ DNSE mỗi 5 phút trong giờ giao dịch. Ngoài giờ app tự phát lại một "
                      "phiên trong tập Test.")
        want_live = st.session_state["data_choice"] == "Live DNSE"
        if want_live and live_mode.market_open():
            _live_refresh_block()
        live_ok = bool(st.session_state.get("live_ok", True))
        in_hours = live_mode.market_open()
        effective = "live" if (want_live and live_ok and in_hours) else "replay"
        service.set_data_mode(effective)
        st.session_state["data_mode"] = effective

        if effective == "live":
            st.caption(f"Nguồn: **Live DNSE**, tự cập nhật mỗi 5 phút. Nến cuối: {live_mode.last_bar() or '—'}.")
        elif want_live:
            why = ("ngoài giờ giao dịch" if not in_hours else "không lấy được dữ liệu DNSE")
            st.caption(f"Nguồn: **Phát lại** ({why}) — nến lịch sử trong tập Test.")
        else:
            st.caption("Nguồn: **Phát lại** — nến lịch sử trong tập Test, không cần mạng.")

        st.divider()
        st.markdown("### Mô hình")
        try:
            m = client.meta()
            hp = m.get("hp", {})
            st.markdown(
                f"- **Fingerprint:** `{m.get('fingerprint', '—')}`\n"
                f"- **Biến thể:** {m.get('variant', '—')}\n"
                f"- **Lookback:** {hp.get('lookback', '—')} nến\n"
                f"- **Cửa sổ vượt ngày:** {'Có' if m.get('cross_day_window') else 'Không (trong ngày)'}\n"
                f"- **Nến cuối của dữ liệu:** {m.get('data_last_bar') or '—'}"
            )
        except Exception:  # gói mô hình thiếu/hỏng: báo ngắn, không lộ traceback
            st.error("Không đọc được thông tin mô hình. Xem mục Nguồn & đóng góp để biết cách chạy lại.")

        st.divider()
        st.markdown("### Bản dựng")
        st.markdown(f"- **Mã commit:** `{_commit()}`")
        st.markdown(f"- **Python:** {sys.version.split()[0]}")
        st.markdown(f"- **Chế độ kết nối:** **{client.mode()}**")
        if web_common.expert():
            st.markdown(web_common.OFFICIAL_BANNER)

        with st.expander("Nguồn & đóng góp"):
            st.markdown("- **Thư viện:** Plotly (MIT), Streamlit (Apache 2.0) — ghi công theo giấy phép.\n"
                        "- **Thông số hợp đồng:** công bố của HNX và VSDC.\n"
                        "- **Thuế TNCN phái sinh:** Thông tư 87/2026/TT-BTC, Điều 5 (hiệu lực 01/07/2026).\n"
                        "- **Dữ liệu giá:** bộ dữ liệu của nhóm; nến mới lấy từ API công khai DNSE.\n"
                        "- **Của nhóm:** mô hình BiLSTM 24 đặc trưng, calibration Spot→F1M, ngưỡng chi phí "
                        "và engine backtest.")

        st.divider()
        st.caption(DISCLAIMER + " Sau phí, mô hình chưa tạo ra lợi nhuận.")
        feedback = os.environ.get("VN30_FEEDBACK_URL") or DEFAULT_FEEDBACK
        st.link_button("Báo lỗi / góp ý", feedback, use_container_width=True)

    show_notice()
