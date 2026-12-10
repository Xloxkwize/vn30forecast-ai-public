"""Thẻ tín hiệu và thanh so sánh |f̂| với ngưỡng θ, dùng chung cho trang "Hôm nay".

Quy ước màu của bản yêu cầu: xanh = Mua, đỏ = Bán, xám = Đứng ngoài.
`threshold_bps(meta, ref_price)` tính lại đúng công thức ngưỡng của bước 5
(chi phí khứ hồi + đệm an toàn + z × độ lệch chuẩn phần dư) từ thông tin gói mô hình.
"""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from vn30.m2_6_web_demo import terms, ui

LABELS = {1: "Mua", -1: "Bán", 0: "Đứng ngoài"}
COLORS = {1: "#1a7f37", -1: "#d1242f", 0: "#6e7781"}
ONE_LINER = {
    0: "Biến động dự kiến quá nhỏ, chưa đủ bù phí mua bán.",
    1: "Dự báo tăng đủ mạnh để bù phí và thuế của một lần mua bán.",
    -1: "Dự báo giảm đủ mạnh để bù phí và thuế của một lần mua bán.",
}
THETA_COLOR = "#9a6700"


def label(code) -> str:
    return LABELS.get(int(code), LABELS[0])


def color(code) -> str:
    return COLORS.get(int(code), COLORS[0])


def one_liner(code) -> str:
    return ONE_LINER.get(int(code), ONE_LINER[0])


def threshold_bps(meta: dict, ref_price: float) -> float:
    """Ngưỡng vào lệnh θ (bps), đúng công thức `signals.threshold_bps` nhưng không cần torch."""
    from vn30.m2_5_giao_dich.strategy import roundtrip_cost_bps

    tc = dict(meta["trading"])
    cost = roundtrip_cost_bps(float(ref_price), tc)
    return float(cost + float(tc["safety_buffer_bps"])
                 + float(meta["z"]) * float(meta["calibration"]["resid_std_bps"]))


def card(signal: dict) -> None:
    """Thẻ lớn: nhãn tín hiệu, một câu giải thích, và f̂/θ nhỏ bên dưới."""
    code = int(signal.get("signal", 0) or 0)
    col = color(code)
    f = signal.get("f_hat_bps")
    th = signal.get("threshold_bps")
    ref = signal.get("ref_price")
    st.markdown(
        f"""
        <div style="border-left: 8px solid {col}; padding: 0.6rem 1rem; margin: 0.4rem 0 0.2rem 0;
                    background: rgba(127,127,127,0.08); border-radius: 6px;">
          <div style="font-size: 0.85rem; letter-spacing: 0.08em; color: #6e7781;">
            TÍN HIỆU NẾN VN30F1M KẾ TIẾP
          </div>
          <div style="font-size: 2.1rem; font-weight: 700; color: {col};">{label(code)}</div>
          <div style="font-size: 1.05rem;">{one_liner(code)}</div>
          <div style="font-size: 0.9rem; color: #57606a; margin-top: 0.35rem;">
            {terms.tt("fhat")} = <b>{ui.fmt_num(f)} bps</b> ·
            {terms.tt("theta")} = <b>{ui.fmt_num(th)} bps</b> ·
            giá tham chiếu: <b>{ui.fmt_num(ref)}</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def compare_chart(f_hat_bps, threshold_bps) -> go.Figure:
    """Hai thanh ngang |f̂| và θ để thấy ngay vì sao có/không có tín hiệu."""
    f = abs(float(f_hat_bps))
    t = float(threshold_bps)
    f_color = COLORS[1] if f > t else COLORS[0]
    fig = go.Figure(go.Bar(
        x=[f, t], y=["|f̂|", "θ"], orientation="h",
        marker_color=[f_color, THETA_COLOR],
        text=[ui.fmt_num(f), ui.fmt_num(t)], textposition="outside",
        hovertemplate="%{y}: %{x:.2f} bps<extra></extra>"))
    fig.update_layout(
        height=170, showlegend=False, bargap=0.45,
        margin={"l": 55, "r": 40, "t": 10, "b": 30},
        xaxis={"title": "bps", "rangemode": "tozero"})
    return fig
