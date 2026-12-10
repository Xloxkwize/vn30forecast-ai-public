"""Trang "Hiệu quả chiến lược": kể lại kết quả giao dịch đã lưu, không chạy lại backtest.

Số liệu lấy từ `web_common.trading_table()` (Table 4), `cost_lookup()` (Table 5) và file đường vốn
`test_tin_hieu_va_von.csv` của bước 5. Không có số nào được gõ tay; kịch bản chưa chạy thì báo thiếu,
không suy đoán.
"""
from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # .../src

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from vn30.m2_6_web_demo import ui, web_common as wc
from vn30.m2_6_web_demo.terms import tt

ui.sidebar()

MODEL_COLOR = "#4a6f8a"   # mô hình: xám-xanh
BENCH_COLOR = "#9aa4ae"   # chuẩn so sánh: xám
LOSS_COLOR = "#d1242f"    # kết quả âm: đỏ


# ------------------------------------------------------------------------------------- tiện ích
def _vi_date(value) -> str:
    """Ngày kiểu Việt Nam; nhận ISO (2026-06-01) hoặc dd/mm/yyyy."""
    text = str(value)[:10]
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%d/%m/%Y")
        except ValueError:
            continue
    return text


def _name(label: str) -> str:
    return wc.MODEL_LABELS.get(label, label)


def _p(value) -> str:
    """p-value: dưới ngưỡng hiển thị thì ghi rõ, còn lại 4 chữ số thập phân."""
    try:
        p = float(value)
    except (TypeError, ValueError):
        return "—"
    if p != p:
        return "—"
    return "< 0,0001" if p < 0.0001 else ui.fmt_num(p, 4)


def _perm_p() -> float:
    """p của kiểm định hoán vị chiều tín hiệu, đọc từ KET_LUAN.txt của bước 5."""
    try:
        text = (Path(wc.official_run("5_giao_dich_f1m")) / "KET_LUAN.txt").read_text(encoding="utf-8")
    except Exception:  # thiếu file: trả NaN, trang tự ghi "—"
        return float("nan")
    match = re.search(r"p hoán vị\s*=\s*([0-9.]+|nan)", text)
    try:
        return float(match.group(1)) if match else float("nan")
    except ValueError:
        return float("nan")


# ------------------------------------------------------------------------------------- mở đầu
st.title("Hiệu quả chiến lược")
st.caption("Trang chỉ đọc kết quả đã tính sẵn của đề tài (bước 5); không chạy lại backtest.")

try:
    trades = wc.trading_table()
    model_rows = trades[trades["label"] == wc.MODEL_LABELS["model"]]
    if model_rows.empty:
        raise ValueError("không thấy dòng chiến lược mô hình")
    row = model_rows.iloc[0]
except Exception:
    st.error("Không đọc được kết quả giao dịch đã lưu của bước 5. Xem mục Nguồn & đóng góp để chạy lại.")
    ui.footer()
    st.stop()

try:
    equity = wc.study_csv("5_giao_dich_f1m", "test_tin_hieu_va_von.csv", parse_dates=["Date"])
    equity = equity.sort_values("Date").reset_index(drop=True)
except Exception:
    equity = pd.DataFrame()

start_date = wc.split_timeline()[-1]["from"]
end_date = equity["Date"].iloc[-1] if not equity.empty else wc.split_timeline()[-1]["to"]
final_equity = float(equity["equity"].iloc[-1]) if not equity.empty else None
trades_n = int(row["Closed_Trades"])
pnl = float(row["Net_PnL_VND"])
ret = float(row["Net_Return_pct"])

st.markdown(f"**Nếu có 100 triệu đồng từ ngày {_vi_date(start_date)} và cứ làm đúng theo tín hiệu của mô hình…**")
st.markdown(
    f"Đến hết ngày {_vi_date(end_date)}, tài khoản còn khoảng "
    f"**{ui.fmt_money(final_equity) if final_equity is not None else '—'}**. "
    f"Mô hình chỉ mở **{trades_n} lệnh** trong cả giai đoạn; sau phí, thuế và trượt giá, kết quả là "
    f"**{ui.fmt_money(pnl)}** ({ui.fmt_pct(ret, 2)}). Nói ngắn gọn: làm theo tín hiệu chưa sinh lời, nhưng cũng "
    "không lỗ nặng vì mô hình đứng ngoài gần như toàn bộ thời gian."
)

# ------------------------------------------------------------------------------------- so sánh 4 cách
st.subheader("Bốn cách làm, cùng một giai đoạn Test")

cmp = trades.copy()
cmp["name"] = cmp["label"].map(_name)
preferred = [wc.MODEL_LABELS["model"], "EMA(9/21)", "Mua–giữ trong ngày", "Đứng ngoài"]
cmp["_order"] = cmp["name"].map(lambda n: preferred.index(n) if n in preferred else len(preferred))
cmp = cmp.sort_values("_order").reset_index(drop=True)

colors = []
for pnl_i, name_i in zip(cmp["Net_PnL_VND"], cmp["name"]):
    if float(pnl_i) < 0:
        colors.append(LOSS_COLOR)                       # dấu âm tô đỏ
    elif name_i == wc.MODEL_LABELS["model"]:
        colors.append(MODEL_COLOR)
    else:
        colors.append(BENCH_COLOR)

fig = go.Figure(go.Bar(
    x=cmp["Net_PnL_VND"] / 1000, y=cmp["name"], orientation="h",
    marker_color=colors,
    customdata=cmp[["Net_PnL_VND", "Net_Return_pct", "Closed_Trades"]].to_numpy(),
    hovertemplate=("%{y}<br>Net P&L: %{customdata[0]:,.0f} đ<br>Lợi nhuận: %{customdata[1]:.2f}%"
                   "<br>Số lệnh: %{customdata[2]:.0f}<extra></extra>")))
fig.add_vline(x=0, line_width=1, line_color="rgba(100,100,100,0.6)")
fig.update_layout(height=320, margin={"l": 10, "r": 15, "t": 10, "b": 10},
                  xaxis_title="Net P&L (nghìn đồng)", yaxis_title=None)
st.plotly_chart(fig, width="stretch")
st.caption(f"Thanh đỏ là kết quả âm. {tt('pnl')} ở đây đã trừ phí, thuế và trượt giá theo kịch bản cơ sở "
           "của paper.", unsafe_allow_html=True)

compare = pd.DataFrame({
    "Chiến lược": cmp["name"],
    "P&L": cmp["Net_PnL_VND"].map(ui.fmt_money),
    "Lợi nhuận": cmp["Net_Return_pct"].map(lambda v: ui.fmt_pct(v, 2)),
    "Số lệnh": cmp["Closed_Trades"].map(lambda v: f"{int(v)}"),
})
st.dataframe(compare, hide_index=True, width="stretch")

# ------------------------------------------------------------------------------------- đường vốn
st.subheader("Đường vốn của chiến lược")
if equity.empty or "equity" not in equity:
    st.info("Không tìm thấy file đường vốn của bước 5 trong kết quả đã lưu.")
else:
    fig_eq = go.Figure(go.Scatter(x=equity["Date"], y=equity["equity"], mode="lines", name="Vốn",
                                  line={"color": MODEL_COLOR, "width": 1.8}))
    fig_eq.add_hline(y=float(equity["equity"].iloc[0]), line_width=1, line_dash="dash",
                     line_color="rgba(120,120,120,0.6)")
    fig_eq.update_layout(height=360, margin={"l": 10, "r": 15, "t": 10, "b": 10},
                         yaxis_title="Vốn (đ)", xaxis_title=None)
    st.plotly_chart(fig_eq, width="stretch")

st.caption("Kết quả đã lưu chỉ có đường vốn của chiến lược mô hình; repo **chưa có** đường vốn từng chuẩn "
           "(EMA, mua–giữ trong ngày, đứng ngoài), nên trang không vẽ thêm.")

# ------------------------------------------------------------------------------------- công cụ chi phí
st.subheader("Công cụ khám phá chi phí")
st.markdown("Cùng một bộ tín hiệu, đổi cách tính chi phí để xem kết quả nhạy thế nào. "
            "Đây không phải kết quả chính thức của paper.")

c1, c2 = st.columns(2)
investor = c1.selectbox("Loại nhà đầu tư", ["Cá nhân – có thuế TNCN", "Không chịu thuế 0,1%"],
                        key="cost_investor",
                        help="Thuế TNCN phái sinh 0,1% trên giá trị hợp đồng, theo Thông tư 87/2026/TT-BTC.")
slippage = c2.radio("Trượt giá mỗi chiều", [0, 1, 2], index=1, key="cost_slippage",
                    format_func=lambda v: f"{v} tick", horizontal=True)

c3, c4 = st.columns(2)
window = c3.radio("Cửa sổ lookback", [24, 200], key="cost_window",
                  format_func=lambda v: f"{v} nến", horizontal=True,
                  help="24 nến là kịch bản chính (bước 5); 200 nến là lần chạy bổ sung (bước 5b).")
fee = c4.selectbox("Phí môi giới mỗi chiều", [2000, 3000], key="cost_fee",
                   format_func=lambda v: ui.fmt_vnd(v))

tax = investor.startswith("Cá nhân")

st.markdown("**Phân tích độ nhạy, tính sau khi mở tập test, không dùng để chọn mô hình.**")
st.caption(wc.COST_PENDING)

scenario = None
if fee != 2000:
    st.warning("Kết quả đã lưu **chưa có kịch bản** phí môi giới 3.000đ — cần chạy lại bước 5 với phí mới. "
               "Trang không suy đoán số thay thế.")
else:
    try:
        scenario = wc.cost_lookup(int(window), int(slippage), tax)
    except Exception:
        st.error("Không đọc được bảng độ nhạy chi phí đã lưu cho kịch bản này.")
    if scenario is not None and not scenario:
        st.warning("Kết quả đã lưu **chưa có kịch bản** này — cần chạy lại bước 5 với cấu hình tương ứng. "
                   "Trang không suy đoán số thay thế.")

if scenario:
    m1, m2, m3 = st.columns(3)
    m1.metric("Net P&L", ui.fmt_money(scenario["Net_PnL_VND"]))
    m2.metric("Số lệnh đóng", f"{int(scenario['Closed_Trades'])}")
    m3.metric("Sharpe ngày", ui.fmt_num(scenario["Daily_Sharpe"], 2))
    st.caption(
        f"Lợi nhuận ròng {ui.fmt_pct(scenario['Net_Return_pct'], 2)} · kịch bản: lookback {window} nến, "
        f"trượt giá {slippage} tick/chiều, phí môi giới {ui.fmt_vnd(fee)}/chiều, "
        f"{'có' if tax else 'không'} thuế TNCN 0,1%."
    )
    if int(scenario["Closed_Trades"]) == 0:
        st.info("Kịch bản này không mở lệnh nào, nên P&L bằng 0 và Sharpe không có ý nghĩa.")

# ------------------------------------------------------------------------------------- chỉ số chi tiết
with st.expander("Chỉ số chi tiết"):
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Sharpe ngày", ui.fmt_num(row["Daily_Sharpe"], 2))
    d2.metric("Max drawdown", ui.fmt_pct(row["Max_Drawdown_pct"], 2))
    d3.metric("p Newey–West", _p(row["p_mean_daily_pnl_ne_0_NW"]))
    d4.metric("p hoán vị", _p(_perm_p()))

    st.markdown(
        f"- {tt('sharpe')} ngày tính trên lợi nhuận theo ngày của chiến lược mô hình.\n"
        f"- {tt('mdd')} là mức sụt giảm lớn nhất từ đỉnh tài khoản.\n"
        f"- p Newey–West kiểm định lãi/lỗ ngày trung bình khác 0; p hoán vị kiểm định chiều tín hiệu có "
        f"thông tin thật hay chỉ là ngẫu nhiên. Ngưỡng đã chốt trước khi mở Test: p < {ui.fmt_num(wc.ALPHA, 2)}.",
        unsafe_allow_html=True)

# ------------------------------------------------------------------------------------- kết luận
st.subheader("Kết luận trung thực")

benchmarks = cmp[cmp["name"] != wc.MODEL_LABELS["model"]]
best_bench = float(benchmarks["Net_PnL_VND"].max()) if not benchmarks.empty else float("nan")

st.markdown(
    f"Trên tập Test, chiến lược **lỗ {ui.fmt_money(abs(pnl))}** ({ui.fmt_pct(ret, 2)}) và **không đạt cả ba "
    f"điều kiện** đã chốt trước khi mở Test: (1) Net P&L còn âm và thấp hơn mức tốt nhất trong ba chuẩn "
    f"({ui.fmt_money(best_bench)}); (2) p Newey–West = {_p(row['p_mean_daily_pnl_ne_0_NW'])}; "
    f"(3) p hoán vị = {_p(_perm_p())}. Cả hai p đều lớn hơn {ui.fmt_num(wc.ALPHA, 2)}."
)

try:
    zero_tax = wc.cost_lookup(24, 1, False)
except Exception:
    zero_tax = {}
if zero_tax:
    st.markdown(
        f"Điều đáng chú ý: ở kịch bản **bỏ thuế TNCN 0,1%**, kết quả đã lưu là "
        f"**{ui.fmt_money(zero_tax['Net_PnL_VND'])}** ({ui.fmt_pct(zero_tax['Net_Return_pct'], 2)}). "
        "Đó là hiện tượng của một kịch bản bỏ hẳn một khoản chi phí có thật — không phải bằng chứng "
        "chiến lược có lãi. Đọc đúng hiện tượng, không diễn giải thành \"có lãi\"."
    )

verdict = ""
try:
    lines = [ln.strip() for ln in
             (Path(wc.official_run("5_giao_dich_f1m")) / "KET_LUAN.txt").read_text(encoding="utf-8").splitlines()]
    verdict = next((ln for ln in lines if ln.startswith("KẾT LUẬN:")), "")
except Exception:
    verdict = ""
if verdict:
    st.error(verdict)

ui.footer()
