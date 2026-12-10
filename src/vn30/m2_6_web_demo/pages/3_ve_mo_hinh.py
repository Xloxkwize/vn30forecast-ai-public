"""Trang "Về mô hình": pipeline, Table 2/3, decision rule và timeline — đọc từ kết quả đã lưu.

Ở chế độ Cơ bản chỉ hiện sơ đồ pipeline, vài câu giải thích và thông điệp chốt; bảng số liệu, protocol
và bảng thuật ngữ chỉ hiện khi `web_common.expert()`.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # .../src

import pandas as pd
import streamlit as st

from vn30.m2_6_web_demo import ui, web_common as wc
from vn30.m2_6_web_demo import terms
from vn30.m2_6_web_demo.terms import tt

ui.sidebar()

PASS = "✅ Pass"
FAIL = "❌ Fail"
NA = "—"

PIPELINE = """
digraph pipeline {
  rankdir=LR;
  graph [pad="0.2", nodesep="0.35", ranksep="0.5"];
  node [shape=box, style="rounded,filled", fillcolor="#eef2f6", color="#9aa4ae",
        fontname="Helvetica", fontsize=11, margin="0.14,0.08"];
  edge [color="#9aa4ae", arrowsize=0.7];
  data   [label="Dữ liệu 5 phút\\nVN30 + VN30F1M"];
  feat   [label="Đặc trưng\\ngiá · chỉ báo · phái sinh · tin tức"];
  model  [label="BiLSTM\\nhọc chuỗi"];
  calib  [label="Hiệu chỉnh\\nSpot → F1M"];
  signal [label="Tín hiệu\\nmua / bán / đứng ngoài"];
  bt     [label="Backtest\\nchấm một lần trên Test"];
  data -> feat -> model -> calib -> signal -> bt;
}
"""


# ------------------------------------------------------------------------------------- tiện ích
def _p(value) -> str:
    try:
        p = float(value)
    except (TypeError, ValueError):
        return NA
    if p != p:
        return NA
    return "< 0,0001" if p < 0.0001 else ui.fmt_num(p, 4)


def _mae(mae, std) -> str:
    sd = ui.fmt_num(std, 4)
    return f"{ui.fmt_num(mae, 4)} ± {sd}" if sd != NA else ui.fmt_num(mae, 4)


def _date(value) -> str:
    """Ngày kiểu Việt Nam (dd/mm/yyyy); nhận ISO hoặc dd/mm/yyyy."""
    text = str(value)[:10]
    for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%d/%m/%Y")
        except ValueError:
            continue
    return text


def _won(row) -> str:
    total = int(row["windows_total"])
    return NA if total == 0 else f"{int(row['windows_won'])}/{total}"


def _badge(result: str) -> str:
    return PASS if result == "Pass" else FAIL if result == "Fail" else NA


def _table2(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Mô hình": df["label"],
        "MAE (± s.d.)": [_mae(m, s) for m, s in zip(df["mae"], df["mae_std"])],
        "Đúng hướng (%)": df["da"].map(lambda v: ui.fmt_pct(v, 2)),
        "ΔMAE so với Naive (%)": df["dmae_pct"].map(lambda v: ui.fmt_pct(v, 2)),
        "DM p": df["dm_p"].map(_p),
        "Cửa sổ thắng": df.apply(_won, axis=1),
        "Kết quả": df["result"].map(_badge),
    })


def _table3(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Nhóm đặc trưng": df["inputs"],
        "MAE (± s.d.)": [_mae(m, s) for m, s in zip(df["mae"], df["mae_std"])],
        "Đúng hướng (%)": df["da"].map(lambda v: ui.fmt_pct(v, 2)),
        "ΔMAE so với bước trước (%)": df["dmae_vs_prev"].map(lambda v: ui.fmt_pct(v, 2)),
        "DM p": df["dm_p"].map(_p),
        "Cửa sổ thắng": df.apply(_won, axis=1),
        "Kết quả": df["result"].map(_badge),
    })


def _table3b(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Mô hình": df["label"],
        "MAE": df["mae"].map(lambda v: ui.fmt_num(v, 4)),
        "Đúng hướng (%)": df["da"].map(lambda v: ui.fmt_pct(v, 2)),
        "ΔMAE so với BiLSTM (%)": df["dmae_vs_bilstm_pct"].map(lambda v: ui.fmt_pct(v, 2)),
        "ΔMAE so với Naive (%)": df["dmae_vs_naive_pct"].map(lambda v: ui.fmt_pct(v, 2)),
        "DM p (so với BiLSTM)": df["dm_p_vs_bilstm"].map(_p),
        "Cửa sổ thắng": df.apply(lambda r: f"{int(r['windows_won_vs_bilstm'])}/{int(r['windows_total'])}"
                                 if int(r["windows_total"]) else NA, axis=1),
        "Kết quả": df["result_vs_bilstm"].map(_badge),
    })


# ------------------------------------------------------------------------------------- mở đầu
st.title("Về mô hình")
st.caption("Mô hình, đặc trưng và cách kiểm định — toàn bộ số liệu đọc từ kết quả chính thức đã lưu.")

st.subheader("Luồng xử lý")
st.graphviz_chart(PIPELINE, width="stretch")

if wc.expert():
    st.markdown(
        f"Dữ liệu 5 phút đi qua bốn nhóm đặc trưng (giá, chỉ báo kỹ thuật, dữ liệu phái sinh VN30F1M, tin tức), "
        f"vào mạng BiLSTM, rồi được hiệu chỉnh từ dự báo chỉ số VN30 sang lợi suất hợp đồng tương lai. "
        f"Tín hiệu chỉ được tạo khi lợi nhuận kỳ vọng vượt ngưỡng chi phí; {tt('rule')} quyết định mô hình có "
        "được coi là tốt hơn hay không.",
        unsafe_allow_html=True)
else:
    st.markdown(
        "Mô hình đọc dữ liệu giá 5 phút của chỉ số VN30 và hợp đồng VN30F1M, biến thành các đặc trưng, rồi cho "
        "mạng BiLSTM học chuỗi. Dự báo chỉ số được hiệu chỉnh sang hợp đồng tương lai, sau đó luật ngưỡng biến "
        "thành tín hiệu mua, bán hoặc đứng ngoài. Tín hiệu chỉ được chấm điểm **một lần** trên tập Test."
    )

if wc.expert():
    # --------------------------------------------------------------------------------- Table 2
    st.subheader("Table 2 — So sánh mô hình trên đặc trưng giá")
    st.markdown(
        f"MAE càng thấp càng tốt; {tt('dm')} p dưới 0,05 nghĩa là chênh lệch khó do may mắn. "
        "Cột Kết quả tính lại từ đủ ba điều kiện, không chép kết luận có sẵn.",
        unsafe_allow_html=True)
    try:
        t2 = wc.model_table()
        st.dataframe(_table2(t2), hide_index=True, width="stretch")
    except Exception:
        st.error("Không đọc được bảng so sánh mô hình (Table 2) từ kết quả đã lưu.")

    # --------------------------------------------------------------------------------- Table 3
    st.subheader("Table 3 — Thêm từng nhóm đặc trưng")
    st.markdown(
        "Mỗi dòng so với **bước ngay trước** nó, không phải so với Naive. Đây là phần trả lời câu hỏi: "
        "nguồn thông tin hay kiến trúc mới là thứ tạo ra khác biệt?",
        unsafe_allow_html=True)
    try:
        t3 = wc.ablation_table()
        st.dataframe(_table3(t3), hide_index=True, width="stretch")
    except Exception:
        st.error("Không đọc được bảng ablation (Table 3) từ kết quả đã lưu.")

    st.markdown("**Hai mô hình cây với cùng đặc trưng phái sinh** (bước 3b):")
    try:
        tb = wc.tree_with_futures()
        st.dataframe(_table3b(tb), hide_index=True, width="stretch")
    except Exception:
        st.error("Không đọc được bảng LightGBM/Random Forest của bước 3b.")

    # --------------------------------------------------------------------------------- decision rule
    st.subheader("Decision rule đã chốt trước khi mở Test")
    st.markdown(wc.rule_text())
    for point in wc.protocol_points():
        st.markdown(f"- {point}")

    # --------------------------------------------------------------------------------- timeline
    st.subheader("Chia dữ liệu")
    try:
        timeline = pd.DataFrame(wc.split_timeline())
        timeline = pd.DataFrame({
            "Giai đoạn": timeline["phase"],
            "Từ": timeline["from"].map(_date),
            "Đến": timeline["to"].map(_date),
            "Dùng để làm gì": timeline["use"],
        })
        st.dataframe(timeline, hide_index=True, width="stretch")
    except Exception:
        st.error("Không đọc được mốc chia dữ liệu từ cấu hình bước 5.")

# ------------------------------------------------------------------------------------- chốt
st.subheader("Điều đáng nhớ nhất")
st.success("**Nguồn thông tin (dữ liệu phái sinh) quan trọng hơn kiến trúc mô hình.**")
try:
    t3 = wc.ablation_table()
    deriv = t3[t3["step"] == "3_them_phai_sinh"]
    if not deriv.empty and deriv.iloc[0]["result"] == "Pass":
        st.markdown(
            "Bảng ablation cho thấy thêm dữ liệu phái sinh là bước duy nhất cải thiện sai số một cách có ý nghĩa "
            "theo cả ba điều kiện. Đổi kiến trúc sang LightGBM hay Random Forest trên cùng bộ đặc trưng đó "
            "không vượt được BiLSTM — nên khác biệt đến từ **thông tin đầu vào**, không phải từ mạng sâu hơn."
        )
except Exception:
    pass

if wc.expert():
    with st.expander("Bảng thuật ngữ"):
        st.dataframe(pd.DataFrame(terms.glossary()), hide_index=True, width="stretch",
                     height=min(420, 36 * len(terms.TERMS)))

# ------------------------------------------------------------------------------------- bộ tệp bàn giao
if wc.expert():
    HANDOVER = ["table2.csv", "table3.csv", "table3b.csv", "table4.csv", "table5.csv",
                "calibration.json", "config.yaml", "test_predictions.csv", "sample_upload.csv"]
    with st.expander("Bộ tệp bàn giao (mục 7 của bản yêu cầu)"):
        present = [name for name in HANDOVER if (wc.REPO / "results" / name).exists()]
        st.caption("Tạo từ kết quả chính thức của từng bước bằng "
                   "`scripts/m2_6_web_demo/export_paper_files.py`; chạy lại script này sau mỗi lần chạy lại một bước.")
        st.dataframe(pd.DataFrame({"Tệp (trong results/)": present}), hide_index=True, width="stretch",
                     height=min(380, 36 * max(1, len(present))))

ui.footer()
