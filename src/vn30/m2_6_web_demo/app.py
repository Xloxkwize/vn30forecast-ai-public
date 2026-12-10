"""Điểm vào Streamlit: cấu hình trang và điều hướng 5 trang của bản yêu cầu.

Chỉ thêm trang khi tệp tồn tại, để app không vỡ trong lúc các trang còn đang được viết.
Chạy từ thư mục gốc repo: streamlit run src/vn30/m2_6_web_demo/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # .../src

import streamlit as st

st.set_page_config(page_title="VN30Forecast AI", layout="wide",
                   initial_sidebar_state="expanded")

PAGES = Path(__file__).resolve().parent / "pages"

# (tệp, tiêu đề) — đúng 5 trang của bản yêu cầu, không còn trang cũ.
LAYOUT = [
    ("0_hom_nay.py", "Hôm nay"),
    ("1_bieu_do.py", "Biểu đồ và lịch sử tín hiệu"),
    ("2_hieu_qua.py", "Hiệu quả chiến lược"),
    ("3_ve_mo_hinh.py", "Về mô hình"),
    ("4_thu_du_lieu.py", "Thử với dữ liệu của bạn"),
]

nav = []
for name, title in LAYOUT:
    path = PAGES / name
    if not path.exists():
        st.error(f"Thiếu trang {name} — bản cài đặt chưa đầy đủ.")
        st.stop()
    nav.append(st.Page(str(path), title=title, default=(title == "Hôm nay")))

if not nav:
    st.error("Chưa có trang nào trong thư mục pages/.")
    st.stop()

st.navigation(nav, position="sidebar").run()
