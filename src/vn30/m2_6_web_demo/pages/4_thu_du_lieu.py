"""Trang "Thử với dữ liệu của bạn": tải CSV theo một schema, kiểm tra, dự báo + tín hiệu, tải kết quả.

Dữ liệu người dùng chỉ nằm trong bộ nhớ của phiên làm việc; trang không ghi file lên đĩa và không lưu
kết quả. Khối "Dữ liệu trực tiếp" dùng DNSE trong giờ giao dịch, ngoài giờ tự phát lại một phiên tập Test.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # .../src

import pandas as pd
import streamlit as st

from vn30.m2_6_web_demo import client, live_mode, terms, ui, upload, web_common

ui.sidebar()

COLORS = {"MUA": "#1a7f37", "BÁN": "#d1242f", "GIỮ VỊ THẾ": "#6e7781"}


def _short(exc: BaseException, limit: int = 220) -> str:
    text = " ".join(str(exc).split())
    return text[:limit] + ("…" if len(text) > limit else "")


def _meta() -> dict:
    try:
        return client.meta()
    except Exception:
        return {}


def _new_data_note(bars: pd.DataFrame, meta: dict) -> None:
    """Nến sau mốc Test là dữ liệu mới, nằm ngoài giai đoạn kiểm định (data/live/README.md)."""
    if bars.empty or not meta.get("split"):
        return
    cut = pd.Timestamp(meta["split"]["test_end"])
    last = pd.to_datetime(bars["Date"]).max()
    if pd.notna(last) and last >= cut:
        st.warning(f"Dữ liệu mới, ngoài giai đoạn kiểm định: file có nến từ {cut - pd.Timedelta(days=1):%d/%m/%Y} "
                   f"trở đi. Dự báo trên các nến này chỉ để hiển thị; độ tin cậy của mô hình vẫn là kết quả "
                   f"Test 01/06–04/12/2026.")


def _signal_box(sig: dict) -> None:
    direction = str(sig.get("direction", "GIỮ VỊ THẾ"))
    color = COLORS.get(direction, "#6e7781")
    st.markdown(
        f"""
        <div style="border-left: 8px solid {color}; padding: 0.6rem 1rem; margin: 0.4rem 0 1rem 0;
                    background: rgba(127,127,127,0.08); border-radius: 6px;">
          <div style="font-size: 0.85rem; letter-spacing: 0.08em; color: #6e7781;">TÍN HIỆU NẾN CUỐI FILE</div>
          <div style="font-size: 2rem; font-weight: 700; color: {color};">{direction}</div>
          <div>f̂ = <b>{ui.fmt_num(sig.get("f_hat_bps"))} bps</b> · ngưỡng = <b>{ui.fmt_num(sig.get("threshold_bps"))} bps</b></div>
          <div>Giá tham chiếu: <b>{ui.fmt_num(sig.get("ref_price"))}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Tín hiệu tính theo đúng luật của bước 5: vượt ngưỡng chi phí khứ hồi + đệm + z lần độ lệch chuẩn "
               "phần dư mới vào lệnh; đây là chỉ báo tham khảo, không phải khuyến nghị đầu tư.")


def _forecast_table(fc: pd.DataFrame) -> None:
    d = fc[["Date", "pred_close", "actual_close"]].copy()
    d["Sai số"] = d["pred_close"] - d["actual_close"]
    if len(d) > 500:
        st.caption("Bảng hiện 500 nến gần nhất; file CSV tải về có đủ mọi nến.")
        d = d.tail(500)
    show = pd.DataFrame({
        "Thời điểm": d["Date"],
        "Giá dự báo": d["pred_close"].map(ui.fmt_num),
        "Giá thực": d["actual_close"].map(ui.fmt_num),
        "Sai số (điểm)": d["Sai số"].map(ui.fmt_num),
    })
    st.dataframe(show, hide_index=True, width="stretch")


def _render_results(payload: dict, meta: dict, *, detailed: bool, key: str, download: bool = True) -> None:
    bars = pd.DataFrame(payload.get("bars") or [])
    fc = pd.DataFrame(payload.get("forecast") or [])
    if bars.empty:
        st.warning("Không có nến nào trong khoảng đã chọn.")
        return

    _new_data_note(bars, meta)
    segments = payload.get("segment_counts", {})
    if "Train" in segments:
        st.warning("Khoảng này nằm trong tập Train — kết quả **trong mẫu** (in-sample), chỉ để kiểm tra kỹ thuật.")
    if segments:
        st.caption("Đoạn dữ liệu: " + " · ".join(f"{k}: {v} nến" for k, v in segments.items()))

    fig, note = ui.price_chart(bars, fc)
    if note:
        st.caption(note)
    st.plotly_chart(fig, width="stretch")
    st.caption("Mỗi ngày hai phiên: sáng 09:15–11:30, chiều 13:00–14:45; vạch chấm là ranh giới phiên.")

    if payload.get("signal"):
        _signal_box(payload["signal"])

    metrics = payload.get("metrics", {}).get("model", {})
    mae, da, n = metrics.get("MAE"), metrics.get("DA"), metrics.get("n_candles", len(fc))
    if detailed:
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE trên file", ui.fmt_num(mae))
        c2.metric("Đúng hướng", ui.fmt_pct(da))
        c3.metric("Số nến dự báo", f"{n}")
        st.markdown(f"MAE là {terms.tt('mae')}; đúng hướng là {terms.tt('da')}. Chỉ số tính trên chính các nến "
                    "trong file này, không phải kết quả Test chính thức của đề tài.", unsafe_allow_html=True)
        if not fc.empty:
            _forecast_table(fc)
        counts = payload.get("signal_counts") or {}
        if counts:
            st.caption("Số nến theo tín hiệu: " + " · ".join(f"{k}: {v}" for k, v in counts.items()))
    elif mae is not None:
        st.markdown(f"Trên **{n} nến** bạn gửi, mô hình dự báo lệch giá thực trung bình **{ui.fmt_num(mae)} điểm** "
                    f"và đúng chiều ở **{ui.fmt_pct(da)}** số nến có biến động. Chuyển sang chế độ **Chuyên gia** "
                    "ở khung bên trái để xem bảng sai số từng nến.")

    if download:
        try:
            st.download_button("Tải kết quả CSV", upload.result_csv_bytes(payload),
                               file_name=f"vn30_du_bao_{key}.csv", mime="text/csv")
        except Exception as exc:
            st.caption(f"Chưa tạo được file kết quả: {_short(exc)}")


# ------------------------------------------------------------------------------------- đầu trang
st.title("Thử với dữ liệu của bạn")
st.caption("Tải một file CSV 5 phút theo đúng schema bên dưới; máy chạy dự báo và tín hiệu cho toàn bộ file.")
st.info("Dữ liệu của bạn chỉ nằm trong phiên làm việc này, không lưu lại.")

meta = _meta()

with st.expander("Schema CSV cần dùng (một file, đúng thứ tự cột)", expanded=False):
    st.code(f"{upload.SAMPLE_COLUMNS}\n{upload.SAMPLE_ROW}", language="text")
    st.markdown(
        "- `timestamp`: giờ Việt Nam, thời điểm **bắt đầu** nến 5 phút, dạng `YYYY-MM-DD HH:MM:SS`.  \n"
        "- `vn30_*`: chỉ số VN30 (Open/High/Low/Close/Volume); `f1m_*`: hợp đồng VN30F1M.  \n"
        "- `is_expiry_day`: 0 hoặc 1, **chỉ để đối chiếu**. Đặc trưng `futures.is_expiry_day` của mô hình do code "
        "tính theo lịch (thứ Năm tuần thứ ba), không lấy từ cột này.  \n"
        "- Cần tối thiểu 100 nến để đủ warm-up cho SMA50/Ichimoku và cửa sổ 24 nến. Khoảng nghỉ lễ dài không phải lỗi."
    )

st.markdown("Hai nút hỗ trợ: **Tải file mẫu** (CSV 300 nến cuối của dữ liệu mẫu) và **Dùng dữ liệu mẫu** "
            "(chạy ngay, không cần tải lên).")

col1, col2 = st.columns([2, 1])
with col1:
    uploaded = st.file_uploader("Chọn file CSV", type=["csv"], key="upload_csv")
with col2:
    try:
        sample_bytes = upload.sample_csv_bytes()
        st.download_button("Tải file mẫu", sample_bytes, file_name="vn30_du_lieu_mau.csv", mime="text/csv")
    except Exception as exc:
        st.caption(f"Không tạo được file mẫu: {_short(exc)}")
    if st.button("Dùng dữ liệu mẫu", use_container_width=True):
        st.session_state["use_sample"] = True

# ------------------------------------------------------------------------------------- nạp & kiểm tra
df, errors, source = None, [], None
if uploaded is not None:
    df, errors = upload.read_upload(uploaded)
    source = getattr(uploaded, "name", "file tải lên")
elif st.session_state.get("use_sample"):
    try:
        df = upload.sample_dataframe()
        errors = upload.validate(df)
        source = "dữ liệu mẫu"
    except Exception as exc:
        st.error(f"Không tạo được dữ liệu mẫu: {_short(exc)}")

payload = None
if df is not None:
    st.caption(f"Nguồn: **{source}** · {len(df)} nến · {len(df.columns)} cột")
    warnings = [e for e in errors if upload.is_warning(e)]
    problems = upload.blocking(errors)
    for w in warnings:
        st.warning(w)
    if problems:
        st.error(f"File có {len(problems)} lỗi cần sửa trước khi chạy dự báo:")
        for item in problems:
            st.markdown(f"- {item}")
        st.stop()

    with st.spinner("Đang chạy dự báo trên file của bạn..."):
        try:
            payload = upload.run(df)
        except Exception as exc:
            st.error(f"Không chạy được dự báo trên file này: {_short(exc)}")
            st.stop()

    st.subheader("Kết quả trên dữ liệu của bạn")
    _render_results(payload, meta, detailed=web_common.expert(), key="upload")

# ------------------------------------------------------------------------------------- dữ liệu trực tiếp
st.divider()
st.subheader("Dữ liệu trực tiếp")
try:
    state = live_mode.status()
except Exception as exc:
    state = {"mode": "replay", "reason": f"Không đọc được trạng thái thị trường: {_short(exc)}", "now": "—"}
st.caption(f"Trạng thái lúc {state['now']}: {state['reason']}")

live_failed = st.session_state.get("live_failed")
if state["mode"] == "live" and not live_failed:
    if st.button("Cập nhật từ DNSE"):
        with st.spinner("Đang lấy nến mới từ DNSE..."):
            ok, message = live_mode.fetch_live()
        if ok:
            st.session_state.pop("live_failed", None)
            st.success(message)
        else:
            st.session_state["live_failed"] = message
            st.rerun()

    info = live_mode.last_update()
    if info.get("chuoi"):
        lines = [f"- **{sym}**: nến cuối {v.get('nen_cuoi', '—')} (thêm {v.get('nen_moi_lan_nay', 0)} nến lần này)"
                 for sym, v in info["chuoi"].items()]
        st.caption(f"Lần cập nhật gần nhất: {info.get('cap_nhat_luc', '—')}")
        st.markdown("\n".join(lines))
else:
    if live_failed:
        st.error(live_failed)
        st.caption("Tạm chuyển sang phát lại dữ liệu lịch sử trong tập Test.")
    st.info("Ngoài giờ — đang phát lại.")
    days = live_mode.replay_days()
    if not days:
        st.warning("Không đọc được danh sách phiên phát lại.")
    else:
        day = st.selectbox("Chọn phiên phát lại (tập Test)", days, index=len(days) - 1,
                           format_func=lambda s: pd.Timestamp(s).strftime("%d/%m/%Y"))
        st.caption("Chế độ phát lại: dữ liệu lịch sử trong tập Test.")
        with st.spinner("Đang dựng lại phiên đã chọn..."):
            try:
                replay = live_mode.replay_day(day)
            except Exception as exc:
                st.error(f"Không dựng được phiên phát lại: {_short(exc)}")
                replay = None
        if replay:
            _render_results(replay, meta, detailed=web_common.expert(), key=f"replay_{day}")

ui.footer()
