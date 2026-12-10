"""Thuật ngữ và tooltip một dòng (mục 9 của bản yêu cầu web demo).

`tt("long")` trả về HTML có tooltip khi rê chuột, dùng trong st.markdown(..., unsafe_allow_html=True).
`label("long")` chỉ trả về chữ. `glossary()` trả về bảng thuật ngữ cho trang "Về mô hình".
"""
from __future__ import annotations

TERMS: dict[str, tuple[str, str]] = {
    "long": ("Mua (Long)", "Đặt cược giá hợp đồng tương lai sẽ tăng."),
    "short": ("Bán (Short)", "Đặt cược giá hợp đồng tương lai sẽ giảm."),
    "flat": ("Đứng ngoài", "Không mở vị thế vì lợi nhuận kỳ vọng không đủ bù phí."),
    "f1m": ("VN30F1M", "Hợp đồng tương lai chỉ số VN30 đáo hạn gần nhất."),
    "basis": ("Basis", "Chênh lệch giữa giá VN30F1M và chỉ số VN30."),
    "bps": ("bps", "1 bps = 0,01%."),
    "fhat": ("f̂", "Lợi suất VN30F1M dự báo (bps), hiệu chỉnh từ dự báo chỉ số VN30."),
    "theta": ("θ", "Ngưỡng vào lệnh (bps): chi phí khứ hồi + đệm 0,5 bps + z lần độ lệch chuẩn phần dư."),
    "cost": ("Round-trip cost", "Tổng phí, thuế và trượt giá cho một lần mở và đóng vị thế."),
    "slippage": ("Slippage", "Chênh lệch giữa giá mong muốn và giá khớp thực tế."),
    "da": ("Đúng hướng", "Tỷ lệ nến mô hình đoán đúng chiều tăng hay giảm."),
    "sharpe": ("Sharpe ratio", "Lợi nhuận trên mỗi đơn vị rủi ro; càng cao càng tốt."),
    "mdd": ("Max drawdown", "Mức sụt giảm lớn nhất của tài khoản từ đỉnh."),
    "rule": ("Decision rule", "Mô hình chỉ được coi là tốt hơn khi qua cả 3 điều kiện kiểm định."),
    "mae": ("MAE", "Sai số tuyệt đối trung bình, tính bằng điểm chỉ số."),
    "dm": ("Diebold–Mariano", "Kiểm định hai mô hình có độ chính xác khác nhau không."),
    "z": ("z", "Hệ số nhân độ lệch chuẩn phần dư trong ngưỡng vào lệnh."),
    "pnl": ("P&L", "Lãi/lỗ sau phí, trượt giá và thuế."),
    "atc": ("ATC", "Phiên khớp lệnh định kỳ đóng cửa 14:30–14:45."),
    "expiry": ("Ngày đáo hạn", "Thứ Năm tuần thứ ba của tháng; dời sang ngày giao dịch liền trước nếu trùng lễ."),
    "lookback": ("Lookback", "Số nến quá khứ đưa vào mỗi cửa sổ dự báo."),
    "rollover": ("Rollover", "Chuyển sang hợp đồng tháng kế tiếp khi hợp đồng gần đáo hạn."),
}


def label(key: str) -> str:
    return TERMS[key][0]


def tip(key: str) -> str:
    return TERMS[key][1]


def tt(key: str) -> str:
    """Nhãn kèm tooltip (HTML), ví dụ để chèn vào câu: `... {tt('theta')} ...`."""
    text, hint = TERMS[key]
    return f'<abbr title="{hint}">{text}</abbr>'


def glossary() -> list[dict]:
    return [{"Thuật ngữ": text, "Giải thích": hint} for text, hint in TERMS.values()]
