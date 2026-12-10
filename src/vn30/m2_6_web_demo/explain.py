"""Sinh câu "Vì sao?" bằng luật đơn giản (không dùng LLM).

Mỗi câu chỉ nêu một dấu hiệu đọc được từ nến vừa đóng, và mọi con số trong câu đều lấy từ
tham số truyền vào — không tự tính thêm, không bịa số:

- tín hiệu hiện tại (Mua / Bán / Đứng ngoài) và vì sao;
- lợi suất VN30F1M của nến vừa đóng, khi |lợi suất| >= 0,1%;
- basis VN30F1M so với VN30 (điểm);
- ngày đáo hạn hợp đồng.

Trả về 2–3 câu, câu ngắn, đúng thứ tự ưu tiên của bản yêu cầu.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta

MIN_MOVE_PCT = 0.1  # chỉ nhắc lợi suất nến trước khi đủ lớn để đáng nói
MAX_REASONS = 3


def _num(value, digits: int = 2) -> str:
    """Số kiểu Việt Nam (dấu phẩy thập phân), dùng chung quy ước với `ui.fmt_num`."""
    return f"{float(value):,.{digits}f}".replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def is_expiry_day(when) -> bool:
    """Ngày đáo hạn VN30F1M: thứ Năm tuần thứ ba của tháng (không xét dời vì nghỉ lễ)."""
    if when is None:
        return False
    if isinstance(when, datetime):
        d = when.date()
    elif isinstance(when, date):
        d = when
    else:
        try:
            d = datetime.fromisoformat(str(when)).date()
        except ValueError:
            return False
    first = date(d.year, d.month, 1)
    offset = (3 - first.weekday()) % 7          # 3 = thứ Năm
    return d == first + timedelta(days=offset + 14)


def reasons(last_bar: dict, signal: dict, basis_points: float, is_expiry: bool) -> list[str]:
    """2–3 câu giải thích tín hiệu, ghép từ dữ liệu thật của nến vừa đóng."""
    bar = last_bar or {}
    sig = signal or {}
    code = int(sig.get("signal", 0) or 0)
    out: list[str] = []

    # 1) Vì sao có/không có tín hiệu (luôn là câu đầu).
    if code == 0:
        out.append("Biến động dự kiến quá nhỏ, chưa đủ bù phí mua bán.")
    elif code > 0:
        f, th = sig.get("f_hat_bps"), sig.get("threshold_bps")
        if _finite(f) and _finite(th):
            out.append(f"Dự báo tăng {_num(f)} bps, vượt ngưỡng {_num(th)} bps nên mở vị thế Mua.")
        else:
            out.append("Dự báo vượt ngưỡng chi phí nên mở vị thế Mua.")
    else:
        f, th = sig.get("f_hat_bps"), sig.get("threshold_bps")
        if _finite(f) and _finite(th):
            out.append(f"Dự báo giảm {_num(abs(float(f)))} bps, vượt ngưỡng {_num(th)} bps nên mở vị thế Bán.")
        else:
            out.append("Dự báo vượt ngưỡng chi phí nên mở vị thế Bán.")

    # 2) Lợi suất của nến VN30F1M vừa đóng.
    ret = bar.get("ret_pct")
    if _finite(ret) and abs(float(ret)) >= MIN_MOVE_PCT:
        chieu = "tăng" if float(ret) > 0 else "giảm"
        out.append(f"VN30F1M vừa {chieu} {_num(abs(float(ret)))}% trong nến trước.")

    # 3) Basis dương/âm, kèm số điểm.
    if _finite(basis_points) and float(basis_points) != 0:
        kind = "dương" if float(basis_points) > 0 else "âm"
        so_sanh = "cao" if float(basis_points) > 0 else "thấp"
        out.append(f"Basis {kind} {_num(abs(float(basis_points)))} điểm: hợp đồng đang {so_sanh} hơn chỉ số VN30.")

    # 4) Ngày đáo hạn.
    if is_expiry:
        out.append("Hôm nay là ngày đáo hạn hợp đồng VN30F1M.")

    # Đủ 2 câu: nếu chưa, thêm một câu dự phòng vẫn lấy số từ tham số.
    close = bar.get("close")
    if len(out) < 2 and _finite(close):
        out.append(f"Giá VN30F1M nến vừa đóng: {_num(close, 1)} điểm.")
    if len(out) < 2:
        out.append("Chưa thấy thêm dấu hiệu nào khác trong nến vừa đóng.")

    return out[:MAX_REASONS]
