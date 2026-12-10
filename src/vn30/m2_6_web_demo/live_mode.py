"""Trạng thái thị trường và dữ liệu live/phát lại cho trang "Thử với dữ liệu của bạn".

Nguyên tắc:
- Không gọi API DNSE khi import; chỉ gọi khi người dùng bấm "Cập nhật từ DNSE".
- Ngoài giờ giao dịch (09:15–11:30, 13:00–14:45, thứ 2–6) hoặc khi API lỗi, web chuyển sang PHÁT LẠI một
  phiên lịch sử trong tập Test. Mọi lỗi mạng trả (False, thông báo ngắn), không raise ra giao diện.
- Ghi dữ liệu live do `m2_2_du_lieu/live.py` quản lý; file chỉ được nối thêm nến sau nến cuối, không sửa
  `data/processed/`. Nến sau 04/12/2026 nằm ngoài giai đoạn kiểm định.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data"
META_LIVE = DATA / "live" / "cap_nhat.json"

TZ = "Asia/Ho_Chi_Minh"
MORNING = (9 * 60 + 15, 11 * 60 + 30)          # 09:15–11:30
AFTERNOON = (13 * 60, 14 * 60 + 45)            # 13:00–14:45
REPLAY_N_DAYS = 5


# ------------------------------------------------------------------------------------- giờ giao dịch
def _now_vn(now=None) -> pd.Timestamp:
    """Giờ Việt Nam, KHÔNG kèm tz.

    Máy chủ Streamlit Cloud chạy UTC: dùng `pd.Timestamp.now()` trần sẽ lệch 7 giờ và app tưởng ngoài giờ
    giao dịch suốt phiên. Mọi chỗ cần "bây giờ" phải đi qua hàm này.
    """
    if now is None:
        return pd.Timestamp.now(tz=TZ).tz_localize(None)
    ts = pd.Timestamp(now)
    return ts.tz_convert(TZ).tz_localize(None) if ts.tzinfo is not None else ts


def market_open(now=None) -> bool:
    """Đang trong giờ giao dịch liên tục của VN30 (thứ 2–6, giờ Việt Nam) hay không."""
    ts = _now_vn(now)
    if ts.day_of_week >= 5:                      # thứ 7, chủ nhật
        return False
    minute = ts.hour * 60 + ts.minute
    return MORNING[0] <= minute <= MORNING[1] or AFTERNOON[0] <= minute <= AFTERNOON[1]


def _chosen_mode() -> str:
    """Nguồn người dùng chọn ở sidebar; ngoài Streamlit (test hàm thuần) coi như "live"."""
    try:
        import streamlit as st

        return str(st.session_state.get("data_mode", "live"))
    except Exception:
        return "live"


def status(now=None) -> dict:
    """{"mode": "live"|"replay", "reason": câu giải thích, "now": thời điểm hiện tại}."""
    ts = _now_vn(now)
    now_text = ts.strftime("%d/%m/%Y %H:%M")
    if ts.day_of_week >= 5:
        return {"mode": "replay", "now": now_text,
                "reason": "Hôm nay là cuối tuần — ngoài giờ giao dịch, đang phát lại một phiên trong tập Test."}
    if not market_open(ts):
        return {"mode": "replay", "now": now_text,
                "reason": "Ngoài giờ giao dịch (09:15–11:30, 13:00–14:45) — đang phát lại một phiên trong tập Test."}
    if _chosen_mode() != "live":
        return {"mode": "replay", "now": now_text,
                "reason": "Bạn đang chọn nguồn Phát lại — dùng nến lịch sử trong tập Test, không cần mạng."}
    return {"mode": "live", "now": now_text,
            "reason": "Trong giờ giao dịch — có thể lấy nến mới từ DNSE (làm mới mỗi 5 phút)."}


# ------------------------------------------------------------------------------------- gọi DNSE
def _short(exc: BaseException, limit: int = 200) -> str:
    text = " ".join(str(exc).split())
    return text[:limit] + ("…" if len(text) > limit else "")


def fetch_live(days: int = 5) -> tuple[bool, str]:
    """Cập nhật data/live từ DNSE; trả (thành công, thông báo ngắn). Không raise."""
    try:
        from vn30.m2_2_du_lieu.live import update_live

        info = update_live(DATA, now=_now_vn(), overlap_days=int(days))
        added = sum(int(v["nen_moi_lan_nay"]) for v in info.get("chuoi", {}).values())
        return True, (f"Đã cập nhật lúc {info.get('cap_nhat_luc', '—')}; thêm {added} nến mới. "
                      f"Nến sau 04/12/2026 là dữ liệu mới, ngoài giai đoạn kiểm định.")
    except Exception as exc:  # mạng, API đổi định dạng, file live lệch... đều thành một câu
        return False, f"Không cập nhật được dữ liệu DNSE: {_short(exc)}"


# ------------------------------------------------------------------------------------- phát lại
@lru_cache(maxsize=1)
def _test_days() -> tuple[str, ...]:
    """Các ngày giao dịch của tập Test (01/06–04/12/2026) trong dữ liệu mẫu."""
    from vn30.m2_6_web_demo import data_prep, service

    split = service.meta()["split"]
    spot, _ = data_prep.load_builtin()
    dates = pd.to_datetime(spot["Date"], errors="coerce")
    mask = (dates >= pd.Timestamp(split["strategy_end"])) & (dates < pd.Timestamp(split["test_end"]))
    days = dates[mask].dt.normalize().drop_duplicates()
    return tuple(d.strftime("%Y-%m-%d") for d in days)


def replay_days() -> list[str]:
    """Vài ngày gần nhất của tập Test, cũ → mới, để chọn phiên phát lại."""
    return list(_test_days())[-REPLAY_N_DAYS:]


@lru_cache(maxsize=8)
def _replay_payload(day_iso: str) -> dict:
    from vn30.m2_6_web_demo import data_prep, service, upload

    d0 = pd.Timestamp(day_iso).normalize()
    d1 = d0 + pd.Timedelta(days=1)
    spot, fut = data_prep.load_builtin()
    s = spot[(pd.to_datetime(spot["Date"]) >= d0) & (pd.to_datetime(spot["Date"]) < d1)]
    f = fut[(pd.to_datetime(fut["Date"]) >= d0) & (pd.to_datetime(fut["Date"]) < d1)]
    if s.empty:
        raise ValueError(f"Không có nến nào cho ngày {d0:%d/%m/%Y} trong dữ liệu mẫu.")
    payload = service.forecast_payload_upload(s, f, start=d0, end=d1)
    payload["day"] = d0.strftime("%Y-%m-%d")
    return upload.attach_signals(payload)


def replay_day(day) -> dict:
    """Dự báo một phiên lịch sử trong data/processed (dùng chung dữ liệu mẫu của web)."""
    return _replay_payload(pd.Timestamp(day).strftime("%Y-%m-%d"))


def last_update() -> dict:
    """Thông tin lần cập nhật live gần nhất; {} nếu chưa có."""
    try:
        import json

        return json.loads(META_LIVE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def last_bar_ts() -> pd.Timestamp | None:
    """Timestamp nến cuối trong `data/live/`; None nếu chưa có tệp."""
    path = DATA / "live" / "VN30_Spot_5m_live.csv"
    try:
        df = pd.read_csv(path, usecols=["Date"])
        return pd.Timestamp(df["Date"].iloc[-1])
    except Exception:
        return None


def last_bar() -> str | None:
    """Thời điểm nến cuối trong `data/live/` (chuỗi dd/mm/yyyy HH:MM), None nếu chưa có tệp."""
    path = DATA / "live" / "VN30_Spot_5m_live.csv"
    try:
        df = pd.read_csv(path, usecols=["Date"])
        return pd.Timestamp(df["Date"].iloc[-1]).strftime("%d/%m/%Y %H:%M")
    except Exception:
        return None
