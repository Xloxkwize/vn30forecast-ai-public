"""Truy cập dữ liệu cho Web Demo với HAI chế độ, dùng chung một giao diện hàm.

- Chế độ nhúng (mặc định): gọi thẳng các hàm payload của `service.py` trong cùng tiến trình.
- Chế độ HTTP: nếu biến môi trường `VN30_API_URL` được đặt, gọi FastAPI (`api.py`) qua urllib.

Nhờ vậy trang Streamlit không biết mình đang chạy chế độ nào; mọi payload vẫn do `service.py` tạo ra.

Endpoint HTTP của `api.py` mà client dùng (đều có tiền tố /api):
  GET  /api/health
  GET  /api/meta
  GET  /api/results
  GET  /api/signal
  GET  /api/forecast/sample?start=...&end=...
  POST /api/forecast?start=...&end=...        (multipart: spot, futures)
  GET  /api/backtest/sample?start=...&end=...[&slippage_ticks=...][&tax=true|false]
  POST /api/backtest?start=...&end=...[&slippage_ticks=...][&tax=true|false]   (multipart: spot, futures)

Tham số `start`/`end` luôn đi trên query string; file đi trong multipart.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import streamlit as st

API_PREFIX = "/api"
CACHE_TTL = 300
CACHE_ENTRIES = 8
TIMEOUT = 90


def _api_url() -> str | None:
    """Địa chỉ backend nếu có; None nghĩa là chạy nhúng."""
    url = (os.environ.get("VN30_API_URL") or "").strip().rstrip("/")
    return url or None


def mode() -> str:
    """Chế độ đang dùng: "HTTP" khi có `VN30_API_URL`, ngược lại "nhúng"."""
    return "HTTP" if _api_url() else "nhúng"


def _base() -> str:
    base = _api_url()
    if base is None:
        raise RuntimeError("Chưa đặt VN30_API_URL nên không gọi được backend.")
    return base


def _query(params: dict | None) -> str:
    clean = {k: v for k, v in (params or {}).items() if v is not None}
    return ("?" + urllib.parse.urlencode(clean)) if clean else ""


def _request(req: urllib.request.Request, path: str) -> dict:
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Backend trả lỗi {exc.code} cho {path}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Không kết nối được backend tại {_api_url()}: {exc.reason}") from exc


# ------------------------------------------------------------------------------------- HTTP
def _get(path: str, params: dict | None = None) -> dict:
    url = _base() + path + _query(params)
    return _request(urllib.request.Request(url, headers={"Accept": "application/json"}), path)


def _read_bytes(f) -> bytes:
    """Đọc file upload (UploadedFile, BytesIO, file mở...) thành bytes."""
    if hasattr(f, "getvalue"):
        data = f.getvalue()
    else:
        pos = f.tell() if hasattr(f, "tell") else None
        data = f.read()
        if pos is not None and hasattr(f, "seek"):
            f.seek(pos)
    return data.encode("utf-8") if isinstance(data, str) else bytes(data)


def _filename(f, default: str) -> str:
    name = getattr(f, "name", None)
    return Path(name).name if name else default


def _post_multipart(path: str, files: dict[str, tuple[str, bytes]], params: dict | None = None) -> dict:
    boundary = "----vn30" + uuid.uuid4().hex
    body = bytearray()
    for key, (filename, data) in files.items():
        body += (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"; "
                 f"filename=\"{filename}\"\r\nContent-Type: text/csv\r\n\r\n").encode("utf-8")
        body += data + b"\r\n"
    body += f"--{boundary}--\r\n".encode("utf-8")
    url = _base() + path + _query(params)
    req = urllib.request.Request(
        url, data=bytes(body), method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
                 "Accept": "application/json"})
    return _request(req, path)


# ------------------------------------------------------------------------------------- nhúng
def _service():
    """Import muộn để chế độ HTTP không cần torch/service trong tiến trình giao diện."""
    from vn30.m2_6_web_demo import service

    return service


def _read_upload(f, kind: str):
    from vn30.m2_6_web_demo import data_prep

    return data_prep.read_csv(f, kind)


def _upload_files(spot_filelike, fut_filelike) -> dict[str, tuple[str, bytes]]:
    return {"spot": (_filename(spot_filelike, "vn30.csv"), _read_bytes(spot_filelike)),
            "futures": (_filename(fut_filelike, "vn30f1m.csv"), _read_bytes(fut_filelike))}


# ------------------------------------------------------------------------------------- API chung
def health() -> dict:
    """Kiểm tra backend; chế độ nhúng luôn coi là khỏe."""
    if _api_url():
        return _get(f"{API_PREFIX}/health")
    return {"status": "ok", "mode": "nhúng"}


@st.cache_data(ttl=CACHE_TTL, max_entries=2, show_spinner=False)
def meta() -> dict:
    """Thông tin gói mô hình (fingerprint, đặc trưng, tham số, mốc chia, nến cuối)."""
    if _api_url():
        return _get(f"{API_PREFIX}/meta")
    return _service().meta()


@st.cache_data(ttl=CACHE_TTL, max_entries=CACHE_ENTRIES, show_spinner=False)
def results() -> dict:
    """Kết quả chính thức đã lưu (đọc CSV/PNG, không tính lại)."""
    if _api_url():
        return _get(f"{API_PREFIX}/results")
    return _service().results_payload()


@st.cache_data(ttl=CACHE_TTL, max_entries=CACHE_ENTRIES, show_spinner=False)
def forecast_sample(start: str, end: str) -> dict:
    """Dự báo trên dữ liệu mẫu trong [start, end)."""
    if _api_url():
        return _get(f"{API_PREFIX}/forecast/sample", {"start": start, "end": end})
    return _service().forecast_payload(start, end)


def forecast_upload(spot_filelike, fut_filelike, start: str | None = None,
                    end: str | None = None) -> dict:
    """Dự báo trên dữ liệu tải lên (VN30 và VN30F1M, CSV 5 phút)."""
    if _api_url():
        return _post_multipart(f"{API_PREFIX}/forecast", _upload_files(spot_filelike, fut_filelike),
                               {"start": start, "end": end})
    service = _service()
    spot = _read_upload(spot_filelike, "VN30")
    fut = _read_upload(fut_filelike, "VN30F1M")
    return service.forecast_payload_upload(spot, fut, start, end)


def backtest_sample(start: str, end: str, slippage_ticks: int | None = None,
                    tax: bool = True) -> dict:
    """Backtest trên dữ liệu mẫu trong [start, end)."""
    params = {"start": start, "end": end, "slippage_ticks": slippage_ticks, "tax": str(tax).lower()}
    if _api_url():
        return _get(f"{API_PREFIX}/backtest/sample", params)
    return _service().backtest_payload(start, end, slippage_ticks=slippage_ticks, tax=tax)


def backtest_upload(spot_filelike, fut_filelike, start: str | None = None, end: str | None = None,
                    slippage_ticks: int | None = None, tax: bool = True) -> dict:
    """Backtest trên dữ liệu tải lên."""
    params = {"start": start, "end": end, "slippage_ticks": slippage_ticks, "tax": str(tax).lower()}
    if _api_url():
        return _post_multipart(f"{API_PREFIX}/backtest", _upload_files(spot_filelike, fut_filelike), params)
    service = _service()
    spot = _read_upload(spot_filelike, "VN30")
    fut = _read_upload(fut_filelike, "VN30F1M")
    return service.backtest_payload_upload(spot, fut, start, end, slippage_ticks=slippage_ticks, tax=tax)


def latest_signal() -> dict:
    """Thẻ tín hiệu của quyết định đã hoàn tất gần nhất trong dữ liệu mẫu."""
    if _api_url():
        return _get(f"{API_PREFIX}/signal")
    return _service().latest_signal_payload()
