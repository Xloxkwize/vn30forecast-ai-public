"""API FastAPI của Web Demo: chỉ nhận tham số rồi gọi lớp dịch vụ `service.py`.

Mọi phép tính (nạp gói mô hình, dựng đặc trưng, dự báo, tín hiệu, backtest) nằm ở `service.py`
để giao diện nhúng và giao diện HTTP dùng chung đúng một đường tính.

Chạy thử: ``uvicorn vn30.m2_6_web_demo.api:app``. Test dùng ``create_app()`` với TestClient.
"""
from __future__ import annotations

from fastapi import FastAPI, File, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.routing import APIRouter
import pandas as pd

from vn30.m2_6_web_demo import data_prep, service
from vn30.m2_6_web_demo.results import run_dir as _results_run_dir

router = APIRouter(prefix="/api")


# ------------------------------------------------------------------------------------- tiện ích
def _pick(*values):
    """Giá trị đầu tiên khác None/rỗng, để nhận cả `start`/`end` lẫn bí danh `from`/`to`."""
    for v in values:
        if v is not None and v != "":
            return v
    return None


def _sample_range(meta: dict) -> tuple[str, str]:
    """Phiên cuối của dữ liệu mẫu: từ 0h của nến cuối đến 0h hôm sau."""
    start = pd.Timestamp(meta["data_last_bar"]).normalize()
    return start.isoformat(sep=" "), (start + pd.Timedelta(days=1)).isoformat(sep=" ")


def _test_range(meta: dict) -> tuple[str, str]:
    """Cửa sổ đánh giá chính thức (Test mới) của gói mô hình."""
    split = meta["split"]
    return split["strategy_end"], split["test_end"]


def _run_dir_relative():
    """Đường dẫn thư mục kết quả chính thức so với gốc repo (None nếu chưa có)."""
    try:
        return str(_results_run_dir(service.bundle()))[len(str(service.REPO)) + 1:]
    except FileNotFoundError:
        return None


# ------------------------------------------------------------------------------------- endpoint
@router.get("/health")
def health():
    m = service.meta()
    return {"status": "ok", "fingerprint": m["fingerprint"], "variant": m["variant"],
            "n_features": len(m["features"]), "cross_day_window": m["cross_day_window"],
            "data_last_bar": m["data_last_bar"], "run_dir": _run_dir_relative()}


@router.get("/meta")
def meta():
    return service.meta()


@router.get("/results")
def results():
    return service.results_payload()


@router.get("/signal")
def signal():
    return service.latest_signal_payload()


@router.get("/forecast/sample")
def forecast_sample(start: str | None = Query(None), end: str | None = Query(None),
                    frm: str | None = Query(None, alias="from"), to: str | None = Query(None, alias="to")):
    start, end = _pick(start, frm), _pick(end, to)
    if start is None and end is None:
        start, end = _sample_range(service.meta())
    return service.forecast_payload(start, end)


@router.post("/forecast")
def forecast_upload(spot: UploadFile = File(...), futures: UploadFile = File(...),
                    start: str | None = Query(None), end: str | None = Query(None),
                    frm: str | None = Query(None, alias="from"), to: str | None = Query(None, alias="to")):
    start, end = _pick(start, frm), _pick(end, to)
    spot_df = data_prep.read_csv(spot.file, "VN30")
    fut_df = data_prep.read_csv(futures.file, "VN30F1M")
    return service.forecast_payload_upload(spot_df, fut_df, start, end)


@router.post("/backtest")
def backtest(spot: UploadFile | None = File(None), futures: UploadFile | None = File(None),
             start: str | None = Query(None), end: str | None = Query(None),
             frm: str | None = Query(None, alias="from"), to: str | None = Query(None, alias="to"),
             slippage_ticks: int | None = Query(None), tax: bool = Query(True),
             source: str = Query("sample")):
    start, end = _pick(start, frm), _pick(end, to)
    if spot is not None and futures is not None:
        spot_df = data_prep.read_csv(spot.file, "VN30")
        fut_df = data_prep.read_csv(futures.file, "VN30F1M")
        return service.backtest_payload_upload(spot_df, fut_df, start, end, slippage_ticks, tax)
    if spot is not None or futures is not None:
        return JSONResponse(status_code=422, content={"detail": "Cần tải lên cả hai file VN30 và VN30F1M."})
    if start is None and end is None:
        start, end = _test_range(service.meta())
    return service.backtest_payload(start, end, slippage_ticks, tax)


# ------------------------------------------------------------------------------------- ứng dụng
@router.get("/backtest/sample")
def backtest_sample(start: str | None = Query(None), end: str | None = Query(None),
                    frm: str | None = Query(None, alias="from"), to: str | None = Query(None, alias="to"),
                    slippage_ticks: int | None = Query(None), tax: bool = Query(True)):
    """Backtest trên dữ liệu mẫu (GET, đối xứng với /forecast/sample)."""
    start, end = _pick(start, frm), _pick(end, to)
    if start is None and end is None:
        start, end = _test_range(service.meta())
    return service.backtest_payload(start, end, slippage_ticks, tax)


def _value_error_handler(request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def _file_error_handler(request, exc: FileNotFoundError):
    return JSONResponse(status_code=500, content={"detail": str(exc)})


def create_app() -> FastAPI:
    app = FastAPI(title="VN30Forecast AI – API", version="1.0.0")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.add_exception_handler(ValueError, _value_error_handler)
    app.add_exception_handler(FileNotFoundError, _file_error_handler)
    app.include_router(router)
    return app


app = create_app()
