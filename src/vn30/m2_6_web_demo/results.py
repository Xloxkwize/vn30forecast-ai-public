"""Đọc KẾT QUẢ CHÍNH THỨC đã lưu của bước 5 (không tính lại, không ghi số cứng).

Thư mục: `results/5_giao_dich_f1m/run_<fingerprint>/`, với `fingerprint` lấy từ gói mô hình đang dùng,
nên khi nhóm chạy lại (fingerprint đổi) web tự đọc đúng thư mục mới.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
EXP_DIR = REPO / "results" / "5_giao_dich_f1m"
REPORTS = REPO / "reports" / "ket_qua"

FILES = {
    "backtest": "backtest_mo_hinh_va_chuan.csv",
    "per_seed": "backtest_tung_seed.csv",
    "sensitivity": "do_nhay_chi_phi_test.csv",
    "equity": "test_tin_hieu_va_von.csv",
    "trades": "test_danh_sach_lenh.csv",
    "monthly": "test_lai_lo_theo_thang.csv",
    "forecast_metrics": "du_bao_chi_so_theo_doan.csv",
    "dm": "diebold_mariano_test.csv",
    "conclusion": "KET_LUAN.txt",
}


def run_dir(bundle: dict) -> Path:
    d = EXP_DIR / f"run_{bundle['fingerprint']}"
    if not d.exists():
        raise FileNotFoundError(
            f"Không thấy kết quả chính thức của gói mô hình ({bundle['fingerprint']}): {d}")
    return d


def strategy_name(bundle: dict) -> str:
    """Tên chiến lược trong bảng kết quả, ví dụ `BiLSTM_full_z0.0`."""
    return f"{bundle['variant']}_z{bundle['z']}"


def table(bundle: dict, key: str, **kw) -> pd.DataFrame:
    path = run_dir(bundle) / FILES[key]
    if not path.exists():
        raise FileNotFoundError(f"Không thấy {path}")
    return pd.read_csv(path, encoding="utf-8-sig", **kw)


def backtest_rows(bundle: dict) -> pd.DataFrame:
    return table(bundle, "backtest")


def test_summary(bundle: dict) -> pd.DataFrame:
    """Ba chuẩn + mô hình, dòng Test."""
    t = backtest_rows(bundle)
    return t[t["segment"] == "Test"].reset_index(drop=True)


def model_test_row(bundle: dict) -> pd.Series:
    t = test_summary(bundle)
    name = strategy_name(bundle)
    row = t[t["strategy"] == name]
    if row.empty:
        raise KeyError(f"Không thấy dòng `{name}` trong bảng Test; các chiến lược có: {list(t['strategy'])}")
    return row.iloc[0]


def best_benchmark_pnl(bundle: dict) -> float:
    t = test_summary(bundle).set_index("strategy")
    return float(max(t.loc[b, "Net_PnL_VND"] for b in ("EMA9_21", "Daily_BuyHold", "NoTrade")))


def conclusion_text(bundle: dict) -> str:
    return (run_dir(bundle) / FILES["conclusion"]).read_text(encoding="utf-8")


def ablation_markdown() -> str:
    """Nguyên văn bảng tổng hợp ablation (web không tự viết lại kết luận)."""
    return (REPORTS / "tong_hop_ablation.md").read_text(encoding="utf-8")


def figures() -> list[Path]:
    d = REPO / "reports" / "figures"
    return sorted(d.glob("*.png")) if d.exists() else []


def banner(bundle: dict) -> str:
    """Một câu trạng thái lấy từ CSV chính thức (dùng ở trang Tín hiệu)."""
    row = model_test_row(bundle)
    return (f"Trên Test 01/06–04/12/2026: chiến lược {strategy_name(bundle)} "
            f"lãi/lỗ ròng {row['Net_PnL_VND']:,.0f}đ ({row['Net_Return_pct']:+.2f}%), "
            f"{int(row['Closed_Trades'])} lệnh; chuẩn tốt nhất {best_benchmark_pnl(bundle):,.0f}đ.")
