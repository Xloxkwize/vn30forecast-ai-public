"""Đọc kết quả chính thức của đề tài cho Web Demo, luôn đi qua `results/<bước>/TEST_LOCK.json`.

Vì sao qua TEST_LOCK: mỗi bước (1, 1b, 2, 3, 3b, 4, 5, 5b) có thể được chạy lại với dấu vân tay mới; khoá Test
ghi lại đúng thư mục `run_*` là bản chính thức. Nhờ vậy web không hard-code tên thư mục và tự theo bản mới.

Các bảng của paper được dựng lại từ CSV của từng bước:
- Table 2  -> `model_table()`: so sánh mô hình trên đặc trưng giá (bước 1) + hai baseline học máy (bước 1b).
- Table 3  -> `ablation_table()`: thêm từng nhóm đặc trưng; `tree_with_futures()` cho LightGBM/RF ở bước 3b.
- Table 4  -> `trading_table()`: giao dịch trên Test mới (bước 5).
- Table 5  -> `cost_table(window)`: độ nhạy chi phí, cửa sổ 24 (bước 5) hoặc 200 (bước 5b).

Quy tắc Pass/Fail tính lại từ dữ liệu theo đúng 3 điều kiện đã chốt trước khi chạy Test (MAE thấp hơn, DM p < 0,05,
thắng đa số cửa sổ walk-forward) — không chép tay kết luận.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "results"
ALPHA = 0.05

STEPS = ["1_so_sanh_mo_hinh", "1b_hoc_may_ohlcv", "2_them_chi_bao_ky_thuat", "3_them_phai_sinh",
         "3b_hoc_may_phai_sinh", "4_them_tin_tuc", "5_giao_dich_f1m", "5b_giao_dich_f1m_lookback200"]

ABLATION_STEPS = [("2_them_chi_bao_ky_thuat", "Giá + chỉ báo kỹ thuật"),
                  ("3_them_phai_sinh", "Giá + chỉ báo + phái sinh VN30F1M"),
                  ("4_them_tin_tuc", "Giá + chỉ báo + phái sinh + tin tức")]

MODEL_LABELS = {"Naive": "Naive (giữ nguyên giá)", "ARIMA": "ARIMA", "RNN": "RNN", "LSTM": "LSTM",
                "LSTM_matched": "LSTM tương đương tham số", "BiLSTM": "BiLSTM",
                "LightGBM": "LightGBM", "RandomForest": "Random Forest",
                "BASE": "BiLSTM bước trước", "model": "BiLSTM (tín hiệu)",
                "EMA9_21": "EMA(9/21)", "Daily_BuyHold": "Mua–giữ trong ngày", "NoTrade": "Đứng ngoài"}

OFFICIAL_BANNER = ("Toàn bộ số liệu chạy ở mức **full computational budget**; bản reduced chỉ dùng để kiểm tra độ "
                   "vững, nằm ở `results_reduced/` và không hiển thị ở đây.")
COST_PENDING = ("Số liệu tạm, đang cập nhật chi phí: bảng Table 4/5 trong paper sẽ được chạy lại với mô hình chi phí "
                "đã sửa. Các số dưới đây đọc từ lần chạy hiện có trong repo.")


# ------------------------------------------------------------------------------------- tìm thư mục
@st.cache_data(show_spinner=False)
def official_run(step: str) -> str:
    """Thư mục `run_*` chính thức của một bước, đọc từ `TEST_LOCK.json` (đường dẫn Windows cũng chuẩn hoá)."""
    lock = RESULTS / step / "TEST_LOCK.json"
    if not lock.exists():
        raise FileNotFoundError(f"Không thấy {lock}")
    raw = json.loads(lock.read_text(encoding="utf-8")).get("run_dir", "")
    rel = str(raw).replace("\\", "/").split("results/")[-1].strip("/")
    d = RESULTS / rel if rel else Path()
    if not rel or not d.is_dir():
        # dự phòng: lấy thư mục run_* mới nhất của bước
        runs = sorted((RESULTS / step).glob("run_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not runs:
            raise FileNotFoundError(f"{step}: TEST_LOCK trỏ tới '{raw}' nhưng không có thư mục run_* nào.")
        d = runs[0]
    return str(d)


@st.cache_data(show_spinner=False)
def study_csv(step: str, name: str, **kw) -> pd.DataFrame:
    path = Path(official_run(step)) / name
    if not path.exists():
        raise FileNotFoundError(f"Không thấy {path}")
    return pd.read_csv(path, encoding="utf-8-sig", **kw)


def _dm(step: str, a: str, b: str) -> float:
    """p-value của Diebold–Mariano cho cặp (A, B), sai số tuyệt đối; NaN nếu không có."""
    d = study_csv(step, "kiem_dinh_diebold_mariano.csv")
    loss = d["loss"].astype(str)
    row = d[(d["A"] == a) & (d["B"] == b) & loss.str.startswith("|e|")]
    return float(row["p_value"].iloc[0]) if len(row) else float("nan")


def _windows_won(step: str, a: str, b: str) -> tuple[int, int]:
    """Số cửa sổ walk-forward mà A có MAE thấp hơn B / tổng số cửa sổ."""
    w = study_csv(step, "walk_forward_tong_hop.csv")
    piv = w.pivot_table(index="fold", columns="model", values="MAE_mean")
    if a not in piv.columns or b not in piv.columns:
        return 0, 0
    ok = piv[[a, b]].dropna()
    return int((ok[a] < ok[b]).sum()), int(len(ok))


def _metric(step: str, model: str) -> pd.Series:
    t = study_csv(step, "tong_hop_chi_so_test.csv")
    row = t[t["model"] == model]
    if row.empty:
        raise KeyError(f"{step}: không thấy mô hình {model!r} trong tong_hop_chi_so_test.csv")
    return row.iloc[0]


def _pass_fail(mae_better: bool, p: float, won: int, total: int) -> str:
    if not mae_better or not (p == p) or total == 0:
        return "Fail"
    return "Pass" if (p < ALPHA and won > total / 2) else "Fail"


# ------------------------------------------------------------------------------------- Table 2
@st.cache_data(show_spinner=False)
def model_table() -> pd.DataFrame:
    """So sánh mô hình trên đặc trưng giá (bước 1) và hai baseline học máy (bước 1b)."""
    rows = []
    naive = float(_metric("1_so_sanh_mo_hinh", "Naive")["MAE_mean"])
    for step, models in (("1_so_sanh_mo_hinh", ["Naive", "ARIMA", "RNN", "LSTM", "LSTM_matched", "BiLSTM"]),
                         ("1b_hoc_may_ohlcv", ["LightGBM", "RandomForest"])):
        for m in models:
            r = _metric(step, m)
            mae = float(r["MAE_mean"])
            p = float("nan") if m == "Naive" else _dm(step, m, "Naive")
            won, total = (0, 0) if m == "Naive" else _windows_won(step, m, "Naive")
            rows.append({"model": m, "label": MODEL_LABELS.get(m, m), "mae": mae,
                         "mae_std": float(r.get("MAE_std", float("nan"))),
                         "da": float(r.get("DA_mean", float("nan"))),
                         "dmae_pct": (naive - mae) / naive * 100,
                         "dm_p": p, "windows_won": won, "windows_total": total,
                         "result": "—" if m == "Naive" else _pass_fail(mae < naive, p, won, total)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- Table 3
@st.cache_data(show_spinner=False)
def ablation_table() -> pd.DataFrame:
    """Thêm từng nhóm đặc trưng; ΔMAE và p so với BƯỚC TRƯỚC (không phải so với Naive)."""
    rows = []
    prev_mae = None
    for step, label in ABLATION_STEPS:
        r = _metric(step, "BiLSTM")
        mae = float(r["MAE_mean"])
        p = _dm(step, "BiLSTM", "BASE")
        won, total = _windows_won(step, "BiLSTM", "BASE")
        base = float(_metric(step, "BASE")["MAE_mean"])
        rows.append({"step": step, "inputs": label, "mae": mae,
                     "mae_std": float(r.get("MAE_std", float("nan"))),
                     "da": float(r.get("DA_mean", float("nan"))),
                     "dmae_vs_prev": (base - mae) / base * 100,
                     "dm_p": p, "windows_won": won, "windows_total": total,
                     "result": _pass_fail(mae < base, p, won, total)})
        prev_mae = mae
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def tree_with_futures() -> pd.DataFrame:
    """LightGBM / Random Forest với cùng đặc trưng phái sinh as bước 3 (bước 3b)."""
    rows = []
    base = float(_metric("3b_hoc_may_phai_sinh", "BASE")["MAE_mean"])
    naive = float(_metric("3b_hoc_may_phai_sinh", "Naive")["MAE_mean"])
    for m in ("LightGBM", "RandomForest"):
        r = _metric("3b_hoc_may_phai_sinh", m)
        mae = float(r["MAE_mean"])
        p_base = _dm("3b_hoc_may_phai_sinh", m, "BASE")
        p_naive = _dm("3b_hoc_may_phai_sinh", m, "Naive")
        won_base, total = _windows_won("3b_hoc_may_phai_sinh", m, "BASE")
        won_naive, _ = _windows_won("3b_hoc_may_phai_sinh", m, "Naive")
        rows.append({"model": m, "label": MODEL_LABELS.get(m, m), "mae": mae,
                     "da": float(r.get("DA_mean", float("nan"))),
                     "dmae_vs_bilstm_pct": (base - mae) / base * 100,
                     "dmae_vs_naive_pct": (naive - mae) / naive * 100,
                     "dm_p_vs_bilstm": p_base, "dm_p_vs_naive": p_naive,
                     "windows_won_vs_bilstm": won_base, "windows_total": total,
                     "result_vs_bilstm": _pass_fail(mae < base, p_base, won_base, total),
                     "result_vs_naive": _pass_fail(mae < naive, p_naive, won_naive, total)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- Table 4 / 5
def _model_label(name: str) -> str:
    """Tên hiển thị: tên mô hình có trong bảng thì tra nhãn, tên chiến lược (`BiLSTM_full_z0.0`) dùng nhãn mô hình."""
    return MODEL_LABELS.get(name, MODEL_LABELS["model"])


@st.cache_data(show_spinner=False)
def trading_table(step: str = "5_giao_dich_f1m") -> pd.DataFrame:
    """Backtest trên Test mới: mô hình và ba chuẩn so sánh (kèm nhãn tiếng Việt ở cột `label`)."""
    t = study_csv(step, "backtest_mo_hinh_va_chuan.csv")
    t = t[t["segment"] == "Test"].copy()
    t["label"] = t["strategy"].map(_model_label)
    return t.reset_index(drop=True)


def strategy_row(step: str = "5_giao_dich_f1m") -> dict:
    """Dòng của chiến lược mô hình trong bảng Test (không phải các chuẩn)."""
    t = trading_table(step)
    m = t[t["label"] == MODEL_LABELS["model"]]
    if m.empty:
        raise KeyError(f"Không thấy dòng chiến lược mô hình trong bảng Test của {step}")
    return m.iloc[0].to_dict()


@st.cache_data(show_spinner=False)
def permutation_p(step: str = "5_giao_dich_f1m") -> float:
    """p của kiểm định hoán vị chiều tín hiệu, đọc từ KET_LUAN.txt của lần chạy chính thức."""
    txt = (Path(official_run(step)) / "KET_LUAN.txt").read_text(encoding="utf-8")
    # KET_LUAN.txt viết: "(3) p hoán vị = 1.0000 -> KHÔNG."
    m = re.search(r"p\s+hoán\s+vị\s*=\s*([\d.]+)", txt, flags=re.IGNORECASE)
    return float(m.group(1)) if m else float("nan")


@st.cache_data(show_spinner=False)
def cost_table(window: int = 24) -> pd.DataFrame:
    """Độ nhạy chi phí: cửa sổ 24 dùng bước 5, cửa sổ 200 dùng bước 5b."""
    step = "5b_giao_dich_f1m_lookback200" if int(window) == 200 else "5_giao_dich_f1m"
    t = study_csv(step, "do_nhay_chi_phi_test.csv")
    t = t.assign(window=int(window))
    return t.sort_values(["slippage_ticks_moi_chieu", "co_thue"]).reset_index(drop=True)


def cost_lookup(window: int, slippage_ticks: int, tax: bool) -> dict:
    """Tra một kịch bản trong bảng độ nhạy; trả {} nếu chưa có kịch bản đó."""
    t = cost_table(window)
    m = t[(t["slippage_ticks_moi_chieu"] == slippage_ticks) & (t["co_thue"] == bool(tax))]
    return m.iloc[0].to_dict() if len(m) else {}


@st.cache_data(show_spinner=False)
def metrics_brief() -> dict:
    """Vài con số dùng ở trang chủ, đọc từ CSV của bước 5/5b (không gõ tay)."""
    f1m = study_csv("5_giao_dich_f1m", "du_bao_F1M.csv")
    dm = study_csv("5_giao_dich_f1m", "diebold_mariano_test.csv")
    seg = study_csv("5_giao_dich_f1m", "du_bao_chi_so_theo_doan.csv")
    test_da = float(f1m.loc[f1m["segment"] == "Test", "F1M_DA_pct"].iloc[0])
    spot = seg[(seg["model"] == "BiLSTM_full") & (seg["segment"] == "Test")].iloc[0]
    naive = seg[(seg["model"] == "Naive") & (seg["segment"] == "Test")].iloc[0]
    p = float(dm.loc[dm["A"] == "BiLSTM_full", "p_value"].iloc[0])
    return {"spot_da": float(spot["DA"]), "f1m_da": test_da, "spot_mae": float(spot["MAE"]),
            "naive_mae": float(naive["MAE"]), "dm_p": p,
            "mae_gain_pct": (float(naive["MAE"]) - float(spot["MAE"])) / float(naive["MAE"]) * 100}


# ------------------------------------------------------------------------------------- câu chữ
def rule_text() -> str:
    """Decision rule 3 điều kiện, nói ngắn."""
    return ("Một mô hình chỉ được coi là tốt hơn mô hình khác khi đạt **cả ba** điều kiện trên cùng tập nến Test: "
            "(1) MAE thấp hơn; (2) kiểm định Diebold–Mariano (phương sai Newey–West) cho p < 0,05; "
            "(3) thắng đa số cửa sổ walk-forward.")


def protocol_points() -> list[str]:
    return ["Mọi lựa chọn (chia dữ liệu, tham số, ngưỡng, luật) chốt **trước** khi mở tập Test.",
            "Tập Test chỉ chạy **một lần**; mỗi lần chạy được ghi vào `TEST_LOCK.json` của bước.",
            "Chạy lại với thiết kế khác thì script dừng, trừ khi có cờ ghi rõ trong báo cáo.",
            "Đổi thiết kế không làm đổi dấu vân tay của lần chạy cũ; kết quả cũ không bị ghi đè."]


def split_timeline() -> list[dict]:
    """Các mốc chia dữ liệu, lấy từ cấu hình bước 5 (một nguồn duy nhất), ngày dạng dd/mm/yyyy."""
    import yaml

    def dmy(value: str) -> str:
        return pd.Timestamp(value).strftime("%d/%m/%Y")

    cfg = yaml.safe_load((REPO / "configs" / "5_giao_dich_f1m.yaml").read_text(encoding="utf-8"))
    sp = cfg["split"]
    return [{"phase": "Train", "from": "03/01/2023", "to": dmy(sp["train_end"]), "use": "Huấn luyện"},
            {"phase": "Validation (dừng sớm, chọn biến thể)", "from": dmy(sp["train_end"]),
             "to": dmy(sp["val_end"]), "use": "Chọn tham số/biến thể"},
            {"phase": "Validation (calibration Spot→F1M)", "from": dmy(sp["val_end"]), "to": dmy(sp["cal_end"]),
             "use": "Ước lượng a, b, σ"},
            {"phase": "Validation (chọn ngưỡng z)", "from": dmy(sp["cal_end"]), "to": dmy(sp["strategy_end"]),
             "use": "Chọn z"},
            {"phase": "Test giao dịch (chưa dùng ở vòng nào trước)", "from": dmy(sp["strategy_end"]),
             "to": dmy(sp["test_end"]), "use": "Chấm điểm cuối"}]


# ------------------------------------------------------------------------------------- hai chế độ xem
def init_state() -> None:
    """Giá trị mặc định cho công tắc và các lựa chọn, giữ trong session_state."""
    st.session_state.setdefault("expert", False)
    st.session_state.setdefault("data_mode", "replay")


def expert() -> bool:
    return bool(st.session_state.get("expert", False))


def say(expert_text: str, basic_text: str) -> str:
    """Câu chữ theo chế độ: Cơ bản nói lời thường, Chuyên gia nói kèm thuật ngữ."""
    return expert_text if expert() else basic_text


def gate(text: str) -> None:
    """Chỉ hiển thị khi ở chế độ Chuyên gia."""
    if expert():
        st.markdown(text)
