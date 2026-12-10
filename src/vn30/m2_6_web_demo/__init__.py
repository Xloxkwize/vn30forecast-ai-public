"""Môđun 2.6 (Thuyết minh): Web Demo "VN30Forecast AI".

- data_prep.py: kiểm tra dữ liệu đầu vào, nối lịch sử, tính 24 đặc trưng theo đúng thứ tự của gói mô hình.
- forecast.py: dựng cửa sổ (trong ngày hoặc vượt ngày), dự báo giá đóng cửa nến kế tiếp bằng gói mô hình.
- signals.py: đổi dự báo thành tín hiệu BUY/HOLD/SELL trên VN30F1M (ngưỡng chi phí + z).

Lớp dịch vụ ở trên không biết mình được gọi trực tiếp (chế độ nhúng) hay qua FastAPI (api.py).
"""
