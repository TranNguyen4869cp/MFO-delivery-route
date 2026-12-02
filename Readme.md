# Tối ưu hóa tuyến đường giao hàng bằng Moth-Flame Optimization

Dùng thuật toán MFO tìm tuyến đường giao hàng có tổng quãng đường ngắn nhất, so sánh với tuyến đường ngẫu nhiên.

## Cách chạy
pip install -r requirements.txt
python mfo_delivery_route.py

## Kết quả (15 điểm giao)
- Ngẫu nhiên (trung bình): 810.9
- Ngẫu nhiên (tốt nhất): 594.4
- MFO: 432.4 (ngắn hơn ngẫu nhiên trung bình 46.7%)

![Kết quả](mfo_result.png)