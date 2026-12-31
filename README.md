# Giám sát và dự báo giao thông tại nút giao

Hệ thống phân tích video giao thông hỗn hợp tại Việt Nam. Trên giao diện Gradio, người dùng có thể theo dõi quỹ đạo xe, đếm lượt qua vạch theo hướng, xem lại cảnh báo và dự báo số xe hiện diện trung bình trong nút giao trong 3 phút tới.

## Kiến trúc hệ thống

[![Kiến trúc từ nguồn video và cấu hình vùng đến thống kê, cảnh báo và dự báo](docs/figures/traffic_architecture.png)](docs/figures/traffic_architecture.png)

- **Theo dõi xe** — YOLOv8s phát hiện phương tiện. ByteTrack duy trì ID và Class Voting tổng hợp độ tin cậy qua nhiều khung hình để ổn định nhãn loại xe. BoT-SORT là tùy chọn đối chứng. ByteTrack dùng ngưỡng 0,10 để giữ các phát hiện yếu khi ghép với ID cũ, 0,25 cho lượt ghép đầu và 0,35 để tạo ID mới.
- **Cảnh báo** — Hệ thống đối chiếu quỹ đạo với hướng làn. Khi đủ bằng chứng, cảnh báo lấn làn (vàng) được nâng lên ngược chiều (đỏ). Mỗi ID chỉ giữ mức cao nhất cho hai lỗi này. Đổi hướng gấp được ghi riêng.
- **Dự báo** — ConDwell-GRU sử dụng sự kiện vào, ra và thời gian xe lưu trong nút giao. Cần cấu hình làn hoặc vùng `CORE` để ghi các sự kiện này. Trong lúc chờ kết quả mô hình, Gradio hiển thị trung bình 60 giây gần nhất theo từng vùng.

<details>
<summary>Xem kiến trúc mô hình dự báo ConDwell-GRU</summary>

![Bộ mã hóa GRU, hiệu chỉnh lượt vào và bộ giải mã dự báo số xe hiện diện, lượt vào và lượt ra](docs/figures/condwell_gru_architecture.png)

</details>

## Cài đặt và khởi chạy

Dùng Python 3.11 và mở PowerShell tại thư mục gốc dự án. Nếu dùng GPU NVIDIA, [cài PyTorch phù hợp với CUDA](data/goi_ban_giao_B/README.md) trong môi trường ảo trước bước cài thư viện.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r data/goi_ban_giao_B/requirements.txt
.\.venv\Scripts\python.exe gradio_dashboard.py
```

Mở [Gradio](http://127.0.0.1:7860). Dự án đã có trọng số [best_v2.pt](data/goi_ban_giao_B/models/best_v2.pt).

## Phân tích video

1. Trong **Thời gian thực**, chọn **Video trên máy** và nhập đường dẫn đến video.
2. Với `video2h.mp4`, dùng [video2h_voting.json](configs/zones/video2h_voting.json). Với góc quay khác, dùng tab **Cấu hình vùng (Zone)** để vẽ lại vùng và kiểm tra hướng lưu thông từng làn.
3. Chọn **ByteTrack + Class Voting**, bật **Phát hiện ngược chiều và lấn làn** rồi bấm **Bắt đầu**.

Sau khi kết thúc phiên, mở `results/realtime/<phiên>/` để xem quỹ đạo (`trajectories.csv`), cảnh báo (`violations.csv`) và clip bằng chứng. Khi có cấu hình nút giao, hệ thống ghi thêm `intersection_events.csv`.

## Kết quả đối chứng BoT-SORT trên video2h

Trên 216.149 khung hình, BoT-SORT ghi nhận 22.289 ID. Một xe có thể nhận nhiều ID khi bị che khuất. Khi phát lại các quỹ đạo, hệ thống tạo **367 cảnh báo** gồm 184 ngược chiều, 150 lấn làn và 33 đổi hướng gấp.

Các cảnh báo cần được xác minh bằng clip. Benchmark dùng kích thước suy luận 960, lớn hơn cấu hình Gradio, nên kết quả trên giao diện có thể khác.

[Bảng so sánh tracker](results/full_three_voting/summary.csv) · [Kết quả theo thời gian](results/full_three_voting/video2h/breakdown.csv)

## Tài liệu

[Hướng dẫn demo](docs/DEMO.md) · [Dữ liệu đầu ra](docs/DATA_CONTRACT.md) · [Xử lý nút giao](docs/INTERSECTION_PIPELINE.md) · [Báo cáo đồ án](docs/BAO_CAO_DATN_FULL.md)
