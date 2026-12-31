# Hướng Dẫn Sử Dụng Hệ Thống Giám Sát & Dự Báo Giao Thông (`gradio_dashboard.py`)

Tài liệu này hướng dẫn chi tiết từng bước cài đặt, cấu hình vùng đo và vận hành toàn bộ các tính năng trên giao diện web **Gradio** của đề tài **Hệ thống dự báo mật độ giao thông theo thời gian thực và tự động phát hiện hành vi nguy hiểm tại các nút giao đô thị**.

---

## Mục lục

1. [Cài đặt & Khởi chạy ứng dụng](#1-cài-đặt--khởi-chạy-ứng-dụng)
2. [Tổng quan giao diện chính (`Thời gian thực`)](#2-tổng-quan-giao-diện-chính-thời-gian-thực)
3. [Cấu hình nguồn video & mô hình nhận diện](#3-cấu-hình-nguồn-video--mô-hình-nhận-diện)
4. [Cấu hình vùng quan tâm & hướng làn (`Zone Editor`)](#4-cấu-hình-vùng-quan-tâm--hướng-làn-zone-editor)
5. [Chạy phân tích trực tiếp: Lưu lượng, Cảnh báo & Dự báo ConDwell-GRU](#5-chạy-phân-tích-trực-tiếp-lưu-lượng-cảnh-báo--dự-báo-condwell-gru)
6. [Tab `Phân tích CSV`](#6-tab-phân-tích-csv)
7. [Tab `Dữ liệu đã lưu` (Lịch sử, Cảnh báo & Thử nghiệm dự báo)](#7-tab-dữ-liệu-đã-lưu-lịch-sử-cảnh-báo--thử-nghiệm-dự-báo)
8. [Cấu trúc tệp đầu ra theo chuẩn `DATA_CONTRACT`](#8-cấu-trúc-tệp-đầu-ra-theo-chuẩn-data_contract)
9. [Xử lý sự cố thường gặp](#9-xử-lý-sự-cố-thường-gặp)

---

## 1. Cài đặt & Khởi chạy ứng dụng

Yêu cầu môi trường **Python 3.11** (khuyến nghị máy có GPU NVIDIA hỗ trợ CUDA/FP16 để đạt tốc độ cao; máy chỉ có CPU vẫn chạy bình thường ở chế độ FP32).

Mở PowerShell tại thư mục gốc của repo và chạy lần lượt:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r data/goi_ban_giao_B/requirements.txt
.\.venv\Scripts\python.exe gradio_dashboard.py
```

Sau khi terminal báo máy chủ đã sẵn sàng, mở trình duyệt tại địa chỉ:
- **URL mặc định:** `http://127.0.0.1:7860`

---

## 2. Tổng quan giao diện chính (`Thời gian thực`)

Khi vừa mở ứng dụng, màn hình mặc định là tab **`Thời gian thực`** với 3 khu vực chính:
- **Thanh chọn nguồn video & nút điều khiển:** chọn nguồn (`Tải video`, `Video trên máy`, `Webcam`, `Camera URL`), nút **`Bắt đầu`** và **`Dừng`**.
- **Khung hiển thị video trực tiếp:** phát khung hình đã chú thích bounding box 4 lớp phương tiện (`xe_may`, `xe_hoi`, `xe_tai`, `bus`), track ID, đa giác vùng và cảnh báo.
- **Khu vực chỉ số & 4 tab con theo dõi:** `Lưu lượng`, `Cảnh báo`, `Hành trình`, và `Dự báo (ConDwell-GRU)`.

![Giao diện tổng quan tab Thời gian thực](docs/hdsd_images/01_realtime_overview.png)

---

## 3. Cấu hình nguồn video & mô hình nhận diện

Mở mục mở rộng **`Cấu hình nhận diện`** để điều chỉnh bộ phát hiện và bộ theo dõi:

- **Nguồn video:**
  - *Tải video:* kéo thả tệp `.mp4` nhỏ từ máy tính.
  - *Video trên máy (khuyến nghị cho video dài như `video2h.mp4` hoặc `clip_ngc.mp4`):* nhập trực tiếp đường dẫn tuyệt đối trên máy để tránh giới hạn dung lượng trình duyệt.
  - *Webcam / Camera URL:* nhập chỉ số camera (`0`) hoặc luồng `RTSP/HTTP`.
- **Trọng số mô hình YOLO:** mặc định sử dụng `data/goi_ban_giao_B/models/best_v2.pt` (YOLOv8s đã tinh chỉnh 2 giai đoạn cho giao thông Việt Nam).
- **Bộ theo dõi (Tracker):** chọn **`ByteTrack + Class Voting`** *(mặc định ổn định)* hoặc **`BoT-SORT + Class Voting`** *(đối chứng bù rung camera)*.
- **Bỏ qua khung hình (Frame Skip):** chọn **`Tự động`** hoặc **`Bỏ 0–3 khung`** để giữ độ trễ ổn định trên máy tầm trung.
- **Phát hiện ngược chiều và lấn làn:** bật công tắc này để kích hoạt nhánh cảnh báo vi phạm kèm cắt lưu clip bằng chứng H.264.

![Cấu hình nhận diện, chọn tracker và tham số bỏ khung](docs/hdsd_images/02_detection_config.png)

---

## 4. Cấu hình vùng quan tâm & hướng làn (`Zone Editor`)

Mỗi góc camera cần định nghĩa các đa giác vùng đo (như `CORE`, `NEAR_ENTRY`, `NEAR_EXIT`, `away_side`, `parking_zones`) và vector hướng lưu thông hợp lệ để đếm lượt vào–ra và bắt lỗi đi ngược chiều.

### Cách 1: Tự chấm đa giác trực tiếp trên khung hình
1. Mở mục **`Cấu hình vùng (Zone)`** trong tab `Thời gian thực`.
2. Chọn loại vùng (làn đường, vùng lõi `CORE`, vùng đỗ xe `parking_zones`, vạch đếm) rồi chấm trực tiếp các đỉnh đa giác lên ảnh xem trước.
3. Nhấn áp dụng để lưu cấu hình vào phiên chạy hiện tại hoặc xuất ra tệp `.json` tái sử dụng sau.

![Giao diện trình chỉnh sửa vùng đo và khung JSON cấu hình](docs/hdsd_images/03_zone_editor_empty.png)

### Cách 2: Nạp nhanh tệp cấu hình JSON có sẵn
- Với các video mẫu của đồ án, chọn hoặc nạp tệp preset như `evals/demo_profile.json` hoặc `configs/zones/video2h_voting.json`.
- Sau khi nạp thành công, bảng **`Danh sách vùng đã cấu hình`** sẽ hiển thị đầy đủ tên vùng, tọa độ chuẩn hóa và hướng lưu thông hợp lệ.

![Trạng thái sau khi nạp tệp demo_profile.json vào danh sách vùng](docs/hdsd_images/04_zone_editor_loaded.png)

---

## 5. Chạy phân tích trực tiếp: Lưu lượng, Cảnh báo & Dự báo ConDwell-GRU

Sau khi chọn nguồn video và nạp xong cấu hình vùng, bấm **`Bắt đầu`** để chạy phiên giám sát.

### 5.1. Xem video chú thích trực tiếp
Hệ thống tự động chọn GPU khi khả dụng, hiển thị khung hình kèm bounding box, nhãn lớp đã ổn định qua *Class Voting*, track ID, quỹ đạo di chuyển và lớp phủ đa giác vùng đo.

![Video phân tích thời gian thực với lớp phủ bounding box và vùng đo](docs/hdsd_images/05_realtime_live_video.png)

### 5.2. Tab con `Lưu lượng`
Theo dõi trạng thái phiên (`Đang chạy`), biểu đồ **Số xe hiện diện** theo thời gian thực và bảng thống kê chi tiết **Theo vùng** (số xe đang có mặt, lượt đi vào, lượt đi ra).

![Tab con Lưu lượng hiển thị biểu đồ số xe hiện diện và bảng theo vùng](docs/hdsd_images/06_realtime_flow.png)

### 5.3. Tab con `Cảnh báo`
Hiển thị các thẻ KPI thời gian thực (FPS phân tích, độ trễ P95 tính bằng ms, tổng lượt qua vạch, số cảnh báo, số xe trung bình) cùng bảng danh sách sự kiện vi phạm đi ngược chiều / lấn làn / đổi hướng gấp và nút tải `violations.csv` sau khi dừng phiên.

![Tab con Cảnh báo và các thẻ KPI hiệu năng thời gian thực](docs/hdsd_images/07_realtime_alerts.png)

### 5.4. Tab con `Dự báo (ConDwell-GRU)`
Hiển thị dự báo số xe hiện diện trung bình trong **180 giây tiếp theo** (toàn nút và từng vùng/hướng) cùng các chỉ số hiện diện gần nhất. Khi chưa đủ cửa sổ lịch sử ban đầu cho `ConDwell-GRU`, giao diện hiển thị mức trung bình trượt gần nhất làm giá trị tham khảo tức thời.

![Tab con Dự báo ConDwell-GRU hiển thị dự báo hiện diện 180 giây](docs/hdsd_images/08_realtime_forecast.png)

> Bấm **`Dừng`** khi muốn kết thúc phiên. Toàn bộ log, bảng CSV và clip bằng chứng H.264 sẽ được lưu hoàn chỉnh vào thư mục phiên trong `results/realtime/`.

---

## 6. Tab `Phân tích CSV`

Tab **`Phân tích CSV`** cho phép tải lên hoặc nạp nhanh tệp CSV dữ liệu qua vạch / lưu lượng để xem biểu đồ phân bố theo khung thời gian, tỷ trọng các lớp phương tiện và thống kê tổng hợp mà không cần chạy lại quá trình giải mã video.

![Tab Phân tích CSV với biểu đồ và bảng tổng hợp lưu lượng](docs/hdsd_images/09_csv_analysis.png)

---

## 7. Tab `Dữ liệu đã lưu` (Lịch sử, Cảnh báo & Thử nghiệm dự báo)

Tab **`Dữ liệu đã lưu`** phục vụ hậu kiểm và đối chứng offline trên các phiên đã ghi trước đó, gồm 3 tab con:

### 7.1. `Lưu lượng lịch sử`
Tra cứu lại chuỗi số xe hiện diện và lưu lượng vào–ra của các phiên giám sát đã lưu.

![Tab Lưu lượng lịch sử trong mục Dữ liệu đã lưu](docs/hdsd_images/10_saved_history_flow.png)

### 7.2. `Cảnh báo đã ghi`
Lọc lại các sự kiện vi phạm đã ghi nhận theo khung thời gian (ví dụ 600 giây), xem mã phiên, `track_id`, vùng vi phạm, lý do gắn cờ và đối chiếu đường dẫn clip bằng chứng `.mp4`.

![Tab Cảnh báo đã ghi phục vụ hậu kiểm sự kiện vi phạm](docs/hdsd_images/11_saved_alerts.png)

### 7.3. `Thử nghiệm dự báo`
Gồm hai chế độ kiểm chứng cho mô hình **`ConDwell-GRU`**:
- **Chế độ thực nghiệm chuẩn (12m/3m):** đánh giá mô hình trên bộ dữ liệu thực nghiệm đã chuẩn hóa.
- **Chạy `ConDwell-GRU` trên CSV sự kiện:** chọn tệp sự kiện `intersection_events.csv` / `minute_series.csv` từ phiên thực tế để chạy lại dự báo 180 giây và đối chiếu sai số.

![Thử nghiệm dự báo ConDwell-GRU chế độ thực nghiệm](docs/hdsd_images/12_saved_forecast_exp.png)

![Chạy ConDwell-GRU trực tiếp trên tệp CSV sự kiện](docs/hdsd_images/13_saved_forecast_csv.png)

---

## 8. Cấu trúc tệp đầu ra theo chuẩn `DATA_CONTRACT`

Mỗi phiên chạy trực tiếp tạo một thư mục riêng tại `results/realtime/<timestamp>/` chứa các tệp chuẩn hóa sau:

| Tệp đầu ra | Định dạng | Nội dung |
| :--- | :--- | :--- |
| `telemetry.jsonl` | JSON Lines | Nhật ký theo mốc thời gian: FPS, độ trễ P95, số xe theo vùng, dự báo 180 giây |
| `violations.csv` | CSV | Danh sách sự kiện vi phạm: thời điểm, mã phiên, `track_id`, vùng, lý do gắn cờ, đường dẫn clip |
| `clips/*.mp4` | H.264 MP4 | Các đoạn video bằng chứng cắt quanh thời điểm xảy ra vi phạm để hậu kiểm |
| `minute_series.csv` | CSV | Chuỗi tổng hợp theo phút gồm số xe hiện diện, lượt vào và lượt ra theo hướng nguồn |
| `trajectories.csv` | CSV | Toàn bộ quỹ đạo chuyển động theo `track_id` phục vụ ước lượng tuổi lưu và đánh giá offline |
| `intersection_events.csv` | CSV | Sự kiện vào/ra nút giao *(sinh khi có cấu hình làn hoặc vùng `CORE`)* |

---

## 9. Xử lý sự cố thường gặp

- **Báo `"Không tìm thấy tệp video được hỗ trợ"`:** kiểm tra lại đường dẫn tuyệt đối khi chọn chế độ `Video trên máy` (ví dụ `D:\code\DATN\person_b\data\goi_ban_giao_B\demo\clip_ngc.mp4`), tránh ký tự khoảng trắng/ngoặc kép thừa ở đầu hoặc cuối đường dẫn.
- **Tốc độ FPS thấp trên laptop:** tăng mục **`Bỏ qua khung hình`** sang `Bỏ 3 khung` hoặc `Tự động`, đồng thời kiểm tra xem PyTorch đã nhận đúng GPU CUDA hay chưa.
- **Không thấy dự báo `ConDwell-GRU` cập nhật ngay ở giây đầu:** mô hình cần có vùng `CORE` / làn hợp lệ và tích lũy đủ các bước quan sát đầu tiên; trong lúc chờ, hệ thống hiển thị giá trị trung bình trượt 60 giây gần nhất.
- **Cổng `7860` đang bị chiếm:** đóng cửa sổ terminal cũ đang chạy `gradio_dashboard.py` trước khi khởi động lại.
