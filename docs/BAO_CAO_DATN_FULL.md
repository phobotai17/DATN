# BÁO CÁO ĐỒ ÁN TỐT NGHIỆP

---

## THÔNG TIN CHUNG (TRANG BÌA CHÍNH & BÌA PHỤ)

- **Cơ quan chủ quản:** TRƯỜNG ĐẠI HỌC VĂN LANG — TRƯỜNG CÔNG NGHỆ VĂN LANG — KHOA CÔNG NGHỆ THÔNG TIN
- **Loại tài liệu:** ĐỒ ÁN TỐT NGHIỆP
- **Tên đề tài:** HỆ THỐNG DỰ BÁO MẬT ĐỘ GIAO THÔNG THEO THỜI GIAN THỰC VÀ TỰ ĐỘNG PHÁT HIỆN HÀNH VI NGUY HIỂM TẠI CÁC NÚT GIAO ĐÔ THỊ
- **Ngành:** Công nghệ Thông tin (7480201) — **Chuyên ngành:** Trí tuệ Nhân tạo
- **Sinh viên thực hiện:**
  - Phạm Thanh Tùng – `2374802010853`
  - Đoàn Nhật Khôi – `2374802010242`
- **Giảng viên hướng dẫn:** TS. Nguyễn Thanh Huy
- **Địa điểm & Năm:** TP. Hồ Chí Minh – năm 2026

---

## LỜI CẢM ƠN

Lời đầu tiên, nhóm xin bày tỏ lòng biết ơn sâu sắc đến **TS. Nguyễn Thanh Huy**, người đã tận tình hướng dẫn, định hướng khoa học và góp ý cho nhóm trong suốt quá trình xây dựng đề cương và thực hiện đồ án tốt nghiệp.

Nhóm xin chân thành cảm ơn quý Thầy/Cô Khoa Công nghệ Thông tin, Trường Đại học Văn Lang đã truyền đạt kiến thức nền tảng làm cơ sở cho đề tài, cảm ơn cộng đồng mã nguồn mở và các tác giả đã chia sẻ tập dữ liệu công khai mà đề tài sử dụng, cảm ơn gia đình và bạn bè đã động viên nhóm trong quá trình thực hiện.

Do thời gian và kiến thức còn hạn chế, báo cáo khó tránh khỏi thiếu sót. Nhóm rất mong nhận được ý kiến đóng góp của quý Thầy/Cô.

*TP. Hồ Chí Minh, ngày ..... tháng ..... năm 2026*  
**TÁC GIẢ (nhóm trưởng)**  
*(Ký tên và ghi rõ họ tên)*

---

## LỜI CAM ĐOAN

Chúng tôi xin cam đoan đây là công trình nghiên cứu của riêng chúng tôi và được sự hướng dẫn khoa học của **TS. Nguyễn Thanh Huy**. Các nội dung nghiên cứu, kết quả trong đề tài này là trung thực và chưa công bố dưới bất kỳ hình thức nào trước đây. Những số liệu trong các bảng biểu phục vụ cho việc phân tích, nhận xét, đánh giá được chính tác giả thu thập từ các nguồn khác nhau có ghi rõ trong phần tài liệu tham khảo.

Ngoài ra, trong Đồ án tốt nghiệp còn sử dụng một số nhận xét, đánh giá cũng như số liệu của các tác giả khác, cơ quan tổ chức khác đều có trích dẫn và chú thích nguồn gốc.

Nếu phát hiện có bất kỳ sự gian lận nào chúng tôi xin hoàn toàn chịu trách nhiệm về nội dung Đồ án tốt nghiệp của mình. Trường Đại học Văn Lang không liên quan đến những vi phạm tác quyền, bản quyền do chúng tôi gây ra trong quá trình thực hiện (nếu có).

*TP. Hồ Chí Minh, ngày ..... tháng ..... năm 2026*  
**TÁC GIẢ (nhóm trưởng)**  
*(Ký tên và ghi rõ họ tên)*

---

## TÓM TẮT

**Tóm tắt:** Đề tài xây dựng hệ thống giám sát giao thông từ video camera cố định nhằm theo dõi tình trạng giao thông, phát hiện hành vi đi ngược chiều và dự báo số xe hiện diện tại nút giao trong 180 giây tới. Ở khâu thị giác máy tính, hệ thống kết hợp **YOLOv8s** (tối ưu **TensorRT FP16** đạt 106,7 FPS trên RTX 5060) với **ByteTrack** để nhận diện 4 lớp phương tiện, theo vết quỹ đạo theo ID, đếm xe theo vùng/vạch và gắn cờ sự kiện đi ngược chiều kèm lưu clip bằng chứng H.264. Ở khâu dự báo chuỗi thời gian, đề tài đề xuất kiến trúc **`ConDwell-GRU`** (*Conservative Dwell-Age GRU with Causal Feedback*, 1.972–2.249 tham số), kết hợp bộ mã hóa GRU nhẹ với mô hình tuổi lưu **Kaplan-Meier**, tầng giải mã khả vi bảo toàn số xe $N_{k+1} = N_k + A_k - D_k$ qua 90 bước × 2 giây và cơ chế hiệu chỉnh lượt vào nhân quả (trộn 50/50 + phản hồi EMA trễ 3 phút). Thực nghiệm trên 3 video camera thực 2 giờ tại nút giao Quang Trung – Nguyễn Thị Minh Khai cho thấy `ConDwell-GRU` đạt MAE trung bình **0,1560 xe** (`Within-1 = 100%`, Bias `+0,0077`), giảm **66,8%** sai số so với GRU gốc (`0,4704`), giảm **66,0%–73,8%** so với các mô hình chuỗi thời gian tốt nhất từng năm 2023–2026 (`PatchTST 2023`, `iTransformer 2024`, `Cell Transformer 2025`, `DTAF 2026`) và giảm **68,7%–70,6%** so với 4 mô hình bảo toàn trong tài liệu giai đoạn 2021–2026 (`0,4980–0,5301`). Mô hình cũng tổng quát hóa tốt trên các tập quỹ đạo chuẩn quốc tế (Waterloo MAE **0,346 xe**, FLUID FI/FIDRT **0,852 / 0,714 xe**).

**Từ khóa:** Giám sát giao thông, Phát hiện phương tiện, Theo dõi đa đối tượng, Dự báo hiện diện nút giao, ConDwell-GRU, Bảo toàn số xe, Tuổi lưu Kaplan-Meier, Phát hiện đi ngược chiều.

**Abstract:** This thesis develops a fixed-camera traffic monitoring and occupancy forecasting system to track traffic conditions, detect wrong-way driving incidents, and forecast vehicle occupancy at urban intersections 180 seconds ahead. The computer vision pipeline combines **YOLOv8s** (accelerated with **TensorRT FP16** up to 106.7 FPS on RTX 5060) and **ByteTrack** to detect four vehicle classes, track IDs, count zone occupancy/line crossings, and log wrong-way events with H.264 evidence clips. For time-series forecasting, we propose **`ConDwell-GRU`** (*Conservative Dwell-Age GRU with Causal Feedback*, 1,972–2,249 parameters), which integrates a lightweight GRU arrival encoder, a **Kaplan-Meier** dwell-age state model, a differentiable 90-step × 2s mass-conserving decoder ($N_{k+1} = N_k + A_k - D_k$), and causal lagged feedback calibration (50/50 recent-arrival blend + 3-minute lagged EMA). Across three 2-hour real camera videos, `ConDwell-GRU` achieves a mean MAE of **0.1560 vehicles** (`Within-1 = 100%`, bias `+0.0077`), reducing error by **66.8%** over standard GRU (`0.4704`), by **66.0%–73.8%** over the best annual 2023–2026 time-series models (`PatchTST 2023`, `iTransformer 2024`, `Cell Transformer 2025`, `DTAF 2026`), and by **68.7%–70.6%** over four 2021–2026 conservative baselines (`0.4980–0.5301`), while generalizing well on Waterloo (`0.346`) and FLUID (`0.852 / 0.714`).

**Keywords:** Traffic monitoring, Vehicle detection, Multi-object tracking, Intersection occupancy forecasting, ConDwell-GRU, Mass conservation, Kaplan-Meier dwell age, Wrong-way detection.

---

## PHIẾU NHẬN XÉT CỦA GIẢNG VIÊN HƯỚNG DẪN

- **Họ và tên sinh viên:** Phạm Thanh Tùng (`2374802010853`), Đoàn Nhật Khôi (`2374802010242`)
- **Tên đề tài:** Hệ thống dự báo mật độ giao thông theo thời gian thực và tự động phát hiện hành vi nguy hiểm tại các nút giao đô thị
- **Nhận xét của Giảng viên hướng dẫn (TS. Nguyễn Thanh Huy):**
  - *(Phần dành cho Giảng viên hướng dẫn ghi nhận xét và đánh giá trước khi bảo vệ)*

---

## MỤC LỤC

*(Mục lục tự động sẽ được cập nhật khi xuất sang định dạng Word `.docx`)*

- **CHƯƠNG 1: MỞ ĐẦU** (1.1 – 1.9)
- **CHƯƠNG 2: CƠ SỞ LÝ THUYẾT** (2.1 – 2.4)
- **CHƯƠNG 3: PHƯƠNG PHÁP NGHIÊN CỨU VÀ THIẾT KẾ HỆ THỐNG** (3.1 – 3.8)
- **CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM VÀ THẢO LUẬN** (4.1 – 4.6)
- **CHƯƠNG 5: KẾT LUẬN VÀ ĐỀ XUẤT** (5.1 – 5.3)
- **TÀI LIỆU THAM KHẢO** & **PHỤ LỤC**

---

## DANH MỤC HÌNH VẼ

- **Hình 3.1.** Kiến trúc tổng thể hệ thống giám sát giao thông và dự báo hiện diện `ConDwell-GRU` từ camera cố định.
- **Hình 3.2.** Kiến trúc chi tiết mô hình `ConDwell-GRU` (bộ mã hóa GRU, hiệu chỉnh nhân quả, tuổi lưu Kaplan-Meier và tầng giải mã bảo toàn).
- **Hình 3.3.** So sánh trực tiếp kiến trúc giữa GRU bình thường và mô hình đề xuất `ConDwell-GRU`.
- **Hình 4.1.** Biểu đồ diễn biến hàm mất mát (`box_loss`, `cls_loss`, `dfl_loss`) và độ chính xác (`Precision`, `Recall`, `mAP50`, `mAP50–95`) trong quá trình huấn luyện YOLOv8s (`results.png`).
- **Hình 4.2.** Đường cong Precision–Recall (`BoxPR`) của mô hình YOLOv8s trên tập kiểm thử 4 lớp phương tiện.
- **Hình 4.3.** Ma trận nhầm lẫn chuẩn hóa (`Normalized Confusion Matrix`) của YOLOv8s trên 4 lớp phương tiện.
- **Hình 4.4.** Biểu đồ so sánh MAE trung bình trên 3 video camera 2 giờ giữa `ConDwell-GRU` và các kiến trúc đối chứng bên ngoài.
- **Hình 4.5.** Đối chứng `ConDwell-GRU` với 4 mô hình bảo toàn trong tài liệu (2021–2026) về MAE trung bình, `Within-1` và `Bias`.
- **Hình 4.6.** Đối chứng `ConDwell-GRU` với mô hình tốt nhất của mỗi năm giai đoạn 2023–2026 (`PatchTST 2023`, `iTransformer 2024`, `Cell Transformer 2025`, `DTAF 2026`) trên 3 video camera 2 giờ.
- **Hình 4.7.** So sánh dung lượng checkpoint (KiB) của `ConDwell-GRU` với các mô hình đối chứng.
- **Hình 4.8.** So sánh độ trễ suy luận CPU đơn luồng (P50 và P95 ms) của `ConDwell-GRU` với các mô hình đối chứng.

---

## DANH MỤC BẢNG BIỂU

- **Bảng 1.1.** Câu hỏi nghiên cứu và yêu cầu bằng chứng thực nghiệm.
- **Bảng 1.2.** Kế hoạch thực hiện và phân công công việc theo tuần.
- **Bảng 2.1.** Tổng hợp các hướng tiếp cận liên quan và khoảng trống nghiên cứu.
- **Bảng 3.1.** Tổng hợp các nguồn dữ liệu sử dụng trong đề tài.
- **Bảng 3.2.** Đặc tả yêu cầu chức năng (FR) và phi chức năng (NFR) của hệ thống.
- **Bảng 3.3.** Hợp đồng dữ liệu đầu ra theo phiên (`DATA_CONTRACT`).
- **Bảng 3.4.** So sánh trực tiếp kiến trúc giữa GRU bình thường và `ConDwell-GRU`.
- **Bảng 3.5.** Kết quả đo hiệu năng ứng dụng Demo theo chế độ bỏ khung trên laptop RTX 4050.
- **Bảng 4.1.** Tổng hợp hàm mất mát (Loss) và độ chính xác (Precision, Recall, mAP) theo các mốc epoch tiêu biểu của YOLOv8s (`v1` và `v2`).
- **Bảng 4.2.** Kết quả MAE hiện diện toàn nút của `ConDwell-GRU` so với các kiến trúc bên ngoài trên 3 video camera 2 giờ.
- **Bảng 4.3.** Đối chứng `ConDwell-GRU` với 4 mô hình bảo toàn trong tài liệu (2021–2026) trên 3 video camera 2 giờ.
- **Bảng 4.4.** Kết quả ablation hiệu chỉnh lượt vào 50/50 trên 4 tập dữ liệu (MAE hiện diện, lượt vào và lượt ra).
- **Bảng 4.5.** Đối chứng với Cell Transformer rút gọn trên 5 phiên quỹ đạo và camera thực.
- **Bảng 4.6.** So sánh tài nguyên, kích thước checkpoint và độ trễ suy luận CPU đơn luồng (batch 1).

---

## DANH MỤC CÁC CHỮ VIẾT TẮT

| STT | Từ viết tắt | Diễn giải |
| :-: | --- | --- |
| 1 | AI | Artificial Intelligence – Trí tuệ nhân tạo |
| 2 | ARIMA | AutoRegressive Integrated Moving Average – Mô hình tự hồi quy tích hợp trung bình trượt |
| 3 | CSV | Comma-Separated Values – Định dạng tệp dữ liệu dạng bảng |
| 4 | DFD | Data Flow Diagram – Sơ đồ luồng dữ liệu |
| 5 | EMA | Exponential Moving Average – Trung bình trượt hàm mũ |
| 6 | FPS | Frames Per Second – Số khung hình xử lý mỗi giây |
| 7 | FR / NFR | Functional / Non-Functional Requirements – Yêu cầu chức năng / phi chức năng |
| 8 | GRU | Gated Recurrent Unit – Mạng hồi quy có cổng |
| 9 | IDF1 | ID F1 score – Độ đo nhất quán định danh khi theo dõi |
| 10 | IoU | Intersection over Union – Tỷ lệ giao trên hợp |
| 11 | ITS | Intelligent Transportation Systems – Hệ thống giao thông thông minh |
| 12 | KM | Kaplan-Meier – Bộ ước lượng hàm sống sót phi tham số |
| 13 | LSTM | Long Short-Term Memory – Bộ nhớ dài – ngắn hạn |
| 14 | MAE | Mean Absolute Error – Sai số tuyệt đối trung bình |
| 15 | mAP | mean Average Precision – Độ chính xác trung bình |
| 16 | MC-LSTM | Mass-Conserving LSTM – LSTM bảo toàn khối lượng |
| 17 | MOTA / MOTP | Multiple Object Tracking Accuracy / Precision |
| 18 | NMS | Non-Maximum Suppression – Loại bỏ hộp chồng lấn |
| 19 | RMSE | Root Mean Squared Error – Căn bậc hai sai số bình phương trung bình |
| 20 | ROI | Region of Interest – Vùng quan tâm |
| 21 | SORT | Simple Online and Realtime Tracking |
| 22 | TCN | Temporal Convolutional Network – Mạng tích chập thời gian |
| 23 | YOLO | You Only Look Once – Họ mô hình phát hiện đối tượng một giai đoạn |

---

# CHƯƠNG 1: MỞ ĐẦU

## 1.1 Lý do chọn đề tài và tính cấp thiết của đề tài

### 1.1.1 Bối cảnh giao thông đô thị và bài toán thực tiễn
Tại các nút giao đô thị ở Việt Nam, dòng phương tiện mang tính hỗn hợp cao với sự tham gia đồng thời của xe máy, ô tô con, xe tải và xe buýt. Khi lưu lượng phương tiện tăng nhanh vào các khung giờ cao điểm trong khi năng lực thông qua của nút giao bị giới hạn bởi chu kỳ đèn tín hiệu hoặc xung đột rẽ, phương tiện có xu hướng tích tụ tại các nhánh đường và hình thành hàng chờ kéo dài. Để phục vụ bài toán điều tiết và phân luồng giao thông kịp thời, hệ thống cần nắm bắt được không chỉ trạng thái hiện tại mà còn **diễn biến số xe hiện diện trong 180 giây (3 phút) sắp tới** theo từng hướng vào và toàn nút giao.

Song song với bài toán dự báo mật độ, hành vi vi phạm giao thông tại nút giao — đặc biệt là **đi ngược chiều** vào nhánh đường cấm hoặc làn ngược hướng — tiềm ẩn nguy cơ tai nạn trực tiếp và gây ùn tắc cục bộ. Trong thực tế vận hành, việc rà soát thủ công toàn bộ luồng video từ camera giám sát tiêu tốn nhiều nhân lực và dễ bỏ sót. Do đó, hệ thống cần có khả năng tự động gắn cờ sự kiện vi phạm theo thời gian thực, ghi nhận đầy đủ thời điểm, mã định danh theo dõi (track ID), lý do gắn cờ và tự động cắt lưu đoạn video bằng chứng định dạng H.264.

### 1.1.2 Hạn chế của các phương pháp giám sát và dự báo hiện có
Các hệ thống giám sát giao thông truyền thống thường tách rời hai khâu: hoặc chỉ dừng ở mức đếm xe và phát hiện vi phạm trên khung hình tức thời, hoặc chỉ áp dụng các mô hình chuỗi thời gian thuần túy (như GRU, LSTM, BiLSTM) để dự báo trực tiếp số lượng phương tiện. Cách tiếp cận dự báo trực tiếp gặp ba hạn chế lớn:
1. **Không bảo toàn số lượng phương tiện:** Mạng nơ-ron học trực tiếp đầu ra hiện diện không bị ràng buộc bởi cân bằng vật lý $N_{k+1} = N_k + A_k - D_k$, dễ sinh ra dự báo phi lý khi lưu lượng thay đổi đột ngột.
2. **Bỏ qua cấu trúc tuổi lưu (dwell-age):** Một xe vừa mới đi vào nút giao có xác suất rời nút trong vài giây tới khác hoàn toàn so với xe đã dừng chờ trong nút 40–60 giây. Các mô hình chuỗi thời gian chuẩn không mô hình hóa trạng thái phân bố tuổi lưu của các xe đang hiện diện tại thời điểm dự báo $t_0$.
3. **Nhạy cảm với dịch chuyển phân phối:** Khi phân phối lưu lượng giữa giai đoạn huấn luyện (ví dụ đầu phiên) và giai đoạn vận hành (cuối phiên) thay đổi, các mô hình tĩnh không có cơ chế hiệu chỉnh nhân quả thường bị lệch hệ thống (bias) lớn.

### 1.1.3 Khoảng trống nghiên cứu và hướng tiếp cận
Các nghiên cứu mạng bảo toàn khối lượng gần đây như MC-LSTM (2021), MC-LSTM-DS (2024), MCR-LSTM (2025) và CLINN-GRU (2025) đã đưa ràng buộc bảo toàn vào kiến trúc hồi quy, nhưng vẫn thiếu cơ chế khởi tạo trạng thái **hướng vào × tuổi lưu** từ dữ liệu quan sát thực tại $t_0$ và thiếu bộ hiệu chỉnh lượt vào nhân quả theo sai số trễ. Trong khi đó, các phương pháp tổ hợp trực tuyến như DORM+ đòi hỏi duy trì song song nhiều bản sao mạng và không xuất đồng bộ được cả ba đại lượng (hiện diện, lượt vào, lượt ra).

Để lấp đầy khoảng trống này, đề tài đề xuất kiến trúc **`ConDwell-GRU`** (*Conservative Dwell-Age GRU with Causal Feedback*), kết hợp bộ mã hóa GRU nhẹ (1.972–2.249 tham số), mô hình tuổi lưu phi tham số **Kaplan-Meier**, tầng giải mã bảo toàn khả vi 90 bước × 2 giây và cơ chế hiệu chỉnh lượt vào nhân quả (trộn 50/50 + phản hồi EMA trễ 3 phút). Toàn bộ mô hình dự báo được tích hợp liền mạch với pipeline thị giác máy tính **YOLOv8s (TensorRT FP16) + ByteTrack** và dashboard giám sát.

### 1.1.4 Câu hỏi và giả thuyết nghiên cứu
Đề tài tập trung trả lời bốn câu hỏi nghiên cứu cốt lõi được tóm tắt cùng yêu cầu bằng chứng kiểm chứng trong **Bảng 1.1**.

*Bảng 1.1. Câu hỏi nghiên cứu và yêu cầu bằng chứng thực nghiệm.*

| Mã | Câu hỏi nghiên cứu | Giả thuyết & Yêu cầu bằng chứng kiểm chứng |
| :-: | --- | --- |
| **RQ1** | Pipeline YOLOv8s + ByteTrack tối ưu TensorRT FP16 có đáp ứng tốc độ xử lý thời gian thực trên dòng xe hỗn hợp Việt Nam không? | Đo mAP@0.5, mAP@0.5:0.95 trên tập kiểm thử & ảnh camera thực, đo FPS tuần tự trên Tesla T4 / RTX 5060 và FPS thực tế kèm độ trễ P95 trên dashboard RTX 4050. |
| **RQ2** | Luật phân tích góc lệch quỹ đạo có phát hiện chính xác hành vi đi ngược chiều với tỷ lệ báo sai thấp không? | Đối chiếu số ca bắt đúng trên tập clip có nhãn thực tế ở cả chế độ đọc log và chạy online, kiểm tra xuất clip H.264 và `violations.csv`. |
| **RQ3** | Việc kết hợp tuổi lưu Kaplan-Meier, tầng giải mã bảo toàn khả vi và hiệu chỉnh nhân quả trong `ConDwell-GRU` có giúp giảm sai số dự báo 180s so với GRU gốc và các mô hình bảo toàn 2021–2026 không? | Chấm MAE, RMSE, Bias và `Within-1` trên 3 video camera thực 2 giờ (đa seed 42–44), đối chứng trực tiếp với GRU gốc, nhóm LSTM/GRU/Transformer, DORM+ và 4 mô hình bảo toàn 2021–2026. |
| **RQ4** | `ConDwell-GRU` có tổng quát hóa tốt sang các tập quỹ đạo quốc tế và kịch bản tải mô phỏng khác nhau không? | Kiểm thử không rò rỉ dữ liệu trên Waterloo, FLUID (FI/FIDRT), pNEUMA, SinD và 24 lượt SUMO (tải chuẩn, thấp, cao, tăng đột ngột). |

## 1.2 Mục tiêu của đề tài

### 1.2.1 Mục tiêu tổng quát
Xây dựng hệ thống giám sát và dự báo giao thông từ video camera cố định, tích hợp phát hiện – theo vết phương tiện, cảnh báo hành vi đi ngược chiều kèm lưu bằng chứng, và dự báo số xe hiện diện tại nút giao trong 180 giây tới bằng mô hình **`ConDwell-GRU`**.

### 1.2.2 Mục tiêu cụ thể
1. **Phát hiện và theo vết phương tiện:** Phát hiện 4 lớp (ô tô, xe máy, xe tải, xe buýt) bằng YOLOv8s, duy trì định danh ID bằng ByteTrack, thống kê số xe hiện diện theo vùng và lượt xe qua vạch đếm, tối ưu tốc độ suy luận với TensorRT FP16.
2. **Ghi nhận sự kiện và lưu bằng chứng:** Gắn cờ dấu hiệu đi ngược chiều dựa trên quỹ đạo và hướng hợp lệ đã cấu hình, lưu thời điểm, mã phiên, track ID, lý do gắn cờ và clip H.264 liên quan.
3. **Dự báo hiện diện nút giao với `ConDwell-GRU`:** Sử dụng tối đa 15 phút lịch sử để dự báo số xe hiện diện trung bình trong 180 giây tới cho toàn nút và từng hướng vào, bảo đảm định luật bảo toàn số xe $N_{k+1} = N_k + A_k - D_k$ và kiểm chứng trên nhiều bộ dữ liệu thực tế lẫn mô phỏng.
4. **Dashboard giám sát:** Hiển thị video chú thích, số đếm theo vùng, dự báo và danh sách sự kiện, xuất dữ liệu CSV và nhật ký phiên.

## 1.3 Nội dung và phạm vi nghiên cứu

### 1.3.1 Đối tượng nghiên cứu
- Video từ camera cố định tại nút giao đô thị (nút giao Quang Trung – Nguyễn Thị Minh Khai, 3 phiên 2 giờ: chiều, trưa, tối) và các tập dữ liệu quỹ đạo chuẩn quốc tế (pNEUMA, SinD, Waterloo, FLUID, SUMO).
- Phương tiện (ô tô, xe máy, xe tải, xe buýt), quỹ đạo theo ID, số xe hiện diện theo vùng, lượt vào–ra qua biên và sự kiện đi ngược chiều.

### 1.3.2 Phạm vi nghiên cứu
- **Thị giác máy tính & cảnh báo:** Thực hiện trên video camera cố định 1 góc quay, phạm vi cảnh báo tập trung vào hành vi đi ngược chiều theo vùng/làn đã cấu hình.
- **Dự báo chuỗi thời gian:** Sử dụng lịch sử tối đa 15 phút để dự báo số xe hiện diện trung bình trong 180 giây (3 phút) tiếp theo, đánh giá nghiêm ngặt theo trục thời gian không rò rỉ dữ liệu tương lai.

### 1.3.3 Nội dung nghiên cứu
- Khảo sát video, cấu hình vùng quan sát, vạch đếm và hướng lưu thông hợp lệ.
- Xây dựng pipeline YOLOv8s + ByteTrack + luật phát hiện đi ngược chiều + tối ưu TensorRT FP16.
- Thiết kế, cài đặt và tối ưu mô hình **`ConDwell-GRU`** kết hợp tuổi lưu Kaplan-Meier và tầng giải mã bảo toàn khả vi.
- Đối chứng định lượng `ConDwell-GRU` với GRU gốc, các kiến trúc học sâu bên ngoài và 4 mô hình bảo toàn trong tài liệu (2021–2026) trên 3 video 2 giờ và các tập chuẩn quốc tế.

## 1.4 Phương pháp nghiên cứu
1. **Nghiên cứu lý thuyết:** Khảo cứu tài liệu về phát hiện đối tượng (YOLO), theo dõi đa đối tượng (ByteTrack), ước lượng sống sót Kaplan-Meier, mạng hồi quy GRU và các kiến trúc bảo toàn khối lượng (MC-LSTM, CLINN-GRU, DORM+, Cell Transformer).
2. **Phân tích và thiết kế hệ thống:** Mô hình hóa luồng xử lý từ video đầu vào đến dashboard, thiết kế tách luồng thu hình – suy luận – mã hóa clip và kiến trúc tầng giải mã bảo toàn.
3. **Thực nghiệm và đối chứng:** Chia tập train/val/test nghiêm ngặt theo thời gian, chạy đa seed (42–44), đo lường bằng các chỉ số chuẩn (mAP, FPS, P95, MAE, RMSE, Bias, Within-1).

## 1.5 Cơ sở khoa học, thực tiễn và tính mới của đề tài

### 1.5.1 Cơ sở khoa học
- **Thị giác máy tính:** YOLOv8s phát hiện đối tượng một giai đoạn, ByteTrack liên kết cả hộp điểm cao và điểm thấp để giảm đứt vết khi xe bị che khuất.
- **Dự báo bảo toàn & tuổi lưu:** Thay vì dự báo trực tiếp số xe hiện diện (dễ vi phạm cân bằng vật lý khi lưu lượng thay đổi), `ConDwell-GRU` khởi tạo trạng thái xe đang có mặt theo `hướng vào × tuổi lưu` (ước lượng bằng Kaplan-Meier), dự báo lượt vào và cập nhật qua tầng giải mã khả vi 90 bước × 2 giây bảo đảm $N_{k+1} = N_k + A_k - D_k$.

### 1.5.2 Cơ sở thực tiễn
Hệ thống cần dự báo trước xu hướng tích tụ xe tại nút giao trong 3 phút tới, đồng thời tự động lọc và lưu clip các ca đi ngược chiều thay vì phải rà soát thủ công toàn bộ video.

### 1.5.3 Tính mới và đóng góp
1. Tích hợp hoàn chỉnh pipeline **CV + Tracking + Cảnh báo + Dự báo bảo toàn** trong cùng một hệ thống.
2. Đề xuất **`ConDwell-GRU`**: kết hợp trạng thái **hướng vào × tuổi lưu** khởi tạo từ dữ liệu quan sát tại $t_0$, tầng giải mã bảo toàn khả vi 90 bước × 2s (sinh đồng bộ 3 đầu ra: Hiện diện, Lượt vào, Lượt ra) và hiệu chỉnh lượt vào nhân quả (50/50 + EMA trễ 3 phút).

## 1.6 Thời gian thực hiện và phân công

*Bảng 1.2. Kế hoạch thực hiện và phân công công việc theo tuần.*

| Tuần | Thành viên A (CV / Tracking) | Thành viên B (Time-Series / Dashboard) | Mốc bàn giao |
| :-: | --- | --- | --- |
| 1 | Chuẩn hóa dữ liệu và huấn luyện YOLOv8s | Dựng dashboard và luồng nhận video | Mô hình 4 lớp & dashboard cơ bản |
| 2 | Tích hợp ByteTrack và đếm qua vạch | Tính số xe theo vùng và phân tích CSV | Video gắn ID và số đếm |
| 3 | Xây dựng luật đi ngược chiều | Thử nghiệm baseline và GRU cơ sở | Cảnh báo thử & dự báo sơ bộ |
| 4 | Lọc nhiễu quỹ đạo & đối chiếu ca ngược chiều | Thiết kế `ConDwell-GRU` & tích hợp hệ thống | Demo tích hợp |
| 5 | Đo PyTorch và TensorRT FP16 cho YOLO | Benchmark đa tập (pNEUMA, SinD, Waterloo, FLUID, SUMO) | Bảng hiệu năng thiết bị & đa tập |
| 6 | Bổ sung nhãn tracking & đối chiếu đếm tay | Benchmark 3 video 2h & đối chứng 4 model bảo toàn 2021–2026 | Bộ kết quả định lượng hoàn chỉnh |
| 7 | Hoàn thiện báo cáo phần CV | Hoàn thiện báo cáo phần Time-Series & tổng hợp | Slide & Báo cáo KLTN hoàn chỉnh |

## 1.7 Sản phẩm của đề tài
1. Nguyên mẫu hệ thống giám sát giao thông và dashboard hiển thị.
2. Mã nguồn pipeline CV/Tracking, mô hình `ConDwell-GRU` và bộ script benchmark tái lập.
3. Dữ liệu đầu ra theo phiên (`telemetry.jsonl`, `violations.csv`, clip H.264, `trajectories.csv`, `minute_series.csv`).
4. Báo cáo Đồ án Tốt nghiệp hoàn chỉnh và bộ kết quả thực nghiệm.

## 1.8 Nội dung của báo cáo
Báo cáo gồm 5 chương: Chương 1 (Mở đầu), Chương 2 (Cơ sở lý thuyết), Chương 3 (Phương pháp nghiên cứu và Thiết kế hệ thống), Chương 4 (Kết quả thực nghiệm và Thảo luận), Chương 5 (Kết luận và đề xuất).

## 1.9 Tổng kết chương
Chương 1 đã trình bày bối cảnh thực tiễn và các thách thức đặc thù của dòng giao thông hỗn hợp tại các nút giao đô thị Việt Nam, nơi tỷ trọng xe máy cao và hiện tượng che khuất thường xuyên làm suy giảm độ chính xác của các phương pháp giám sát truyền thống. Từ đó, đề tài xác định rõ hai bài toán trọng tâm mang tính bổ trợ lẫn nhau: (1) phát hiện phương tiện, theo vết đa đối tượng và cảnh báo hành vi đi ngược chiều theo thời gian thực kèm clip bằng chứng, và (2) dự báo số xe hiện diện tại nút giao trong chân trời 180 giây bằng kiến trúc bảo toàn **`ConDwell-GRU`**.

Trên cơ sở đó, chương đã cụ thể hóa 5 câu hỏi nghiên cứu (`RQ1–RQ5`) gắn với yêu cầu bằng chứng định lượng, xác định rõ đối tượng, phạm vi dữ liệu (từ camera thực 2 giờ đến các tập quỹ đạo quốc tế và mô phỏng SUMO), phương pháp nghiên cứu thực nghiệm cũng như kế hoạch phân công thực hiện trong 7 tuần. Đây là khung định hướng xuyên suốt làm tiền đề cho việc xây dựng cơ sở lý thuyết ở Chương 2.

---

# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT

## 2.1 Tổng quan lĩnh vực và đặc thù bài toán

### 2.1.1 Giám sát giao thông thông minh dựa trên thị giác máy tính
Hệ thống giao thông thông minh (ITS) dựa trên thị giác máy tính sử dụng camera cố định để khai thác đồng thời nhiều lớp thông tin ngữ nghĩa: phân loại phương tiện, theo dõi quỹ đạo từng đối tượng theo thời gian, đếm lưu lượng qua vạch biên, đo số xe hiện diện theo vùng quan sát (ROI) và phát hiện hành vi bất thường như đi ngược chiều. So với cảm biến vòng từ hoặc radar truyền thống, giải pháp camera có chi phí triển khai thấp, dễ bảo trì và cung cấp trực tiếp bằng chứng hình ảnh phục vụ hậu kiểm.

### 2.1.2 Đặc thù giao thông hỗn hợp tại Việt Nam
Dòng giao thông đô thị tại Việt Nam có tỷ trọng xe máy chiếm đa số, mật độ cao tại nút giao, khoảng cách giữa các phương tiện nhỏ và thường xuyên xảy ra hiện tượng che khuất lẫn nhau hoặc di chuyển không tuân thủ chặt vạch kẻ làn. Điều này tạo ra hai thách thức kỹ thuật trực tiếp: (1) bộ theo dõi đa đối tượng dễ bị đứt vết hoặc hoán đổi định danh (ID switch) khi xe bị che khuất tạm thời, và (2) thời gian lưu (dwell time) của phương tiện trong nút giao biến thiên mạnh theo khung giờ và pha đèn, đòi hỏi mô hình dự báo phải nắm bắt được phân bố tuổi lưu thực tế thay vì chỉ dựa vào chuỗi tổng đếm quá khứ.

## 2.2 Cơ sở lý thuyết hệ thống đề xuất

### 2.2.1 Phát hiện phương tiện với YOLOv8s và tối ưu TensorRT FP16
**YOLOv8s** là kiến trúc phát hiện đối tượng một giai đoạn (one-stage, anchor-free) gồm ba phần: Backbone sử dụng các khối **C2f** (Cross Stage Partial với 2 tích chập) giúp giàu luồng gradient, Neck kết hợp **PANet** (Path Aggregation Network) để trộn đặc trưng đa tỷ lệ cho cả xe máy kích thước nhỏ lẫn xe buýt/xe tải kích thước lớn, và Head tách nhánh phân loại – hồi quy hộp bao (decoupled head). Mức độ trùng khớp giữa hộp dự đoán $B$ và hộp nhãn chuẩn $G$ được đánh giá bằng chỉ số IoU:

$$\text{IoU}(B, G) = \frac{\text{diện tích}(B \cap G)}{\text{diện tích}(B \cup G)}$$

Trong đó:
- $B$ và $G$ lần lượt là hộp bao dự đoán (predicted bounding box) của mô hình và hộp bao nhãn chuẩn (ground-truth box),
- $B \cap G$ là phần diện tích giao nhau và $B \cup G$ là phần diện tích hợp của hai hộp bao,
- Giá trị $\text{IoU} \in [0, 1]$, càng gần $1$ thì vị trí dự đoán càng khớp với thực tế. Chỉ số này vừa dùng để loại bỏ hộp trùng lặp trong bước **NMS**, vừa làm ngưỡng đánh giá độ chính xác `mAP@0.5` ($\text{IoU} \ge 0,5$) và `mAP@0.5:0.95`.
- **Vị trí áp dụng trong hệ thống:** Tầng hậu xử lý **NMS** và hàm mất mát **CIoU** của **YOLOv8s**, đồng thời dùng trong ma trận chi phí $d_{i,j} = 1 - \text{IoU}$ ở vòng ghép cặp **ByteTrack**.
- **Ý nghĩa:** Đo độ chồng lấn hình học giữa hai hộp bao để loại bỏ khung trùng lặp, huấn luyện định vị chính xác và ghép nối đúng ID phương tiện giữa các khung hình liên tiếp.

Trong quá trình huấn luyện, YOLOv8s tối ưu đồng thời hàm mất mát phân loại (Binary Cross-Entropy) và hàm mất mát định vị hộp bao kết hợp **CIoU** (Complete IoU, xét cả tâm, tỷ lệ khung hình và độ chồng lấn) cùng **DFL** (Distribution Focal Loss). Khi suy luận, các hộp dư thừa được loại bỏ bằng **NMS** (Non-Maximum Suppression). Để đạt tốc độ thời gian thực trên GPU, mô hình được biên dịch sang **TensorRT FP16** (độ chính xác bán phần 16-bit), giúp hợp nhất lớp (layer fusion), giảm dung lượng băng thông bộ nhớ và tăng thông lượng khung hình lên 106,7 FPS trên RTX 5060.

### 2.2.2 Theo dõi đa đối tượng với ByteTrack
**ByteTrack** giải quyết bài toán duy trì mã định danh (track ID) liên tục qua các khung hình bằng phương pháp **BYTE** (liên kết mọi hộp phát hiện theo hai vòng):
1. **Dự đoán chuyển động:** Sử dụng bộ lọc Kalman (Kalman Filter) để ước lượng vị trí hộp bao $\hat{B}_j$ ở khung hình hiện tại từ quỹ đạo quá khứ.
2. **Ghép cặp vòng 1 (hộp điểm cao):** Các hộp phát hiện có độ tin cậy cao ($\ge \tau_{\text{high}}$) được ghép với các track đang hoạt động bằng thuật toán Hungarian dựa trên ma trận chi phí $d_{i,j} = 1 - \text{IoU}(B_i, \hat{B}_j)$.
3. **Ghép cặp vòng 2 (hộp điểm thấp):** Thay vì loại bỏ các hộp có độ tin cậy thấp ($\tau_{\text{low}} \le s < \tau_{\text{high}}$) thường xuất hiện khi xe máy/ô tô bị che khuất một phần, ByteTrack tiếp tục ghép chúng với các track chưa khớp ở vòng 1. Cơ chế này giúp giảm đáng kể tình trạng mất dấu và đứt đoạn quỹ đạo trong dòng xe đông đúc.

### 2.2.3 Phân tích quỹ đạo và phát hiện đi ngược chiều
Với mỗi đối tượng $i$ được ByteTrack duy trì ID, hệ thống lấy **trung điểm cạnh dưới hộp bao** làm điểm đại diện $P_i(t) = \left(\frac{x_{\min} + x_{\max}}{2},\, y_{\max}\right)$ nhằm bám sát vị trí tiếp xúc mặt đường và giảm sai số phối cảnh. Khi đối tượng di chuyển qua cửa sổ thời gian $\Delta t$, vector chuyển động $\mathbf{v}_i = P_i(t) - P_i(t - \Delta t)$ được đối chiếu với vector hướng lưu thông hợp lệ $\mathbf{u}$ đã cấu hình cho từng vùng/làn. Góc lệch hướng $\theta$ được xác định theo tích vô hướng:

$$\theta = \arccos\left(\frac{\mathbf{v}_i \cdot \mathbf{u}}{\|\mathbf{v}_i\|\,\|\mathbf{u}\|}\right)$$

Trong đó $\mathbf{v}_i$ là vector dịch chuyển thực tế của đối tượng $i$ trong cửa sổ $\Delta t$, $\mathbf{u}$ là vector đơn vị biểu diễn hướng lưu thông hợp lệ của làn/vùng, $\mathbf{v}_i \cdot \mathbf{u}$ là tích vô hướng và $\|\mathbf{v}_i\|, \|\mathbf{u}\|$ là chuẩn Euclid (độ dài) tương ứng. Khi xe đi đúng chiều thì $\theta \approx 0^\circ$, còn khi xe đi ngược chiều hoàn toàn thì $\theta \approx 180^\circ$.

Trong cài đặt thực tế theo vùng, để tránh sai số ở vùng biên của hàm $\arccos$ và tối ưu tốc độ tính toán, hệ thống xét trực tiếp giá trị cosin góc lệch:

$$\cos\theta = \frac{\mathbf{v}_i \cdot \mathbf{u}}{\|\mathbf{v}_i\|\,\|\mathbf{u}\|}$$

Giá trị $\cos\theta \approx +1$ ứng với chuyển động đúng chiều và $\cos\theta \approx -1$ ứng với chuyển động ngược chiều hoàn toàn.
- **Vị trí áp dụng trong hệ thống:** **Nhánh phân tích quỹ đạo & phát hiện đi ngược chiều** (chạy sau ByteTrack trên từng `track_id`).
- **Ý nghĩa:** Lượng hóa mức độ lệch hướng di chuyển của phương tiện so với chiều lưu thông hợp lệ của làn, giúp phân biệt xe đi ngược chiều thực sự với xe đổi làn hoặc quay đầu nhẹ.

Để tránh báo động giả do rung lắc hộp bao khi xe đứng yên hoặc quay đầu nhẹ, hệ thống áp dụng bộ điều kiện lọc đa tầng: (1) tốc độ dịch chuyển $\|\mathbf{v}_i\|$ phải vượt ngưỡng tối thiểu, (2) góc lệch khởi phát đạt $\theta \ge 165^\circ$ (hoặc $\cos\theta < -0,85$), và (3) trạng thái ngược chiều duy trì góc $\theta \ge 135^\circ$ liên tục tối thiểu $0,6\text{ giây}$. Khi thỏa mãn, sự kiện được ghi nhận vào `violations.csv` và kích hoạt luồng mã hóa cắt lưu clip bằng chứng H.264.

### 2.2.4 Nền tảng toán học của mô hình dự báo `ConDwell-GRU`
Để dự báo số xe hiện diện trung bình tại nút giao trong chân trời 180 giây tới (cho toàn nút và từng hướng vào $g \in \{1..G\}$) từ tối đa 15 phút lịch sử, đề tài đề xuất kiến trúc **`ConDwell-GRU`** (*Conservative Dwell-Age GRU with Causal Feedback*). Kiến trúc gồm bốn khối toán học liên kết chặt chẽ:

**1. Bộ mã hóa GRU nhẹ dự báo lượt vào (1.972–2.249 tham số):**
Chuỗi đầu vào 15 phút $\mathbf{X} \in \mathbb{R}^{15 \times F}$ (gồm các đặc trưng hiện diện, lượt vào, lượt ra theo nhóm nguồn) được chuẩn hóa theo kênh $\tilde{\mathbf{x}}_t = (\mathbf{x}_t - \mu) / \sigma$ và đưa qua mạng GRU 1 lớp (`hidden = 16`). Tại mỗi bước phút $t \in \{1..15\}$, tế bào GRU cập nhật trạng thái ẩn $\mathbf{h}_t \in \mathbb{R}^{16}$ qua hai cổng: cổng cập nhật $\mathbf{z}_t$ và cổng đặt lại $\mathbf{r}_t$:

Đầu tiên, **cổng cập nhật (update gate)** $\mathbf{z}_t$ quyết định tỷ lệ giữ lại trạng thái ẩn cũ so với việc tiếp nhận thông tin mới tại bước $t$:

$$\mathbf{z}_t = \sigma(\mathbf{W}_z \tilde{\mathbf{x}}_t + \mathbf{U}_z \mathbf{h}_{t-1} + \mathbf{b}_z)$$

trong đó $\tilde{\mathbf{x}}_t \in \mathbb{R}^{F}$ là vector đặc trưng đầu vào đã chuẩn hóa tại phút $t$, $\mathbf{h}_{t-1} \in \mathbb{R}^{16}$ là trạng thái ẩn bước trước, $\mathbf{W}_z, \mathbf{U}_z, \mathbf{b}_z$ là trọng số và độ chệch học được, còn $\sigma(\cdot)$ là hàm sigmoid đưa đầu ra về khoảng $(0, 1)$.

Tiếp theo, **cổng đặt lại (reset gate)** $\mathbf{r}_t$ điều chỉnh mức độ quên trạng thái quá khứ $\mathbf{h}_{t-1}$ khi lưu lượng giao thông thay đổi đột ngột:

$$\mathbf{r}_t = \sigma(\mathbf{W}_r \tilde{\mathbf{x}}_t + \mathbf{U}_r \mathbf{h}_{t-1} + \mathbf{b}_r)$$

trong đó $\mathbf{W}_r, \mathbf{U}_r, \mathbf{b}_r$ là các tham số học được của cổng đặt lại. Khi phần tử của $\mathbf{r}_t$ tiến về $0$, mạng sẽ chủ yếu dựa vào đặc trưng hiện tại $\tilde{\mathbf{x}}_t$.

Từ cổng đặt lại, tế bào GRU tính **trạng thái ứng viên (candidate hidden state)** $\tilde{\mathbf{h}}_t$ mang thông tin mới nhất ở phút $t$:

$$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_h \tilde{\mathbf{x}}_t + \mathbf{U}_h (\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_h)$$

trong đó $\tanh(\cdot)$ đưa giá trị về $(-1, 1)$, $\odot$ là phép nhân từng phần tử (Hadamard), và $\mathbf{W}_h, \mathbf{U}_h, \mathbf{b}_h$ là trọng số của nhánh ứng viên.

Cuối cùng, **trạng thái ẩn hiện tại** $\mathbf{h}_t \in \mathbb{R}^{16}$ được tính cụ thể cho từng chiều $j \in \{1..16\}$ qua ba bước cộng gộp giữa thông tin cũ và thông tin mới:

- Bước 1 (tính phần thông tin cũ được giữ lại ở chiều $j$):

$$h_{t,j}^{\text{cũ}} = (1 - z_{t,j}) \cdot h_{t-1,j}$$

- Bước 2 (tính phần thông tin mới nạp từ trạng thái ứng viên ở chiều $j$):

$$h_{t,j}^{\text{mới}} = z_{t,j} \cdot \tilde{h}_{t,j}$$

- Bước 3 (cộng hai thành phần để thu được trạng thái ẩn tại bước $t$):

$$h_{t,j} = h_{t,j}^{\text{cũ}} + h_{t,j}^{\text{mới}}$$

Ví dụ, nếu cổng cập nhật tại một chiều có giá trị $z_{t,j} = 0,2$, mạng sẽ giữ lại $80\%$ trạng thái lịch sử $h_{t-1,j}$ và tiếp nhận $20\%$ thông tin mới $\tilde{h}_{t,j}$, giúp thông tin lưu lượng quá khứ không bị mất đột ngột qua chuỗi 15 phút.

Từ trạng thái ẩn cuối cùng $\mathbf{h}_{15}$ (sau khi duyệt hết 15 phút lịch sử), lượt vào dự báo cho từng phút tương lai $m \in \{1, 2, 3\}$ và từng hướng nguồn $g \in \{1..G\}$ được tính cụ thể qua ba bước:

- Bước 1 (chiếu tuyến tính từ 16 chiều trạng thái ẩn sang giá trị thô $u_{m,g}$):

$$u_{m,g} = \sum_{j=1}^{16} w_{m,g,j} \cdot h_{15,j} + b_{m,g}$$

- Bước 2 (đưa $u_{m,g}$ về miền dương trơn bằng hàm `Softplus` để tránh giá trị âm và tránh chết gradient):

$$p_{m,g} = \ln(1 + e^{u_{m,g}})$$

- Bước 3 (quy đổi về đơn vị lượt xe mỗi phút bằng hệ số thang đo dữ liệu huấn luyện $\text{arrival\_scale}$):

$$A_{\text{gru}}(m, g) = p_{m,g} \cdot \text{arrival\_scale}$$

Tập hợp toàn bộ các giá trị $A_{\text{gru}}(m, g)$ cho 3 phút tới và $G$ hướng nguồn tạo thành ma trận lượt vào dự báo $\mathbf{A}_{\text{gru}}$ kích thước $3 \times G$.
- **Vị trí áp dụng trong mô hình:** **Bộ mã hóa lượt vào (GRU Encoder + Linear/Softplus Head)** — tầng đầu tiên của `ConDwell-GRU`.
- **Ý nghĩa:** Nén chuỗi lịch sử 15 phút thành trạng thái ẩn 16 chiều để dự báo lượt xe sắp đi vào từng nhánh nguồn trong 3 phút tới, luôn bảo đảm giá trị không âm.

**2. Mô hình tuổi lưu Kaplan-Meier (`DwellModel`) và khởi tạo trạng thái tại $t_0$:**
Trên tập huấn luyện, với mỗi hướng nguồn $g$, thay vì giả định một phân bố tham số cố định, thời gian lưu của các phương tiện được ước lượng trực tiếp theo từng mốc tuổi rời rạc $t_k$ (31 ô tuổi bước 2 giây, từ `0s` đến `>= 60s`) theo thuật toán **Kaplan-Meier** gồm ba bước:

- Bước 1 (tính tỷ lệ xe rời nút tại mốc tuổi $t_k$, gọi là xác suất rời `hazard`):

$$h_g(k) = \frac{d_{g,k}}{n_{g,k}}$$

trong đó $d_{g,k}$ là số xe rời khỏi nút giao tại đúng mốc tuổi $t_k$, còn $n_{g,k}$ là tổng số xe còn đang ở trong nút ngay trước mốc $t_k$ (tập rủi ro).

- Bước 2 (tính tỷ lệ xe còn tiếp tục ở lại trong nút sau mốc tuổi $t_k$):

$$r_g(k) = 1 - h_g(k)$$

- Bước 3 (nhân dồn xác suất sống sót qua từng mốc tuổi, khởi tạo $\hat{S}_g(0) = 1$):

$$\hat{S}_g(t_k) = \hat{S}_g(t_{k-1}) \cdot r_g(k)$$

Ví dụ, nếu có $n_{g,1} = 100$ xe ở trong nút ngay trước mốc $2\text{ s}$ và $d_{g,1} = 10$ xe rời đi ở mốc này, ta có $h_g(1) = 10 / 100 = 0,1$, tỷ lệ ở lại $r_g(1) = 0,9$ và xác suất một xe còn hiện diện sau $2\text{ s}$ là $\hat{S}_g(2\text{ s}) = 1,0 \cdot 0,9 = 0,9$. Cách tính nhân dồn theo từng mốc này xử lý chính xác dữ liệu **kiểm duyệt phải** (right-censored) khi xe vẫn còn trong nút lúc kết thúc phiên hoặc bị mất dấu. Từ đường cong sống sót $\hat{S}_g(t_k)$, mô hình thu được vector `hazard` cố định $h_g \in [0, 1]^{31}$ (không cập nhật gradient để tránh quá khớp) và thời gian lưu trung bình $\tau_g = \sum_{k=0}^{30} \hat{S}_g(t_k) \cdot 2\text{ s}$. Tại thời điểm dự báo $t_0$, toàn bộ xe đang có mặt được phân bổ vào ma trận trạng thái khởi tạo $\mathbf{S}_0 \in \mathbb{R}^{G \times 31}$ theo đúng tuổi lưu đã ở trong nút.
- **Vị trí áp dụng trong mô hình:** Khối **`DwellModel.fit`** (ước lượng một lần trên tập huấn luyện) để tạo vector `hazard` cố định và thời gian lưu trung bình $\tau_g$ cấp cho tầng giải mã và khối hiệu chỉnh EMA.
- **Ý nghĩa:** Mô hình hóa xác suất xe rời nút theo từng độ tuổi lưu mà không bị thiên lệch bởi các xe còn đang ở trong nút hoặc bị mất dấu (kiểm duyệt phải).

**3. Hiệu chỉnh lượt vào nhân quả (Causal Arrival Calibration):**
Nhằm thích nghi nhanh khi lưu lượng thực tế dịch chuyển so với tập huấn luyện mà không cần huấn luyện lại mạng, `ConDwell-GRU` hiệu chỉnh $\mathbf{A}_{\text{gru}}$ bằng hai thành phần hoàn toàn nhân quả:
- **Trộn 50/50 với lượt vào 3 phút gần nhất $\mathbf{A}_{3m}$:** $\Delta \mathbf{A}_{\text{blend}} = 0,5 \cdot (\mathbf{A}_{3m} - \mathbf{A}_{\text{gru}})$, giúp kéo dự báo của GRU về gần mức lưu lượng thực tế vừa quan sát được.
- **Phản hồi EMA nhân quả trễ 3 phút (`decay = 0,3`, `gain = 1,0`):** Chỉ sau khi chân trời 180 giây của mốc $m-3$ hoàn tất và có nhãn thực đo, sai số hiện diện $e_{\text{lag}} = N_{\text{thực}}(m-3) - N_{\text{dự\_báo}}(m-3)$ được cập nhật vào trung bình trượt hàm mũ (EMA) và quy đổi sang lượng điều chỉnh lượt vào qua thời gian lưu trung bình $\tau_g$: $\Delta \mathbf{A}_{\text{ema}} = \text{gain} \cdot \text{EMA}(e_{\text{lag}}) / \tau_g$. Phép chia cho $\tau_g$ xuất phát từ định luật Little ($N = \lambda \cdot \tau$): để bù một sai số $\Delta N$ xe hiện diện, lưu lượng vào cần điều chỉnh một lượng $\Delta \lambda = \Delta N / \tau_g$.

Tổng lượt vào đã hiệu chỉnh $\mathbf{A}_{\text{cal}} = \max(0, \mathbf{A}_{\text{gru}} + \Delta \mathbf{A}_{\text{blend}} + \Delta \mathbf{A}_{\text{ema}})$ được chặn dưới tại $0$ để bảo đảm tính không âm vật lý, sau đó rải đều từ đơn vị phút sang 90 bước × 2 giây ($\mathbf{A}_k = \mathbf{A}_{\text{cal}} / 30$, vì mỗi phút gồm 30 bước 2 giây).
- **Vị trí áp dụng trong mô hình:** **Khối hiệu chỉnh nhân quả (Causal Arrival Calibration)** — nằm ngay giữa đầu ra GRU Encoder ($\mathbf{A}_{\text{gru}}$) và đầu vào tầng giải mã bảo toàn (`decode_visits`).
- **Ý nghĩa:** Kéo dự báo lưu lượng vào bám sát biến động thực tế (khi giờ cao điểm/thấp điểm đổi đột ngột) mà không cần huấn luyện lại mạng và không gây rò rỉ dữ liệu tương lai.

**4. Tầng giải mã bảo toàn khả vi (`decode_visits`, 90 bước × 2 giây):**
Ở mỗi bước $k \in \{0..89\}$ (ứng với 2 giây), hệ thống giữ lại các xe cũ theo tỷ lệ `retention = 1 - hazard`, tính phần xe mới vào còn lại sau nửa bước `half_step` (tính trong miền log để tránh gradient NaN), rồi cập nhật lượt ra $\mathbf{D}_k$, hiện diện trung bình $\text{occ}_k$ và dịch chuyển các ô tuổi sang $\mathbf{S}_{k+1}$:

Thứ nhất, lượng xe cũ đang có trong nút còn ở lại sau bước $k$ được xác định từ ma trận trạng thái $\mathbf{S}_k \in \mathbb{R}^{G \times 31}$ và vector xác suất rời nút $\mathbf{h} \in [0, 1]^{31}$:

$$\text{remaining}_k = \mathbf{S}_k \odot (1 - \mathbf{h})$$

Thứ hai, đối với lượng xe mới đi vào trong bước $k$ là $\mathbf{A}_k$, phần xe còn ở lại cuối bước được tính qua hệ số nửa bước $\text{half\_step}$ (tính trong miền log để tránh bất ổn số học/NaN khi lan truyền ngược):

$$\text{new\_rem}_k = \mathbf{A}_k \cdot \text{half\_step}$$

Thứ ba, tổng lượt xe rời nút $\mathbf{D}_k$ trong bước $k$ bằng tổng số xe cũ rời khỏi các ô tuổi cộng với phần xe mới vào rời nút ngay trong bước đó:

$$\mathbf{D}_k = \sum_{\text{tuổi}} (\mathbf{S}_k - \text{remaining}_k) + (\mathbf{A}_k - \text{new\_rem}_k)$$

Thứ tư, ma trận trạng thái ở bước kế tiếp $\mathbf{S}_{k+1}$ được cập nhật bằng cách đưa $\text{new\_rem}_k$ vào ô tuổi đầu tiên (`0–2s`), dịch toàn bộ các ô tuổi cũ lên 1 bước (2 giây) và gộp hai ô cuối (`58–60s` và `>= 60s`) vào ô `>= 60s` để giữ nguyên kích thước 31 ô:

$$\mathbf{S}_{k+1} = \big[\text{new\_rem}_k,\, \text{remaining}_k[:, :-2],\, \text{remaining}_k[:, -2] + \text{remaining}_k[:, -1]\big]$$

Cấu trúc này bảo đảm nghiêm ngặt định luật bảo toàn số xe ở mọi bước thời gian:

$$N_{k+1} = N_k + A_k - D_k$$

trong đó $N_k = \sum \mathbf{S}_k$ là tổng số xe hiện diện tại bước $k$, $A_k$ là tổng lượt vào và $D_k$ là tổng lượt ra trong bước $k$, bảo đảm không có xe nào tự sinh ra hoặc biến mất ngoài luồng vào–ra.
- **Vị trí áp dụng trong mô hình:** **Tầng giải mã bảo toàn khả vi (`decode_visits`)** — tầng cuối cùng của `ConDwell-GRU`, lặp 90 bước × 2 giây để xuất đồng bộ Hiện diện, Lượt vào và Lượt ra 180 giây.
- **Ý nghĩa:** Mô phỏng trực tiếp dòng xe ra–vào theo tuổi lưu thực tế tại $t_0$ và cưỡng chế định luật bảo toàn số xe ở mọi bước, triệt tiêu sai số trôi tích lũy của các mạng dự báo trực tiếp.

Cả ba đầu ra nhất quán (Hiện diện 180s, Lượt vào 180s, Lượt ra 180s) cùng tham gia hàm mất mát khi huấn luyện, giúp mạng học đúng động lực lưu lượng mà vẫn giữ cân bằng vật lý.

## 2.3 Các mô hình đối chứng sử dụng trong Chương 4 và tiêu chí đánh giá

### 2.3.1 Các nhóm mô hình đối chứng
Để đánh giá khách quan hiệu quả của `ConDwell-GRU` trong Chương 4, đề tài đối chứng trực tiếp với ba nhóm mô hình học sâu sau:
1. **Mạng hồi quy và chú ý chuỗi thời gian chuẩn:** Gồm `current` (GRU 1 lớp `hidden = 32` + MLP 2 lớp, 4.965 tham số dự báo trực tiếp hiện diện), `Stacked GRU`, `Stacked LSTM`, `BiLSTM` và biến thể `Cell Transformer` rút gọn (`cell-transformer-inspired`, lấy ý tưởng từ kiến trúc CeT dùng encoder attention trên chuỗi số xe).
2. **Các mô hình dự báo chuỗi thời gian độc lập gần đây (2023–2026):** Gồm **DLinear** (Zeng et al., AAAI 2023), **PatchTST** (Nie et al., ICLR 2023), **iTransformer** (Liu et al., ICLR 2024), **TimeMixer** (Wang et al., ICLR 2024), **TITAN** (ICLR 2025 — tổ hợp chuyên gia dị thể MoE) và **DTAF** (AAAI 2026 — ổn định hóa miền thời gian kết hợp vi phân tần số), đều được huấn luyện trực tiếp trên cùng dữ liệu của đề tài.
3. **Các mô hình bảo toàn khối lượng trong tài liệu (2021–2026):** Gồm `MC-LSTM (2021)` (dùng ma trận phân phối lại bảo toàn khối lượng), `MC-LSTM-DS (2024)` (hai trạng thái bảo toàn nhanh/chậm), `MCR-LSTM (2025)` (nới lỏng ràng buộc bảo toàn bằng hệ số rò/bù) và `CLINN-GRU (2025)` (mạng hồi quy bảo toàn liên tục trên nền GRU).

*Bảng 2.1. Tổng hợp các hướng tiếp cận liên quan và khoảng trống nghiên cứu.*

| Hướng tiếp cận | Đại diện tiêu biểu | Ưu điểm | Hạn chế / Khoảng trống đề tài xử lý |
| --- | --- | --- | --- |
| Phát hiện & theo vết | YOLOv8s + ByteTrack | Nhanh, xử lý tốt hộp điểm thấp khi che khuất | Dễ hoán đổi ID trên dòng xe máy dày đặc tại Việt Nam |
| Dự báo chuỗi thời gian chuẩn | GRU gốc, Stacked GRU/LSTM, BiLSTM, CeT rút gọn | Học tốt quan hệ phi tuyến | Không bảo toàn số xe, sai số lớn khi phân phối dịch chuyển |
| Mô hình chuỗi thời gian gần đây (2023–2026) | DLinear/PatchTST (2023), iTransformer/TimeMixer (2024), TITAN (2025), DTAF (2026) | Phân rã đa thang, MoE, ổn định hóa tần số | Thiếu ràng buộc bảo toàn số xe và tuổi lưu tại $t_0$ |
| Mạng bảo toàn khối lượng | MC-LSTM (2021), MC-LSTM-DS (2024), MCR-LSTM (2025), CLINN-GRU (2025) | Bảo toàn tổng khối lượng theo bước thời gian | Thiếu cấu trúc **tuổi lưu tại $t_0$** và **hiệu chỉnh lượt vào nhân quả** |
| **Đề xuất (`ConDwell-GRU`)** | **ConDwell-GRU (GRU + Kaplan-Meier + Causal EMA)** | **Nhẹ (1.972 tham số), bảo toàn tuyệt đối, dùng tuổi lưu thực tại $t_0$** | **Vòng giải mã 90 bước làm P50 CPU (~9,2 ms) chậm hơn GRU thuần (~0,9 ms)** |

### 2.3.2 Tiêu chí và độ đo đánh giá
- **Phát hiện & Theo vết:** Sử dụng `Precision`, `Recall`, `F1-score`, `mAP@0.5`, `mAP@0.5:0.95`, cùng các chỉ số theo dõi đa đối tượng (`MOTA`, `MOTP`, `IDF1`).
- **Dự báo hiện diện nút giao:** Với $M$ mốc kiểm thử, giá trị thực đo $y_i$ và giá trị dự báo $\hat{y}_i$ tại mốc $i$, đề tài sử dụng ba độ đo sai số chính sau:

  **Sai số tuyệt đối trung bình (MAE):** đo độ lệch tuyệt đối trung bình theo đúng đơn vị số xe, ít nhạy với các điểm ngoại lệ và được chọn làm chỉ tiêu đánh giá chính:

  $$\text{MAE} = \frac{1}{M}\sum_{i=1}^M |\hat{y}_i - y_i|$$

  **Căn bậc hai sai số bình phương trung bình (RMSE):** bình phương sai số trước khi lấy trung bình nên phạt nặng hơn các mốc dự báo lệch lớn đột biến:

  $$\text{RMSE} = \sqrt{\frac{1}{M}\sum_{i=1}^M (\hat{y}_i - y_i)^2}$$

  **Độ lệch có dấu trung bình (Bias):** cho biết mô hình có xu hướng dự báo thừa hệ thống ($\text{Bias} > 0$) hay dự báo thiếu hệ thống ($\text{Bias} < 0$):

  $$\text{Bias} = \frac{1}{M}\sum_{i=1}^M (\hat{y}_i - y_i)$$

  Ngoài ra, đề tài báo cáo thêm tỷ lệ `Within-1` (phần trăm mốc có $|\hat{y}_i - y_i| \le 1$ xe) và độ trễ suy luận CPU đơn luồng (`P50 / P95 ms`).
  - **Vị trí áp dụng trong hệ thống:** **Khối đánh giá thực nghiệm (Chương 4)** dùng để chấm điểm và so sánh `ConDwell-GRU` với tất cả các mô hình đối chứng.
  - **Ý nghĩa:** Đánh giá toàn diện độ chính xác trung bình (MAE), mức độ nhạy với sai số lớn đột biến (RMSE) và xu hướng lệch hệ thống (Bias).

## 2.4 Tổng kết chương
Chương 2 đã hệ thống hóa toàn bộ nền tảng lý thuyết phục vụ cả hai nhánh kỹ thuật của đề tài. Ở nhánh thị giác máy tính, chương trình bày cơ sở của **YOLOv8s** (tối ưu **TensorRT FP16**), thuật toán ghép cặp hai vòng **ByteTrack** giúp giảm đứt đoạn quỹ đạo khi xe máy bị che khuất, cùng phương pháp hình học vector xác định hành vi đi ngược chiều dựa trên góc lệch $\theta$ và bộ lọc duy trì thời gian nhằm hạn chế báo động giả.

Ở nhánh dự báo chuỗi thời gian, chương đã xây dựng đầy đủ nền tảng toán học cho mô hình đề xuất **`ConDwell-GRU`**, bao gồm: bộ mã hóa GRU nhẹ dự báo lượt vào, ước lượng hàm sống sót phi tham số **Kaplan-Meier** xử lý dữ liệu kiểm duyệt phải để khởi tạo trạng thái tuổi lưu tại $t_0$, khối hiệu chỉnh lượt vào nhân quả (trộn 50/50 + phản hồi EMA trễ 3 phút theo định luật Little), và tầng giải mã bảo toàn khả vi 90 bước × 2 giây bảo đảm $N_{k+1} = N_k + A_k - D_k$. Đồng thời, chương cũng xác lập 3 nhóm mô hình đối chứng giai đoạn 2021–2026 và hệ thống độ đo định lượng làm cơ sở cho thiết kế và thực nghiệm ở Chương 3 và Chương 4.

---

# CHƯƠNG 3: PHƯƠNG PHÁP NGHIÊN CỨU VÀ THIẾT KẾ HỆ THỐNG

## 3.1 Khái quát bài toán và lý thuyết dòng giao thông
Trong bài toán giám sát nút giao đô thị, cần phân biệt rõ hai đại lượng cơ bản:
- **Lưu lượng (Flow):** Số lượt xe đi qua vạch biên vào hoặc ra khỏi nút giao trong một khoảng thời gian (đơn vị: lượt/180s).
- **Số xe hiện diện (Occupancy):** Số xe thực tế đang nằm bên trong vùng nút giao tại một thời điểm (đơn vị: xe).

Trong thực nghiệm, nếu một mô hình dự báo thừa đồng thời cả lượt vào và lượt ra (ví dụ thừa +45,90 lượt vào và +44,85 lượt ra mỗi 180s ở SUMO tải thấp), hai sai số này có thể bù trừ một phần khi tính số xe còn lại trong nút. Do đó, đồ án chọn **MAE hiện diện trung bình 180 giây** làm chỉ tiêu đánh giá chính, đồng thời báo cáo kèm MAE lượt vào và MAE lượt ra để kiểm soát chất lượng luồng.

## 3.2 Nguồn dữ liệu và giao thức kiểm thử không rò rỉ
Để đánh giá toàn diện cả hai nhánh thị giác máy tính và dự báo chuỗi thời gian, đề tài kết hợp bốn nhóm nguồn dữ liệu bổ trợ lẫn nhau (từ ảnh gán nhãn, video camera thực tế đến bộ dữ liệu quỹ đạo quốc tế và mô phỏng vi mô), được tổng hợp trong **Bảng 3.1** và mô tả chi tiết dưới đây.

*Bảng 3.1. Tổng hợp các nguồn dữ liệu sử dụng trong đề tài.*

| Nguồn dữ liệu | Nội dung | Vai trò |
| --- | --- | --- |
| Roboflow (tracking thủ công từ `video2h`) & Ảnh nút giao | Ảnh 4 lớp phương tiện (38.190 hộp nhãn Pre-train, 162 ảnh gốc / 23 ảnh val Fine-tune) | Huấn luyện 2 giai đoạn YOLOv8s (Pre-train `v1` & Fine-tune Domain Adaptation `v2`) |
| 3 video camera 2 giờ (Việt Nam) | `video2h` (chiều), `-4ssMPw9BGE` (trưa), `n36Y46hNT6c` (tối) — ~216.000 khung/video | Đánh giá thực tế end-to-end (75 phút đầu train, phút 75–117 test) |
| Quỹ đạo thực quốc tế | pNEUMA (Athens), SinD (Tianjin), Waterloo, FLUID (FI & FIDRT) | Kiểm tra khả năng tổng quát hóa đa nút giao |
| Mô phỏng SUMO | Cologne & Ingolstadt (24 lượt: chuẩn, tải thấp, tải cao, tăng đột ngột) | Kiểm thử độ bền vững dưới các kịch bản tải |

### 3.2.1 Dữ liệu hình ảnh huấn luyện phát hiện phương tiện
Mô hình phát hiện phương tiện của nhóm được huấn luyện theo chiến lược **2 giai đoạn: Pre-train trên dữ liệu ảnh giao thông Việt Nam (`YOLOv8s v1`) và Fine-tune thích nghi miền (Domain Adaptation) trên dữ liệu nút giao đô thị (`YOLOv8s v2`)**:
- **Tập dữ liệu trên Roboflow (nhóm tự gán nhãn và tracking thủ công từ `video2h` kết hợp ảnh giao thông Việt Nam):** Gồm các ảnh giao thông đường phố được chuẩn hóa thống nhất về 4 lớp phương tiện gồm `xe_hoi` (ô tô con), `xe_may` (xe máy), `xe_tai` (xe tải) và `bus` (xe buýt). Lô huấn luyện ghi nhận **38.190 hộp nhãn** (16.839 ô tô, 19.512 xe máy, 1.421 xe tải và 418 xe buýt, trong đó ô tô và xe máy chiếm 95,2% tổng số hộp), dùng cho giai đoạn Pre-train `YOLOv8s v1` và đánh giá trên tập 403 ảnh kiểm thử.
- **Tập ảnh nút giao đô thị cho giai đoạn Fine-tune thích nghi miền (Domain Adaptation):** Nhằm thích nghi với góc quay và tỷ lệ phương tiện thực tế tại nút giao, nhóm trích xuất và gán nhãn thêm **162 ảnh huấn luyện gốc** (tăng cường dữ liệu thành 486 bản ghi) cùng **23 ảnh validation** giữ nguyên độc lập (gồm 145 hộp ô tô, 97 xe máy, 5 xe tải và 2 xe buýt) để tinh chỉnh phiên bản `YOLOv8s v2` (`imgsz = 960`, `batch = 8`).

### 3.2.2 Nguồn video camera thực 2 giờ và clip kiểm thử ứng dụng
- **Ba video camera cố định dài 2 giờ:** Được thu từ nguồn camera giao thông công khai phát trực tiếp trên nền tảng YouTube tại khu vực nút giao Quang Trung – Nguyễn Thị Minh Khai, đại diện cho ba khung giờ và điều kiện chiếu sáng khác nhau nhằm kiểm thử toàn chuỗi (end-to-end) từ phát hiện, theo vết đến dự báo hiện diện:
  - `video2h` (**buổi chiều**): Gồm 216.149 khung hình ở tốc độ 30 FPS với 6 làn L1–L6, đặc trưng bởi lưu lượng cao và mật độ phương tiện biến động mạnh theo chu kỳ đèn.
  - `-4ssMPw9BGE` (**buổi trưa**): Dài ~120 phút (~216.000 khung hình), ánh sáng ban ngày mạnh và lưu lượng ở mức trung bình.
  - `n36Y46hNT6c` (**buổi tối**): Dài ~120 phút (~216.000 khung hình), điều kiện đèn đường ban đêm kèm ánh đèn pha và lưu lượng thấp hơn.
- **Video kiểm thử đi ngược chiều và trình diễn Demo:** Gồm clip kiểm thử có 7 ca đi ngược chiều thực tế (dùng để đánh giá độ nhạy của luật góc lệch quỹ đạo), clip mẫu `clip_ngc.mp4` (~1 phút) và đoạn cắt kiểm thử nhanh 14 giây `demo_42s_56s.mp4` (nguồn 60 FPS, có 2 xe đi ngược chiều đã gán nhãn) dùng cho đo hiệu năng ứng dụng Demo Gradio trên RTX 4050.

### 3.2.3 Bộ dữ liệu quỹ đạo quốc tế và mô phỏng vi mô SUMO
Để bảo đảm mô hình dự báo `ConDwell-GRU` không chỉ hoạt động tốt trên một góc camera duy nhất mà còn tổng quát hóa được trên nhiều hình học nút giao khác nhau, đề tài sử dụng thêm bốn bộ dữ liệu quỹ đạo thực quốc tế và một môi trường mô phỏng chuẩn:
- **pNEUMA D2 (Athens, Hy Lạp — Zenodo `10491409`):** Bộ dữ liệu quỹ đạo phương tiện thu từ đội máy bay không người lái (drone) quan sát từ trên cao tại khu vực trung tâm đô thị Athens, gồm nhiều phiên ghi theo từng ngày (24/10, 29/10, 30/10 và 01/11/2018).
- **SinD (Tianjin, Trung Quốc):** Bộ dữ liệu quỹ đạo thu tại nút giao đô thị có đèn tín hiệu (phiên `8_2_1`, độ dài 20 phút), phản ánh rõ nhịp xả hàng chờ theo pha đèn.
- **Waterloo Multi-Agent Traffic Dataset (Canada):** Bộ dữ liệu quỹ đạo đa tác nhân tại nút giao đô thị (gồm 1 phiên huấn luyện và 11 phiên kiểm thử độc lập).
- **FLUID Dataset (Figshare `10.6084/m9.figshare.29974954`):** Bộ dữ liệu quỹ đạo phương tiện trên hai dạng hình học ngã tư chuẩn là `FI` (7 phiên kiểm thử) và `FIDRT` (2 phiên kiểm thử), tổng cộng 44 mốc đánh giá.
- **Mô phỏng vi mô SUMO (Cologne & Ingolstadt, Đức):** Hai kịch bản nút giao đô thị chuẩn của phần mềm SUMO, sinh 24 lượt mô phỏng độc lập theo 4 chế độ tải (tải chuẩn, tải thấp 0,65x, tải cao 1,40x và tăng tải đột ngột +60% trong 10 phút cuối) nhằm kiểm thử độ bền vững của mô hình khi phân phối lưu lượng dịch chuyển mạnh.

### 3.2.4 Giao thức chia tập theo trục thời gian không rò rỉ
Toàn bộ các thử nghiệm dự báo đều tuân thủ nguyên tắc chia tập nghiêm ngặt theo trục thời gian (mọi dữ liệu huấn luyện và ước lượng `DwellModel` luôn nằm hoàn toàn trước mốc kiểm thử):
- **3 video camera 2 giờ:** 75 phút đầu dùng để huấn luyện và ước lượng `DwellModel`, 43 mốc từ phút 75 đến phút 117 dùng để kiểm thử.
- **pNEUMA D2 (Athens):** Huấn luyện trên phiên 24/10/2018, kiểm thử riêng trên các phiên 29/10, 30/10 và 01/11 (3–4 mốc/phiên).
- **SinD (Tianjin 8_2_1):** 8 phút đầu huấn luyện, 12 phút tiếp theo kiểm thử (3 mốc).
- **Waterloo & FLUID:** Waterloo dùng file đầu huấn luyện và 11 phiên kiểm thử, FLUID dùng phiên đầu mỗi loại ngã tư huấn luyện riêng, chấm 44 mốc trên 7 phiên FI và 2 phiên FIDRT.
- **SUMO (Cologne & Ingolstadt):** Mỗi hình học dùng 30 phút đầu của lượt chuẩn (seed 42) để huấn luyện và 30 phút cuối của các lượt giữ riêng (seed 101–103) để kiểm thử dưới 4 điều kiện tải.

## 3.3 Thách thức dữ liệu và quy tắc điểm đầu–cuối giảm lượt `unknown`
Quá trình triển khai trên camera thực đối mặt với bốn thách thức lớn: (1) che khuất và hoán đổi ID trong dòng xe máy dày đặc, (2) tỷ lệ lượt xe chưa xác định được nhánh vào (`unknown`) rất cao do góc quay camera (ví dụ `26.901/29.040` lượt trên `video2h`), (3) dịch chuyển phân phối lưu lượng giữa đoạn đầu và đoạn cuối video 2 giờ, và (4) ràng buộc độ trễ thời gian thực khi chạy đồng thời phát hiện, theo vết, cảnh báo và dự báo.

Để giảm tỷ lệ `unknown` mà **không làm rò rỉ dữ liệu tương lai**, đề tài áp dụng quy tắc phân loại dựa trên **chỉ cặp điểm đầu–cuối** $(p_{\text{start}}, p_{\text{end}})$ tại vùng đệm biên $\delta = 20\text{ px}$ khi một quỹ đạo kết thúc hoặc đi qua vùng quan sát. Cách làm này chỉ sử dụng thông tin nhân quả đã hoàn tất, giúp cứu được nhiều lượt xe bị mất dấu ở mép vùng vào.

## 3.4 Đặc tả yêu cầu bài toán
Các yêu cầu chức năng (FR) và phi chức năng (NFR) của hệ thống được đặc tả trong **Bảng 3.2**.

*Bảng 3.2. Đặc tả yêu cầu chức năng (FR) và phi chức năng (NFR) của hệ thống.*

| Mã | Yêu cầu (FR / NFR) | Phụ trách |
| :-: | --- | :-: |
| FR1 | Phát hiện và phân loại 4 lớp phương tiện (`car`, `motorbike`, `truck`, `bus`) | Thành viên A |
| FR2 | Duy trì ID bằng ByteTrack và theo dõi trung điểm cạnh dưới hộp bao | Thành viên A |
| FR3 | Đếm số xe hiện diện theo vùng và lượt vào–ra qua vạch biên | A + B |
| FR4 | Phát hiện xe đi ngược chiều theo góc lệch quỹ đạo và phát cảnh báo | Thành viên A |
| FR5 | Dự báo số xe hiện diện trung bình 180 giây tới bằng **`ConDwell-GRU`** | Thành viên B |
| FR6 | Dashboard hiển thị video chú thích, số đếm, dự báo và cảnh báo | Thành viên B |
| FR7 | Lưu `telemetry.jsonl`, `violations.csv` và clip H.264 theo phiên | Thành viên B |
| NFR1–3 | Pipeline mục tiêu 30 FPS (lấy 1/2 khung 60 FPS), đo P95 worker, tái lập seed 42–44 | A + B |

## 3.5 Thiết kế kiến trúc hệ thống và hợp đồng dữ liệu
Hệ thống tổ chức theo kiến trúc bất đồng bộ gồm 5 khối chính từ thu nhận video, phát hiện & theo vết đến phân tích quỹ đạo và dự báo bảo toàn `ConDwell-GRU`, như minh họa ở **Hình 3.1**.

![Kiến trúc tổng thể hệ thống giám sát và dự báo giao thông](figures/system_architecture.png)

*Hình 3.1. Kiến trúc tổng thể hệ thống giám sát giao thông và dự báo hiện diện ConDwell-GRU từ camera cố định (YOLOv8s + TensorRT FP16, ByteTrack, nhánh cảnh báo đi ngược chiều và nhánh dự báo 180 giây).*

Luồng thu hình (`Capture Thread`) sử dụng bộ đệm 1 khung hình chờ mới nhất để tránh tích tụ độ trễ khi worker suy luận chậm hơn nhịp nguồn. Kết quả theo vết được dùng chung cho cả nhánh đếm/cảnh báo và nhánh tổng hợp chuỗi 15 phút cho `ConDwell-GRU`. Toàn bộ dữ liệu đầu ra theo phiên tuân thủ hợp đồng dữ liệu (`DATA_CONTRACT`) ở **Bảng 3.3**.

*Bảng 3.3. Hợp đồng dữ liệu đầu ra theo phiên (`DATA_CONTRACT`).*

| Tệp đầu ra | Định dạng | Nội dung chính |
| --- | --- | --- |
| `telemetry.jsonl` | JSON Lines | Chuỗi thời gian theo mốc phát: FPS, độ trễ P95, số xe hiện diện theo vùng, dự báo 180s |
| `violations.csv` | CSV | Danh sách sự kiện đi ngược chiều: thời điểm, mã phiên, `track_id`, vùng, lý do gắn cờ |
| `clips/*.mp4` | H.264 MP4 | Đoạn video bằng chứng cắt quanh thời điểm vi phạm để hậu kiểm |
| `minute_series.csv` | CSV | Chuỗi tổng hợp theo phút (hiện diện, lượt vào, lượt ra theo hướng nguồn) |
| `trajectories.csv` | CSV | Quỹ đạo theo ID dùng cho đánh giá offline và ước lượng tuổi lưu |

## 3.6 Thiết kế chi tiết `ConDwell-GRU`
Kiến trúc chi tiết của **`ConDwell-GRU`** được trình bày ở **Hình 3.2**, và đối chiếu trực tiếp với GRU bình thường (`current`) ở **Hình 3.3** cùng **Bảng 3.4**.

![Kiến trúc chi tiết mô hình ConDwell-GRU](figures/condwell_gru_architecture.png)

*Hình 3.2. Kiến trúc chi tiết mô hình ConDwell-GRU gồm bộ mã hóa GRU 1 lớp (hidden = 16), hiệu chỉnh lượt vào nhân quả (trộn 50/50 và phản hồi EMA trễ 3 phút), mô hình tuổi lưu Kaplan-Meier và tầng giải mã bảo toàn khả vi 90 bước × 2 giây.*

![So sánh trực tiếp kiến trúc GRU bình thường và ConDwell-GRU](figures/gru_vs_condwell_architecture.png)

*Hình 3.3. So sánh trực tiếp kiến trúc giữa GRU bình thường (4.965 tham số) và mô hình đề xuất ConDwell-GRU (1.972–2.249 tham số).*

*Bảng 3.4. So sánh trực tiếp kiến trúc giữa GRU bình thường và `ConDwell-GRU`.*

| Tiêu chí | GRU bình thường (`current`) | `ConDwell-GRU` (`condwell-gru`) |
| --- | --- | --- |
| **Số tham số** | 4.965 | **1.972 – 2.249** |
| **Bộ mã hóa** | GRU 1 lớp (`hidden = 32`) + MLP 2 lớp | GRU 1 lớp (`hidden = 16`) + Linear (`16 → 3G`) |
| **Tuổi lưu & Trạng thái $t_0$** | Không có | Ma trận $S_0$ (`G × 31` ô × 2s) + hazard Kaplan-Meier cố định |
| **Ràng buộc bảo toàn** | Không có (học trực tiếp đầu ra) | Bảo toàn $N_{k+1} = N_k + A_k - D_k$ qua 90 bước × 2s |
| **Hiệu chỉnh nhân quả** | Không có | Trộn 50/50 lượt vào 3 phút gần nhất + EMA trễ 3 phút / $\tau_g$ |
| **MAE TB 3 video 2h** | 0,4704 xe | **0,1560 – 0,1698 xe** |

**Vai trò của hai yếu tố Tuổi lưu và Bảo toàn theo 5 bước:**
1. **Ước lượng tham số (`DwellModel.fit`):** Tính đường cong Kaplan-Meier, `hazard` cố định (31 ô × 2s) và thời gian lưu trung bình $\tau_g$.
2. **Khởi tạo trạng thái (`age_stock` tại $t_0$):** Phân bổ xe đang hiện diện vào ma trận $S_0 \in \mathbb{R}^{G \times 31}$ theo đúng tuổi lưu đã ở trong nút.
3. **Mã hóa & hiệu chỉnh nhân quả:** GRU dự báo lượt vào $A_{\text{gru}}$, trộn 50/50 với $A_{3m}$, cộng phản hồi EMA trễ 3 phút quy đổi $/ \tau_g$, chia đều thành 90 bước × 2s.
4. **Giải mã bảo toàn (`decode_visits`):** Cập nhật xe còn lại, tính lượt ra $D_k$ và dịch ô tuổi sang $S_{k+1}$, bảo đảm $N_{k+1} = N_k + A_k - D_k$.
5. **Huấn luyện đồng bộ:** Cả 3 đầu ra (Hiện diện, Lượt vào, Lượt ra 180s) cùng tham gia hàm mất mát.

## 3.7 Kiến trúc và thiết kế ứng dụng Demo thời gian thực

Ứng dụng trình diễn trực tuyến (`gradio_dashboard.py`, phục vụ tại `http://127.0.0.1:7860`) đóng gói toàn bộ pipeline thị giác máy tính, phát hiện vi phạm và dự báo hiện diện thành một giao diện tương tác thời gian thực gồm ba tầng:

1. **Tầng thu nhận và điều tiết khung hình:** Nhận nguồn video cục bộ (ví dụ `clip_ngc.mp4` hoặc đoạn kiểm thử nhanh 14 giây `demo_42s_56s.mp4`), duy trì bộ đệm 1 khung hình mới nhất và hỗ trợ hai chế độ điều tiết tải là **Bỏ qua khung hình → Tự động** và **Bỏ 3 khung**. Hệ thống tách bạch số khung bỏ chủ động theo chế độ với số khung rơi do quá tải để giám sát độ ổn định.
2. **Tầng xử lý lõi thời gian thực (Realtime Worker):** Tự động chọn GPU khi khả dụng, nạp cấu hình phân tích JSON (`demo_profile.json` gồm hai vùng đo và quy tắc kiểm tra đi ngược chiều trong vùng `away_side`), chạy đồng thời YOLOv8s + ByteTrack, đếm lượt qua vạch, đếm số xe hiện diện theo vùng, dự báo mật độ với `ConDwell-GRU` và cắt lưu clip bằng chứng H.264 khi phát hiện vi phạm.
3. **Tầng giao diện Gradio và lưu trữ phiên:** Hiển thị luồng video đã chú thích hộp bao và quỹ đạo, chỉ số FPS phân tích, độ trễ P95, bảng cảnh báo đi ngược chiều, bảng dự báo và nút **Tải CSV cảnh báo**. Toàn bộ dữ liệu phiên được ghi xuống thư mục `results/realtime/` (`telemetry.jsonl`, `violations.csv` và `clips/*.mp4`).

Kết quả đo kiểm định thực tế trên đoạn 14 giây `demo_42s_56s.mp4` (laptop RTX 4050, 3 lần chạy mỗi chế độ, có mã hóa clip H.264) được tổng hợp ở **Bảng 3.5**. Ngoài ra, khi chạy trực tiếp trên trình duyệt với chế độ **Bỏ 3 khung**, phiên thử nghiệm tự chọn GPU đạt **12,23 FPS** phân tích và tạo thành công 3 clip bằng chứng.

*Bảng 3.5. Kết quả đo hiệu năng ứng dụng Demo theo chế độ bỏ khung trên laptop RTX 4050.*

| Chế độ bỏ khung | Số lần chạy | FPS trung vị (Worker) | Độ trễ P95 trung vị | Số xe ngược chiều có nhãn bắt được |
| --- | :-: | ---: | ---: | :-: |
| **Bỏ 3 khung** | 3 | **14,83 FPS** | 94 ms | 2 / 2 |
| **Tự động** | 3 | 14,26 FPS | 94 ms | 2 / 2 |

## 3.8 Tổng kết chương
Chương 3 đã thiết lập quy trình phương pháp nghiên cứu và thiết kế kỹ thuật hoàn chỉnh cho toàn bộ hệ thống. Cụ thể, đề tài đã chuẩn hóa giao thức chia tập theo trục thời gian bảo đảm **không rò rỉ dữ liệu tương lai** trên cả 4 nhóm dữ liệu (Roboflow/camera nhóm, 3 video camera 2 giờ, pNEUMA/SinD/Waterloo/FLUID và 24 lượt SUMO), đồng thời đề xuất quy tắc điểm đầu–cuối $(p_{\text{start}}, p_{\text{end}})$ tại vùng đệm $\delta = 20\text{ px}$ để giảm tỷ lệ lượt `unknown` trên góc camera thực.

Về mặt kiến trúc, chương đã đặc tả đầy đủ các yêu cầu chức năng (`FR1–FR7`) và phi chức năng (`NFR1–NFR3`), chuẩn hóa hợp đồng dữ liệu đầu ra theo phiên (`DATA_CONTRACT`), trình bày chi tiết 5 bước vận hành của `ConDwell-GRU` so với GRU thuần, và thiết kế kiến trúc 3 tầng của ứng dụng Demo thời gian thực trên nền Gradio (`14,83 FPS` ở chế độ `Bỏ 3 khung`, `P95 = 94 ms` trên RTX 4050). Toàn bộ thiết kế này là cơ sở trực tiếp để triển khai đánh giá thực nghiệm ở Chương 4.

---

# CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM VÀ THẢO LUẬN

## 4.1 Kết quả Thị giác máy tính, theo vết và tối ưu TensorRT
- **YOLOv8s (huấn luyện 2 giai đoạn):** Giai đoạn Pre-train (`v1`) trên dữ liệu ảnh giao thông Việt Nam đạt `mAP50 = 0,884` và `mAP50–95 = 0,683` trên tập 403 ảnh (đỉnh `mAP50 = 0,9122`), giai đoạn Fine-tune thích nghi miền (Domain Adaptation, `v2`) trên dữ liệu nút giao đô thị đạt `mAP50 = 0,771` trên 23 ảnh validation góc camera thực (`AP50` ô tô `0,903`, xe máy `0,921`).
- **Phát hiện đi ngược chiều:** Bản đọc log bắt đúng `6/7` ca và bản online bắt `5/7` ca có thật, không báo sai trên clip thử nghiệm.
- **Tối ưu TensorRT FP16:** Đạt **26,2 FPS** trên Tesla T4 và **106,7 FPS** trên RTX 5060 khi xử lý tuần tự, trên laptop RTX 4050, dashboard đạt trung vị `14,26–14,83 FPS` với `P95 worker = 94 ms`.

Quá trình hội tụ hàm mất mát (Loss) và độ chính xác (Precision, Recall, `mAP50`, `mAP50–95`) trích xuất từ nhật ký huấn luyện `results_v1_xe_vn-2.csv` (bản `v1`, 50 epoch) và `results.csv` (bản `v2` tinh chỉnh trên ảnh camera thực, dừng sớm ở epoch 33 với `patience = 15`) được tổng hợp trong **Bảng 4.1** và trực quan hóa ở **Hình 4.1**.

*Bảng 4.1. Tổng hợp hàm mất mát (Loss) và độ chính xác theo các mốc epoch tiêu biểu của YOLOv8s (`v1` và `v2`).*

| Phiên bản | Epoch | `train/box` | `train/cls` | `train/dfl` | `val/box` | `val/cls` | **Precision** | **Recall** | **mAP50** | **mAP50–95** |
| --- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1` (50 ep) | 1 | 1,0773 | 1,0014 | 1,0183 | 0,9982 | 0,6869 | 0,7991 | 0,7229 | 0,7946 | 0,5673 |
| `v1` (Best mAP50) | 23 | 0,8499 | 0,4884 | 0,9275 | 0,9137 | 0,5299 | 0,8683 | 0,8620 | **0,9122** | 0,6923 |
| `v1` (Best mAP50–95) | 38 | 0,7528 | 0,4120 | 0,9004 | 0,8995 | 0,4956 | 0,8641 | 0,8576 | 0,9032 | **0,7024** |
| `v1` (Cuối) | 50 | 0,6157 | 0,3203 | 0,8581 | 0,9112 | 0,5178 | 0,8701 | 0,8494 | 0,8840 | 0,6834 |
| `v2` (33 ep) | 1 | 0,7803 | 0,4828 | 0,9772 | 0,6310 | 0,6220 | 0,4273 | 0,6983 | 0,5373 | 0,4261 |
| `v2` (Best) | 18 | 0,7054 | 0,4120 | 0,9394 | 0,6044 | 0,5697 | 0,7014 | 0,8027 | **0,7713** | **0,5511** |
| `v2` (Dừng sớm) | 33 | 0,5914 | 0,3346 | 0,8952 | 0,6014 | 0,6267 | 0,7870 | 0,5631 | 0,6474 | 0,4700 |

Từ **Bảng 4.1**, trên bản `v1`, các hàm mất mát huấn luyện (`train/box`, `train/cls`, `train/dfl`) giảm đều từ epoch 1 đến epoch 50, trong khi `mAP50` đạt đỉnh **0,9122** ở epoch 23 và `mAP50–95` đạt đỉnh **0,7024** ở epoch 38. Trên bản tinh chỉnh `v2`, mô hình đạt điểm cân bằng tối ưu tại epoch 18 (`mAP50 = 0,7713`, `mAP50–95 = 0,5511`, `Recall = 0,8027`), sau đó `val/cls` tăng nhẹ từ `0,5697` lên `0,6267` ở epoch 33 nên cơ chế dừng sớm đã chọn giữ lại trọng số tốt nhất tại epoch 18 để tránh quá khớp trên tập validation nhỏ (23 ảnh).

![Biểu đồ Loss và Accuracy huấn luyện YOLOv8s](figures/yolo_results.png)

*Hình 4.1. Biểu đồ diễn biến hàm mất mát (`box_loss`, `cls_loss`, `dfl_loss`) và độ chính xác (`Precision`, `Recall`, `mAP50`, `mAP50–95`) trong quá trình huấn luyện YOLOv8s (`results.png`).*

![Đường cong Precision-Recall của YOLOv8s](figures/BoxPR_curve.png)

*Hình 4.2. Đường cong Precision–Recall (`BoxPR`) của mô hình YOLOv8s trên tập kiểm thử 4 lớp phương tiện.*

![Ma trận nhầm lẫn chuẩn hóa của YOLOv8s](figures/confusion_matrix_normalized.png)

*Hình 4.3. Ma trận nhầm lẫn chuẩn hóa (`Normalized Confusion Matrix`) của YOLOv8s trên 4 lớp phương tiện.*

## 4.2 Kết quả `ConDwell-GRU` trên 3 video camera 2 giờ (so với kiến trúc bên ngoài)

*Bảng 4.2. Kết quả MAE hiện diện toàn nút của `ConDwell-GRU` so với các kiến trúc bên ngoài trên 3 video camera 2 giờ.*

| Mô hình | `video2h` chiều | `-4ssMPw9BGE` trưa | `n36Y46hNT6c` tối | **TB 3 video 2h** |
| --- | ---: | ---: | ---: | ---: |
| **`ConDwell-GRU` (`condwell-gru`)** | **0,3278** | **0,1381** | **0,0434** | **0,1698** |
| `current` (GRU gốc) | 1,1844 | 0,1618 | 0,0649 | 0,4704 |
| `PatchTST` (ICLR 2023) | 1,1364 | 0,2486 | 0,1131 | 0,4994 |
| `bilstm` | 1,1692 | 0,1950 | 0,1425 | 0,5022 |
| `cell-transformer-inspired` | 1,2659 | 0,1701 | 0,0861 | 0,5074 |
| `DTAF` (AAAI 2026) | 0,8914 | 0,5275 | 0,1232 | 0,5140 |
| `stacked-lstm` | 1,2743 | 0,1861 | 0,2562 | 0,5722 |
| `stacked-gru` | 1,2601 | 0,1754 | 0,2886 | 0,5747 |
| `DLinear` (AAAI 2023) | 1,0628 | 0,6845 | 0,0931 | 0,6135 |
| `iTransformer` (ICLR 2024) | 1,5238 | 0,2773 | 0,1440 | 0,6484 |
| `TITAN` (ICLR 2025) | 2,7708 | 0,4278 | 0,0604 | 1,0863 |
| `TimeMixer` (ICLR 2024) | 2,8678 | 0,4080 | 0,0929 | 1,1229 |

*Phân tích đối chứng với các kiến trúc bên ngoài và mô hình tốt nhất từng năm (2023–2026):* Trên cả 3 video camera 2 giờ, `ConDwell-GRU` dẫn đầu toàn bộ nhóm mô hình học sâu (`0,1698` xe), giảm **63,9%** MAE so với GRU gốc (`0,4704`) và giảm **66,0%–73,8%** so với mô hình tốt nhất của từng năm giai đoạn 2023–2026 (`PatchTST 2023`: `0,4994`, `Cell Transformer 2025`: `0,5074`, `DTAF 2026`: `0,5140`, `iTransformer 2024`: `0,6484`), đồng thời xuất đồng bộ 3 đại lượng nhất quán (Hiện diện, Lượt vào, Lượt ra) bảo đảm định luật bảo toàn $N_{k+1} = N_k + A_k - D_k$.

![Biểu đồ so sánh ConDwell-GRU với các kiến trúc bên ngoài trên 3 video 2 giờ](figures/chart_3videos_external.png)

*Hình 4.4. Biểu đồ so sánh MAE trung bình trên 3 video camera 2 giờ giữa `ConDwell-GRU` và các kiến trúc đối chứng bên ngoài.*

## 4.3 Đối chứng với 4 mô hình bảo toàn trong tài liệu (2021–2026)

Trên nhánh `experiment/conservative-baselines-2023-2026`, `ConDwell-GRU` được chạy đồng bộ cùng 4 mô hình bảo toàn tiêu biểu (`channel=total`, 3 seed 42–44):

*Bảng 4.3. Đối chứng `ConDwell-GRU` với 4 mô hình bảo toàn trong tài liệu (2021–2026) trên 3 video camera 2 giờ.*

| Mô hình | `video2h` chiều | `-4ssMPw9BGE` trưa | `n36Y46hNT6c` tối | **TB 3 video (MAE)** | **RMSE** | **Bias** | **Within-1** | **Tham số** | **P50 (ms)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ConDwell-GRU` (`condwell-gru`)** | 0,2866 | **0,1381** | **0,0434** | **0,1560** | 0,1846 | +0,0077 | 100,0% | 1.972 | 9,23 |
| `clinn-gru-2025` | 1,2236 | 0,1870 | 0,0835 | 0,4980 | 0,6010 | +0,3870 | 81,7% | 1.542 | 0,59 |
| `mcr-lstm-2025` | 1,1902 | 0,2293 | 0,0931 | 0,5042 | 0,5880 | +0,4542 | 81,4% | 1.485 | 3,42 |
| `mc-lstm-ds-2024` | 1,1524 | 0,3195 | 0,0844 | 0,5188 | 0,5985 | +0,3282 | 81,7% | 1.157 | 5,03 |
| `mc-lstm-2021` | 1,1569 | 0,3571 | 0,0764 | 0,5301 | 0,6245 | +0,2848 | 80,4% | 1.456 | 2,17 |

`ConDwell-GRU` giảm **68,7%–70,6%** MAE trung bình so với cả 4 mô hình bảo toàn 2021–2026 nhờ có cấu trúc **tuổi lưu tại $t_0$** và **hiệu chỉnh lượt vào nhân quả**.

*Ghi chú nhất quán số liệu:* Giá trị `video2h` của `ConDwell-GRU` trong Bảng 4.3 (`0,2866`, trung bình 3 video `0,1560`) là kết quả chạy đồng bộ trên nhánh `experiment/conservative-baselines-2023-2026`, khác nhẹ với `0,3278` (trung bình `0,1698`) ở Bảng 4.2 do khác cấu hình batch/tuning giữa hai đợt chạy.

![Đối chứng ConDwell-GRU với 4 mô hình bảo toàn 2021-2026](figures/chart_conservative_2021_2026.png)

*Hình 4.5. Đối chứng `ConDwell-GRU` với 4 mô hình bảo toàn trong tài liệu (2021–2026) về MAE trung bình, `Within-1` và `Bias`.*

## 4.4 Thử nghiệm Ablation, đối chứng đa tập và tài nguyên suy luận

### 4.4.1 Ablation hiệu chỉnh lượt vào 50/50
Để kiểm chứng đóng góp của cơ chế trộn 50/50 lượt vào (giữa dự báo GRU và trung bình lượt vào tối đa 3 phút vừa quan sát) trên cùng trọng số mạng và seed 42–44, **Bảng 4.4** báo cáo kết quả trước và sau hiệu chỉnh trên 4 tập dữ liệu (98 mốc).

*Bảng 4.4. Kết quả ablation hiệu chỉnh lượt vào 50/50 trên 4 tập dữ liệu (MAE hiện diện, lượt vào và lượt ra).*

| Tập dữ liệu | MAE hiện diện (Chưa hiệu chỉnh → `ConDwell-GRU`) | MAE lượt vào (Gốc → Hiệu chỉnh) | MAE lượt ra (Gốc → Hiệu chỉnh) |
| --- | ---: | ---: | ---: |
| FLUID FI | 1,232 → **0,976** | 14,69 → **10,19** | 13,06 → **9,02** |
| FLUID FIDRT | 1,844 → **1,082** | 42,89 → **25,22** | 41,45 → **24,63** |
| Waterloo | 0,378 → **0,346** | 21,53 → **19,04** | 21,40 → **18,85** |
| `video2h` | 1,967 → **1,271** | 29,16 → **16,77** | 28,93 → 30,04 |

MAE hiện diện giảm đều trên cả 4 tập (từ 8,5% trên Waterloo đến 41,3% trên FLUID FIDRT), xác nhận hiệu quả của hiệu chỉnh lượt vào trước khi đưa vào tầng giải mã bảo toàn.

![Đối chứng ConDwell-GRU với mô hình tốt nhất mỗi năm 2023-2026](figures/chart_ablation.png)

*Hình 4.6. Đối chứng `ConDwell-GRU` với mô hình tốt nhất của mỗi năm giai đoạn 2023–2026 (`PatchTST 2023`, `iTransformer 2024`, `Cell Transformer 2025`, `DTAF 2026`) trên 3 video camera 2 giờ.*

### 4.4.2 Đối chứng Cell Transformer rút gọn và tổng quát hóa đa tập
**Bảng 4.5** đối chứng mô hình bảo toàn với biến thể `Cell Transformer` rút gọn trên 5 phiên (15 mốc, seed 42–44).

*Bảng 4.5. Đối chứng với Cell Transformer rút gọn trên 5 phiên quỹ đạo và camera thực.*

| Phiên kiểm thử | Số mốc | MAE Transformer | MAE `ConDwell-GRU` |
| --- | ---: | ---: | ---: |
| Athens 29/10 (pNEUMA) | 3 | 1,001 | **0,358** |
| Athens 30/10 (pNEUMA) | 4 | 0,565 | **0,233** |
| Athens 01/11 (pNEUMA) | 4 | 0,842 | **0,298** |
| SinD Tianjin | 3 | 1,308 | **0,013** |
| `camchinh` | 1 | 1,595 | **0,953** |
| **Trung bình đều theo phiên** | | 1,062 | **0,371** |

Ngoài ra, trên 24 lượt mô phỏng SUMO (Cologne và Ingolstadt dưới 4 kịch bản tải), nhóm mô hình bảo toàn giữ lợi thế ổn định ở chế độ tải chuẩn và tải thấp, trong khi các mạng sâu hơn (`Stacked LSTM`/`Stacked GRU`) bám sát hơn khi tải cao hoặc tăng đột ngột +60%.

### 4.4.3 Tài nguyên mô hình, độ trễ CPU và ảnh hưởng nhãn trễ
**Bảng 4.6** tổng hợp số tham số, dung lượng checkpoint và độ trễ suy luận trên CPU đơn luồng (batch 1, 250 lượt sau làm nóng).

*Bảng 4.6. So sánh tài nguyên, kích thước checkpoint và độ trễ suy luận CPU đơn luồng (batch 1).*

| Mô hình | Tham số | Checkpoint (KiB) | P50 (ms) | P95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| GRU gốc (`current`) | 4.965 | 22,68 | 0,87 | 1,48 |
| Stacked GRU | 38.917 | 155,67 | 1,67 | 2,90 |
| Stacked LSTM | 51.781 | 205,92 | 0,64 | 1,15 |
| Trộn đều ba nhánh | 7.059 | 34,40 | 5,07 | 6,63 |
| **`ConDwell-GRU` (Đề xuất)** | **2.249** | **13,30** | 14,77 | 21,59 |

Khi kiểm thử độ trễ nhận nhãn (0, 1, 3 hoặc 5 phút sau khi chân trời 180s hoàn tất), mô hình bảo toàn tĩnh giữ nguyên dự báo ổn định vì không phụ thuộc cập nhật trọng số trực tuyến, trong khi `ConDwell-GRU` chỉ dùng phản hồi EMA nhân quả sau mốc trễ 3 phút nên hoàn toàn không bị rò rỉ nhãn.

![So sánh dung lượng checkpoint của các mô hình](figures/chart_checkpoint_size.png)

*Hình 4.7. So sánh dung lượng checkpoint (KiB) của `ConDwell-GRU` với các mô hình đối chứng.*

![So sánh độ trễ suy luận CPU P50 và P95](figures/chart_cpu_latency.png)

*Hình 4.8. So sánh độ trễ suy luận CPU đơn luồng (P50 và P95 ms) của `ConDwell-GRU` với các mô hình đối chứng.*

## 4.5 Phân tích lỗi và thảo luận kết quả
1. **Tỷ lệ `unknown` trên góc camera thực và hiệu quả quy tắc $\delta = 20\text{ px}$:** Trên `video2h`, có `26.901/29.040` lượt chưa gán được nhánh vào. Quy tắc chỉ dùng $(p_{\text{start}}, p_{\text{end}})$ tại vùng đệm biên $\delta = 20\text{ px}$ cứu được **6,87%** lượt `unknown` (1.287/18.737) và giảm **31,1%** MAE nhánh `near` (`0,6281 → 0,4327`).
2. **Hiện tượng bù trừ sai số vào–ra:** Ở các kịch bản tải thấp, mô hình bảo toàn có thể dự báo lệch cùng chiều cả lượt vào và lượt ra nhưng vẫn đạt MAE hiện diện thấp nhờ hai sai số triệt tiêu nhau một phần trong phương trình $N_{k+1} = N_k + A_k - D_k$.
3. **Đánh đổi độ trễ suy luận:** Vòng giải mã 90 bước × 2 giây làm độ trễ P50 CPU của `ConDwell-GRU` (`9,23–14,77 ms`) cao hơn GRU thuần (`0,87 ms`), nhưng mức ~9–15 ms vẫn rất nhỏ so với chu kỳ dự báo 60–180 giây và hoàn toàn đáp ứng vận hành thời gian thực.

## 4.6 Tổng kết chương
Chương 4 đã trình bày và phân tích toàn diện kết quả thực nghiệm trên cả hai nhánh của hệ thống. Ở nhánh thị giác máy tính, **YOLOv8s** đạt `mAP50 = 0,884` trên tập kiểm thử và `106,7 FPS` với **TensorRT FP16** trên RTX 5060, pipeline phát hiện đi ngược chiều bắt đúng `6/7` ca (bản log) và `5/7` ca (bản online) mà không phát sinh báo động giả. Ở nhánh dự báo, **`ConDwell-GRU`** đạt MAE trung bình **0,1560–0,1698 xe** (`Within-1 = 100%`, Bias `+0,0077`) trên 3 video camera 2 giờ, vượt trội GRU gốc (**giảm 63,9%–66,8% MAE**), vượt qua các mô hình chuỗi thời gian tốt nhất từng năm giai đoạn 2023–2026 (`PatchTST 2023`, `iTransformer 2024`, `Cell Transformer 2025`, `DTAF 2026` — **giảm 66,0%–73,8% MAE**) và vượt 4 mô hình bảo toàn trong tài liệu 2021–2026 (**giảm 68,7%–70,6% MAE**).

Bên cạnh các con số đối chứng, chương cũng đã kiểm chứng đóng góp thực chất của từng thành phần qua thử nghiệm ablation (hiệu chỉnh 50/50 giảm MAE hiện diện từ 8,5% đến 41,3%), đánh giá khả năng tổng quát hóa trên pNEUMA, SinD, Waterloo, FLUID, 24 lượt SUMO, và phân tích rõ sự đánh đổi giữa độ chính xác với độ trễ suy luận CPU (`9,23–14,77 ms` P50, hoàn toàn đáp ứng chu kỳ dự báo 60–180 giây). Những kết quả này khẳng định tính đúng đắn và khả năng ứng dụng thực tế của giải pháp đề xuất.

---

# CHƯƠNG 5: KẾT LUẬN VÀ ĐỀ XUẤT

## 5.1 Tóm tắt kết quả đạt được
Đề tài đã hoàn thành mục tiêu xây dựng một hệ thống giám sát và dự báo mật độ giao thông đô thị hoàn chỉnh từ nguồn video camera cố định, giải quyết đồng thời bài toán phát hiện hành vi nguy hiểm và dự báo lưu lượng ngắn hạn trong bối cảnh giao thông hỗn hợp tại Việt Nam. Các kết quả nổi bật đạt được gồm ba nhóm chính:

1. **Về thị giác máy tính, theo vết và phát hiện đi ngược chiều:** Hệ thống huấn luyện thành công mô hình **YOLOv8s** theo chiến lược 2 giai đoạn (Pre-train trên ảnh giao thông Việt Nam và Fine-tune thích nghi miền Domain Adaptation trên nút giao đô thị) nhận diện 4 lớp phương tiện (`mAP50 = 0,884`, `mAP50–95 = 0,683`), tối ưu suy luận **TensorRT FP16** đạt **106,7 FPS** trên RTX 5060 (26,2 FPS trên Tesla T4), kết hợp **ByteTrack** và bộ lọc góc lệch quỹ đạo để phát hiện đi ngược chiều kèm lưu trữ clip bằng chứng H.264 theo chuẩn `DATA_CONTRACT`.
2. **Về mô hình dự báo bảo toàn `ConDwell-GRU`:** Đề xuất thành công kiến trúc gọn nhẹ (**1.972–2.249 tham số**, checkpoint **13,30 KiB**) kết hợp bộ mã hóa GRU, tuổi lưu **Kaplan-Meier** tại $t_0$, hiệu chỉnh nhân quả (50/50 + EMA trễ 3 phút) và tầng giải mã bảo toàn 90 bước × 2 giây. Trên 3 video camera thực 2 giờ, `ConDwell-GRU` đạt MAE trung bình **0,1560 xe** (`Within-1 = 100%`), giảm **63,9%–66,8%** sai số so với GRU gốc, giảm **66,0%–73,8%** so với các mô hình chuỗi thời gian tốt nhất từng năm 2023–2026 và giảm **68,7%–70,6%** so với 4 mô hình bảo toàn giai đoạn 2021–2026, đồng thời tổng quát hóa ổn định trên pNEUMA, SinD, Waterloo và FLUID.
3. **Về ứng dụng Demo và tính tái lập:** Đóng gói hoàn chỉnh ứng dụng trình diễn thời gian thực trên nền Gradio (`gradio_dashboard.py`), đạt trung vị **14,83 FPS** (`P95 = 94 ms`) trên laptop RTX 4050 ở chế độ `Bỏ 3 khung`, kèm bộ script benchmark và cấu hình seed 42–44 cho phép tái lập toàn bộ kết quả thực nghiệm.

## 5.2 Hạn chế của đề tài
Bên cạnh những kết quả đạt được, hệ thống vẫn còn một số hạn chế cần tiếp tục khắc phục:
- **Quy mô nhãn kiểm thử cho sự kiện hiếm và đếm thủ công:** Số lượng ca đi ngược chiều có nhãn (7 ca) và tập ảnh validation góc camera thực (23 ảnh) còn khiêm tốn, chưa bao phủ hết các tình huống thời tiết xấu, ban đêm thiếu sáng hoặc che khuất cực đoan.
- **Tỷ lệ lượt `unknown` trên góc camera thực còn cao:** Do góc đặt camera cố định không quan sát được trọn vẹn toàn bộ mép các nhánh vào, nhiều quỹ đạo không gán được hướng nguồn chính xác dù đã áp dụng quy tắc vùng đệm $\delta = 20\text{ px}$.
- **Đánh đổi độ trễ suy luận CPU của vòng giải mã:** Vòng lặp giải mã 90 bước × 2 giây làm độ trễ P50 CPU của `ConDwell-GRU` (`9,23–14,77 ms`) cao hơn GRU thuần (`0,87 ms`), dù vẫn rất nhỏ so với chu kỳ dự báo 60–180 giây.
- **Phạm vi thử nghiệm đơn camera:** Hệ thống hiện mới xử lý độc lập từng góc camera đơn lẻ, chưa liên kết thông tin giữa các nút giao lân cận hoặc tích hợp trực tiếp tín hiệu chu kỳ đèn giao thông.

## 5.3 Kiến nghị và hướng phát triển
Từ các hạn chế trên, nhóm đề xuất bốn hướng phát triển tiếp theo cho đề tài:
- **Tích hợp tín hiệu pha đèn và đặc trưng thượng nguồn:** Bổ sung trạng thái đèn tín hiệu (xanh/đỏ/vàng) và lưu lượng từ camera/nút giao phía trước để nâng cao độ chính xác khi lưu lượng biến động đột ngột (như kịch bản SUMO tăng tải +60%).
- **Cập nhật trực tuyến nhẹ cho đường cong `hazard`:** Nghiên cứu cơ chế cập nhật thích nghi trọng số tuổi lưu Kaplan-Meier theo từng khung giờ trong ngày (giờ cao điểm so với giờ thấp điểm) mà vẫn giữ nguyên tính nhân quả.
- **Triển khai đa camera trên thiết bị biên (Edge AI):** Tối ưu hóa pipeline TensorRT/DeepStream để vận hành đồng thời nhiều luồng camera trên các thiết bị biên như NVIDIA Jetson, phục vụ giám sát mạng lưới nút giao đô thị.
- **Mở rộng bộ dữ liệu chuẩn giao thông hỗn hợp Việt Nam:** Tiếp tục thu thập và gán nhãn thêm dữ liệu đa thời tiết, đa góc máy cho xe máy và các hành vi vi phạm (đi ngược chiều, vượt đèn đỏ, lấn làn) để nâng cao độ tin cậy khi triển khai thực tế.

---

# TÀI LIỆU THAM KHẢO (CHUẨN IEEE)

1. J. Redmon *et al.*, "You only look once: Unified, real-time object detection," *Proc. IEEE CVPR*, 2016, pp. 779–788.
2. Y. Zhang *et al.*, "ByteTrack: Multi-object tracking by associating every detection box," *ECCV*, 2022, pp. 1–21.
3. G. Jocher *et al.*, "Ultralytics YOLOv8," GitHub, 2023.
4. K. Cho *et al.*, "Learning phrase representations using RNN encoder–decoder for statistical machine translation," *EMNLP*, 2014, pp. 1724–1734.
5. P.-J. Hoedt *et al.*, "MC-LSTM: Mass-Conserving LSTM," *Proc. ICML*, 2021.
6. MC-LSTM-DS (MC-LSTM Dual-State), 2024 *[cần bổ sung đầy đủ tên tác giả/DOI trước khi nộp]*.
7. MCR-LSTM (Relaxed Mass-Conserving LSTM), 2025 *[cần bổ sung đầy đủ tên tác giả/DOI trước khi nộp]*.
8. CLINN-GRU (Continuous-time Mass-Conserving GRU), 2025 *[cần bổ sung đầy đủ tên tác giả/DOI trước khi nộp]*.
9. G. Flaspohler *et al.*, "Online learning with optimism and delay (DORM+)," *Proc. ICML*, 2021.
10. Cell Transformer (CeT), *Applied Sciences*, vol. 15, no. 5, 2377, 2025 *[cần bổ sung đầy đủ tên tác giả trước khi nộp]*.
11. A. Zeng, M. Chen, L. Zhang, and Q. Xu, "Are transformers effective for time series forecasting?," *Proc. AAAI Conf. Artif. Intell.*, vol. 37, no. 9, pp. 11121–11128, 2023.
12. Y. Nie, N. H. Nguyen, P. Sinthong, and J. Kalagnanam, "A time series is worth 64 words: Long-term forecasting with transformers," *Proc. ICLR*, 2023.
13. Y. Liu *et al.*, "iTransformer: Inverted transformers are effective for time series forecasting," *Proc. ICLR*, 2024.
14. S. Wang *et al.*, "TimeMixer: Decomposable multiscale mixing for time series forecasting," *Proc. ICLR*, 2024.
15. TITAN: Heterogeneous Mixture of Experts for Traffic Flow Prediction, *Proc. ICLR*, 2025.
16. DTAF: Towards Non-Stationary Time Series Forecasting with Temporal Stabilization and Frequency Differencing, *Proc. AAAI*, 2026.
17. pNEUMA D2 Dataset, Zenodo (`10491409`), Waterloo Multi-Agent Traffic Dataset, FLUID Dataset (`10.6084/m9.figshare.29974954`).
18. Mã nguồn và hồ sơ thực nghiệm đồ án (`ConDwell-GRU`, `conservative_baselines.py`, `youtube_batch_benchmark.py`), 2026.

---

# PHỤ LỤC

- **Hình ảnh kiến trúc & kết quả (đã xuất trong `docs/figures/`):**
  - `docs/figures/system_architecture.png`
  - `docs/figures/condwell_gru_architecture.png`
  - `docs/figures/gru_vs_condwell_architecture.png`
  - `docs/figures/yolo_results.png`
  - `docs/figures/BoxPR_curve.png`
  - `docs/figures/confusion_matrix_normalized.png`
  - `docs/figures/chart_3videos_external.png`
  - `docs/figures/chart_conservative_2021_2026.png`
  - `docs/figures/chart_ablation.png`
  - `docs/figures/chart_checkpoint_size.png`
  - `docs/figures/chart_cpu_latency.png`
- **Lệnh tái lập kết quả thực nghiệm (chạy từ `person_b/`):**

```powershell
& ../../.venv/Scripts/python.exe scripts/youtube_batch_benchmark.py
& ../../.venv/Scripts/python.exe results/recent_baselines_2023/run_dlinear_patchtst.py
& ../../.venv/Scripts/python.exe results/conservative_baselines_2023_2026/run_comparison.py
```
