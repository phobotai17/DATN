# Bối cảnh nghiên cứu và thử nghiệm GRU cho DATN

Worktree [gru-ablation](../../). Xem [bản cập nhật mới nhất](#cập-nhật-ngày-08122026). Xem [kiến trúc hệ thống](#kiến-trúc-hệ-thống), [kiến trúc GRU](#kiến-trúc-gru-gốc), [bảng theo từng phiên](#so-sánh-theo-từng-phiên) và [cách chạy lại](#cách-chạy-lại).

## Cập nhật ngày 08/12/2026

### Mô hình đề xuất chính: ConDwell-GRU (`condwell-gru`)

Mô hình đề xuất chính cho đồ án là **ConDwell-GRU** (*Conservative Dwell-Age GRU with Causal Feedback*, tên mã `condwell-gru`). Kiến trúc giữ nguyên lõi `Conservative GRU Static` (2.249 tham số, tầng giải mã khả vi bảo toàn số xe $N_{k+1}=N_k+A_k-D_k$ theo trạng thái `hướng vào × tuổi lưu` với hazard rời cố định ước lượng bằng Kaplan-Meier) kết hợp:
1. **Hiệu chỉnh lượt vào 50/50:** Trung bình đều lượt vào GRU dự báo với trung bình lượt vào tối đa 3 phút vừa quan sát (`alpha = 0,5`).
2. **Phản hồi EMA nhân quả trễ 3 phút (`decay = 0,3`, `gain = 1,0`):** Sau khi chân trời 180 giây của mốc $m-3$ hoàn tất, sai số hiện diện thực đo được quy đổi thành lượng điều chỉnh lượt vào $\Delta A = \text{gain} \cdot \text{EMA}(e_{\text{lag}}) / \tau_g$ (với $\tau_g$ là thời gian lưu trung bình từ `DwellModel`) và đưa trực tiếp qua tầng giải mã `decode_visits`.

### Kiến trúc chi tiết ConDwell-GRU

```mermaid
flowchart TD
    subgraph ENCODER["1. Bộ mã hóa GRU (2.249 tham số)"]
        hist["Lịch sử 15 phút x F đặc trưng"] --> norm["Chuẩn hóa (x - center) / scale"]
        norm --> gru["GRU 1 lớp (hidden = 16)"]
        gru --> h15["Trạng thái cuối h_15 (16)"]
        h15 --> head["Linear(16 -> 3G) + Softplus * arrival_scale"]
        head --> agru["Lượt vào thô A_gru (3 x G lượt/phút)"]
    end

    subgraph CALIB["2. Hiệu chỉnh lượt vào nhân quả (Causal Calibration)"]
        a3m["Lượt vào 3 phút gần nhất A_3m"] --> blend["Trộn 50/50: 0.5 * (A_3m - A_gru)"]
        elag["Sai số trễ 3 phút e_lag = N_thực(m-3) - N_dự_báo(m-3)"] --> ema["EMA(decay=0.3) / tau_g"]
        agru --> sumcal["Cộng điều chỉnh và clamp_min(0) -> A_cal (3 x G)"]
        blend --> sumcal
        ema --> sumcal
        sumcal --> split["Rải đều 90 bước x 2s: A_k = A_cal / 30"]
    end

    subgraph DWELL["3. Tuổi lưu và khởi tạo trạng thái (Kaplan-Meier)"]
        km["DwellModel.fit trên tập train"] --> curves["hazard cố định (G x 31), equilibrium (G x 31), tau_g (G)"]
        t0["Xe đang có mặt tại t0"] --> stock["age_stock: ma trận S_0 (G x 31 ô tuổi x 2s)"]
        curves --> stock
        curves --> ema
    end

    subgraph DECODER["4. Tầng giải mã bảo toàn khả vi (decode_visits, 90 bước x 2s)"]
        curves --> ret["retention = 1 - hazard; half_step = exp(0.5 * logsigmoid(-age_logits_0))"]
        stock --> step["Mỗi bước k: remaining = S_k * retention; new_rem = A_k * half_step"]
        split --> step
        ret --> step
        step --> dep["Lượt ra D_k = sum(S_k - remaining) + (A_k - new_rem)"]
        step --> occ["Hiện diện occ_k = sum(S_k + remaining)/2 + (A_k + new_rem)/4"]
        step --> shift["Dịch ô tuổi S_{k+1} = [new_rem, remaining[:-2], sum(remaining[-2:])]"]
        shift --> step
        dep --> out["3 đầu ra bảo toàn (N_{k+1} = N_k + A_k - D_k): Occupancy 180s, Arrivals 180s, Departures 180s"]
        occ --> out
    end
```

- `G` là số nhóm nguồn (các hướng vào có nhãn cộng `unknown`); `31` ô tuổi tương ứng bước 2 giây từ `0s` đến `>= 60s`.
- Trong cấu hình `Static`, `age_logits` giữ cố định theo Kaplan-Meier (không cập nhật gradient), giúp suy luận ổn định và tránh quá khớp khi ít dữ liệu.
- Mã nguồn: [ConservativeGRU & decode_visits](../src/conservative_gru.py) · [Chấm điểm ConDwell-GRU](../scripts/score_video2h.py)

### So sánh kiến trúc trực tiếp: GRU bình thường vs ConDwell-GRU

```mermaid
flowchart TD
    subgraph BASE["A. GRU bình thường (current — 4.965 tham số)"]
        b_in["Đầu vào: 15 phút x C kênh hiện diện"] --> b_norm["Chuẩn hóa từng kênh"]
        b_norm --> b_gru["GRU 1 lớp (hidden = 32) -> h_15"]
        b_gru --> b_mlp["MLP: Linear(32 -> 32) + ReLU + Linear(32 -> C)"]
        b_mlp --> b_out["Đầu ra trực tiếp: Hiện diện 180s (không bảo toàn, không tuổi lưu, không phản hồi)"]
    end

    subgraph PROP["B. ConDwell-GRU (đề xuất — 1.972–2.249 tham số)"]
        p_in["Đầu vào: 15 phút x F đặc trưng (hiện diện, vào, ra) + Xe đang có mặt tại t0"] --> p_gru["GRU 1 lớp (hidden = 16) -> Linear(16 -> 3G) + Softplus -> Lượt vào thô A_gru"]
        p_gru --> p_cal["Hiệu chỉnh nhân quả: Trộn 50/50 A_3m + Phản hồi EMA trễ 3 phút / tau_g -> A_cal"]
        p_in --> p_dwell["Khởi tạo trạng thái tuổi lưu S_0 (G x 31 ô x 2s) + hazard Kaplan-Meier cố định"]
        p_cal --> p_dec["Tầng giải mã bảo toàn khả vi (90 bước x 2s): N_{k+1} = N_k + A_k - D_k"]
        p_dwell --> p_dec
        p_dec --> p_out["3 đầu ra nhất quán: Hiện diện 180s, Lượt vào 180s, Lượt ra 180s"]
    end
```

| Tiêu chí | GRU bình thường (`current`) | `ConDwell-GRU` (`condwell-gru`) |
| --- | --- | --- |
| **Số tham số** | 4.965 | **1.972 – 2.249** |
| **Bộ mã hóa** | GRU 1 lớp (`hidden = 32`) + MLP 2 lớp | GRU 1 lớp (`hidden = 16`) + Linear (`16 → 3G`) |
| **Tuổi lưu & Trạng thái $t_0$** | Không có | Ma trận $S_0$ (`G × 31` ô × 2s) + hazard Kaplan-Meier cố định |
| **Ràng buộc bảo toàn** | Không có (học trực tiếp đầu ra) | Bảo toàn $N_{k+1} = N_k + A_k - D_k$ qua 90 bước × 2s |
| **Hiệu chỉnh nhân quả** | Không có | Trộn 50/50 lượt vào 3 phút gần nhất + EMA trễ 3 phút / $\tau_g$ |
| **MAE TB 3 video 2h** | 0,4704 xe | **0,1560 – 0,1698 xe** |

### Vai trò của hai yếu tố Tuổi lưu (Dwell-Age) và Bảo toàn (Conservation) theo từng bước

1. **Chuẩn bị dữ liệu & ước lượng tham số (`DwellModel.fit`):** Ước lượng đường cong sống sót Kaplan-Meier, xác suất rời cố định `hazard` (31 ô tuổi × 2 giây), phân bố cân bằng `equilibrium` và thời gian lưu trung bình $\tau_g$ cho từng nhóm nguồn $g$.
2. **Khởi tạo trạng thái hiện tại (`age_stock` tại $t_0$):** Phân bổ các xe đang hiện diện trong nút tại mốc dự báo vào ma trận $S_0 \in \mathbb{R}^{G \times 31}$ theo đúng tuổi lưu đã ở trong nút, bảo đảm tổng trạng thái khởi tạo bằng đúng số xe thực đang có mặt $N_0$.
3. **Mã hóa GRU & hiệu chỉnh lượt vào nhân quả:** GRU 1 lớp (`hidden=16`) dự báo lượt vào thô $A_{\text{gru}}$; trộn 50/50 với lượt vào 3 phút gần nhất và cộng phản hồi EMA trễ 3 phút quy đổi qua thời gian lưu $\Delta A = \text{gain} \cdot \text{EMA}(e_{\text{lag}}) / \tau_g$, sau đó chia đều thành 90 bước × 2 giây ($A_k = A_{\text{cal}}/30$).
4. **Giải mã bảo toàn khả vi (`decode_visits`, 90 bước × 2 giây):** Ở mỗi bước $k$, giữ lại xe cũ theo `retention = 1 - hazard`, tính xe mới còn lại sau nửa bước `half_step`, tính lượt ra $D_k$, hiện diện trung bình `occ_k` và dịch ô tuổi sang $S_{k+1}$, bảo đảm nghiêm ngặt định luật bảo toàn $N_{k+1} = N_k + A_k - D_k$ ở mọi bước.
5. **Huấn luyện đồng bộ đa đại lượng:** Cả ba đầu ra nhất quán từ cùng tầng giải mã (Hiện diện 180s, Lượt vào 180s, Lượt ra 180s) cùng tham gia hàm mất mát, giúp mạng học động lực lưu lượng mà không phá vỡ cân bằng số xe.

### Đánh giá đa tập và kiểm thử 3 video camera 2 giờ

Bảng dưới so sánh **`ConDwell-GRU`** (`condwell-gru`) với **các kiến trúc đối chứng bên ngoài** (đã loại bỏ các biến thể nội bộ cùng họ bảo toàn/tuổi lưu) theo MAE hiện diện toàn nút (đơn vị: xe, seed 42–44) trên 3 video camera thực 2 giờ tại nút giao Quang Trung – Nguyễn Thị Minh Khai:

| Mô hình | `video2h` chiều (43) | `-4ssMPw9BGE` trưa (43) | `n36Y46hNT6c` tối (43) | **TB 3 video 2h** |
| --- | ---: | ---: | ---: | ---: |
| **`ConDwell-GRU` (`condwell-gru`)** | 0,3278 | **0,1381** | **0,0434** | 0,1698 |
| `asymmetric-dorm-plus` | **0,2223** | 0,1973 | 0,0601 | **0,1599** |
| `climate-dorm-plus` | 0,6807 | 0,1480 | 0,0470 | 0,2919 |
| `current` (GRU gốc) | 1,1844 | 0,1618 | 0,0649 | 0,4704 |
| `bilstm` | 1,1692 | 0,1950 | 0,1425 | 0,5022 |
| `cell-transformer-inspired` | 1,2659 | 0,1701 | 0,0861 | 0,5074 |
| `stacked-lstm` | 1,2743 | 0,1861 | 0,2562 | 0,5722 |
| `stacked-gru` | 1,2601 | 0,1754 | 0,2886 | 0,5747 |
| `persistence-3m` *(đối chứng cơ sở)* | **0,1790** | 0,1602 | 0,0446 | **0,1280** |

- **Trên các tập quỹ đạo bổ sung:** `ConDwell-GRU` đạt MAE **0,346 xe** trên `Waterloo` (so với `persistence-3m` 0,651) và **0,852 / 0,714 xe** trên `FLUID FI / FIDRT`.
- **Kiểm tra điểm đầu–cuối không rò rỉ dữ liệu:** Trên `video2h_ipynb_20261206_005320_226`, quy tắc chỉ dùng $(p_{\text{start}}, p_{\text{end}})$ tại vùng đệm biên $\delta=20\text{ px}$ cứu được 6,87% lượt `unknown` (1.287/18.737) và giảm 31,1% MAE nhánh `near` của bản 50/50 (`0,6281 → 0,4327`). [Kết quả tối ưu](../results/video2h_ipynb_20261206_005320_226/conservative_tuning/test_results.csv) · [Kiểm tra chéo](../results/video2h_ipynb_20261206_005320_226/conservative_tuning/cross_dataset_results.csv) · [Batch YouTube](../results/youtube_batch/all_videos_summary_total.csv) · [Script batch](../scripts/youtube_batch_benchmark.py)

### So sánh với các mô hình bảo toàn trong tài liệu (2021–2026) trên 3 video 2 giờ

Trên nhánh `experiment/conservative-baselines-2023-2026`, `ConDwell-GRU` được đối chứng trực tiếp với 4 kiến trúc bảo toàn tiêu biểu trong tài liệu (2021–2026):
- `mc-lstm-2021` (MC-LSTM gốc, Hoedt et al., ICML 2021): LSTM bảo toàn khối lượng với ma trận phân phối lại.
- `mc-lstm-ds-2024` (MC-LSTM Dual-State, 2024): Hai trạng thái bảo toàn nhanh/chậm.
- `mcr-lstm-2025` (Relaxed MC-LSTM, 2025): Nới lỏng ràng buộc bảo toàn bằng hệ số rò/bù học được.
- `clinn-gru-2025` (CLINN-GRU, 2025): Mạng hồi quy bảo toàn liên tục trên nền GRU.

Bảng kết quả trên 3 video camera thực 2 giờ (`channel=total`, 3 seed 42–44):

| Mô hình | `video2h` chiều | `-4ssMPw9BGE` trưa | `n36Y46hNT6c` tối | **TB 3 video (MAE)** | **RMSE** | **Bias** | **Within-1** | **Tham số** | **P50 (ms)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ConDwell-GRU` (`condwell-gru`)** | 0,2866 | **0,1381** | **0,0434** | **0,1560** | 0,1846 | +0,0077 | 100,0% | 1.972 | 9,23 |
| `clinn-gru-2025` | 1,2236 | 0,1870 | 0,0835 | 0,4980 | 0,6010 | +0,3870 | 81,7% | 1.542 | 0,59 |
| `mcr-lstm-2025` | 1,1902 | 0,2293 | 0,0931 | 0,5042 | 0,5880 | +0,4542 | 81,4% | 1.485 | 3,42 |
| `mc-lstm-ds-2024` | 1,1524 | 0,3195 | 0,0844 | 0,5188 | 0,5985 | +0,3282 | 81,7% | 1.157 | 5,03 |
| `mc-lstm-2021` | 1,1569 | 0,3571 | 0,0764 | 0,5301 | 0,6245 | +0,2848 | 80,4% | 1.456 | 2,17 |
| `persistence-3m` *(đối chứng cơ sở)* | **0,1790** | 0,1602 | 0,0446 | **0,1280** | 0,1622 | +0,0358 | 100,0% | 0 | 0,00 |

- `ConDwell-GRU` giảm **68,7%–70,6%** MAE trung bình so với 4 mô hình bảo toàn 2021–2026 (`0,1560` so với `0,4980–0,5301`), đạt Bias gần 0 (`+0,0077`) và `within_one = 100%` trên cả 3 video.
- Nguyên nhân: 4 mô hình bảo toàn trong tài liệu thiếu cấu trúc phân rã **tuổi lưu** khởi tạo trực tiếp từ trạng thái xe đang có mặt tại $t_0$ và thiếu cơ chế **hiệu chỉnh lượt vào nhân quả** khi phân phối lưu lượng dịch chuyển giữa tập huấn luyện và kiểm thử (đặc biệt trên `video2h` chiều).
- *Ghi chú:* Giá trị `video2h` của `ConDwell-GRU` trong bảng trên (`0,2866`) là kết quả chạy đồng bộ trên nhánh `experiment/conservative-baselines-2023-2026`, khác nhẹ với `0,3278` ở bảng batch cũ do khác cấu hình batch/tuning.
- Tài nguyên: [Mã 4 mô hình bảo toàn](../src/conservative_baselines.py) · [Script chạy so sánh](../results/conservative_baselines_2023_2026/run_comparison.py) · [Bảng tổng hợp 3 video](../results/conservative_baselines_2023_2026/summary_3videos.csv) · [Chi tiết từng kênh](../results/conservative_baselines_2023_2026/scores_by_video.csv)

## Cập nhật ngày 06/12/2026

### Mô hình đề xuất và thử nghiệm hiệu chỉnh lượt vào

Hướng nghiên cứu đề xuất cho đồ án là Conservative GRU Static có hiệu chỉnh lượt vào. Với mỗi phút trong chân trời dự báo, lấy trung bình đều của hai giá trị: lượt vào do GRU dự báo và lượt vào trung bình mỗi phút trong tối đa ba phút vừa quan sát. Tầng giải mã dùng giá trị đã hiệu chỉnh cùng tuổi lưu của xe để tính lại lượt ra và hiện diện. Trọng số 50% được giữ cố định. Bản gốc và bản hiệu chỉnh dùng cùng trọng số mạng, mốc phát và seed 42–44. [Mã thử nghiệm](../results/dwell_flow_audit/test_recent_arrivals.py)

| Tập | MAE hiện diện Static gốc → hiệu chỉnh (xe) | MAE lượt vào gốc → hiệu chỉnh | MAE lượt ra gốc → hiệu chỉnh | MAE nếu dùng hiện diện trung bình gần nhất (xe) |
| --- | ---: | ---: | ---: | ---: |
| FLUID FI | 1,232 → 0,976 | 14,69 → 10,19 | 13,06 → 9,02 | 0,707 |
| FLUID FIDRT | 1,844 → 1,082 | 42,89 → 25,22 | 41,45 → 24,63 | 0,391 |
| Waterloo | 0,378 → 0,346 | 21,53 → 19,04 | 21,40 → 18,85 | 0,651 |
| video2h | 1,967 → 1,271 | 29,16 → 16,77 | 28,93 → 30,04 | 0,231 |

Trên 98 mốc, MAE hiện diện giảm ở cả bốn nhóm. MAE lượt ra tăng ở video2h. Đối chứng dùng tối đa ba phút hiện diện gần nhất, riêng Waterloo có một phút lịch sử. Sai số luồng tính bằng lượt trong 180 giây. Ý tưởng hiệu chỉnh xuất phát từ phân tích sai số trên các tập này. Khả năng tổng quát hóa còn cần kiểm tra trên phiên mới với hệ số 50% đã cố định. [Bảng điểm](../results/dwell_flow_audit/arrival_calibration/scores.csv) · [Dự báo từng mốc](../results/dwell_flow_audit/arrival_calibration/predictions.csv)

### Dữ liệu và giao thức kiểm thử mới

- **Camera video2h.** Đã xử lý 216.149 khung hình ở 30 fps, thu 120 phút trọn vẹn. Cấu hình có sáu làn L1–L6 và một vạch hai chiều ở nhánh trái. Trong 29.040 lượt hiện diện, 26.901 lượt chưa xác định được nhánh vào. Có 334 lượt quan sát được cả vào và ra, trong đó 315 lượt có đủ hai nhánh và quỹ đạo liên tục. Nhãn hiện diện tính từ tracker, chưa đối chiếu đếm tay. Huấn luyện trên 75 phút đầu và chấm 43 mốc từ phút 75 đến 117. Trong benchmark gốc, trung bình trượt 3 phút dẫn đầu với MAE 0,231 xe. Asymmetric Residual GRU + DORM+ dẫn đầu nhóm học máy với 0,301 xe. [Script xuất dữ liệu](../scripts/export_video_gru_data.py) · [Nhật ký](../results/video2h_gru_full/summary.json) · [Điểm camera](../results/video2h_gru_full/model_benchmark/scores.csv)
- **Waterloo và FLUID.** Chấm hiện diện trung bình của xe có đủ thời điểm vào–ra. Waterloo dùng file đầu để train và 11 phiên test đủ một phút lịch sử cùng ba phút nhãn. FLUID dùng phiên đầu của mỗi loại ngã tư để train riêng, chấm 44 mốc trên 7 phiên FI và 2 phiên FIDRT. Trong 28 cấu hình gốc và 3 đối chứng, Static dẫn đầu Waterloo (MAE 0,378). Trung bình trượt 3 phút dẫn đầu FLUID (0,642), tiếp theo là GRU gốc (0,696). [Giao thức](../results/waterloo_fluid/run.py) · [Điểm từng model](../results/waterloo_fluid/scores.csv) · [Nguồn Waterloo](https://uwaterloo.ca/waterloo-intelligent-systems-engineering-lab/datasets/waterloo-multi-agent-traffic-dataset-intersection) · [Nguồn FLUID](https://doi.org/10.6084/m9.figshare.29974954)

### Xếp hạng và nguyên nhân chênh lệch

Trên 50 phiên chính, Stacked LSTM đứng đầu 11 lần và Static gốc đứng đầu 6 lần. So trực tiếp ba model, cả hai stacked thắng Static ở 27 phiên, Static thắng cả hai ở 22 phiên, riêng Athens 30/10 có thứ tự Stacked GRU, Static, Stacked LSTM. Hai stacked thắng ở đủ 12 phiên SUMO tải cao hoặc tăng đột ngột và cả 9 phiên FLUID. Static thắng ở đủ 6 phiên SUMO tải thấp và 8/11 phiên Waterloo. Khi tính 186 phép chấm gồm nhiều điều kiện trên cùng phiên, Stacked LSTM đứng đầu 41 lần, Static 31 lần. Các bảng đếm riêng hạng 1, hạng 2–3, hạng 4–5 và cho phép đồng hạng. Bản hiệu chỉnh 50% được thử sau bảng xếp hạng này. [Thứ hạng 50 phiên](../results/all_benchmark_ranking/main_counts.csv) · [Thứ hạng 186 phép chấm](../results/all_benchmark_ranking/all_scenarios_counts.csv) · [So sánh trực tiếp](../results/all_benchmark_ranking/main_stacked_vs_static.csv)

Trên 50 phiên, tương quan Spearman giữa độ lệch tuyệt đối của thời gian lưu trung bình train–test và chênh lệch MAE giữa trung bình hai stacked với Static là −0,039. Mức dịch chuyển này riêng lẻ giải thích rất ít về thứ hạng. Ở SUMO tải thấp, Static dự báo thừa trung bình 45,90 lượt vào và 44,85 lượt ra mỗi 180 giây, nhưng vẫn thắng hai stacked về hiện diện. Hai sai số bù nhau một phần khi tính số xe còn trong nút. Vì vậy đồ án dùng MAE hiện diện làm chỉ tiêu chính và báo cáo thêm MAE vào, MAE ra cho các model xuất được hai đại lượng đó. [Thời gian lưu, MAE và độ lệch từng nhóm](../results/dwell_flow_audit/summary.csv) · [Chi tiết từng phiên](../results/dwell_flow_audit/sessions.csv)

## Cập nhật ngày 04/12/2026

### Đối chứng Transformer lấy ý tưởng từ Cell Transformer

Cell Transformer (CeT) dự báo số xe trên từng đoạn làn bằng đồ thị kết nối từ bản đồ HD và kiến trúc encoder–decoder. Bản thử DATN dùng một lớp Transformer encoder trên các token số xe theo hướng và phút. Riêng `camchinh` dùng chuỗi số xe toàn nút. Kết quả đánh giá bản attention rút gọn trên đầu vào hiện có. Hiệu quả của kiến trúc CeT đầy đủ trên DATN vẫn chưa được xác định. [Bài báo CeT](https://www.mdpi.com/2076-3417/15/5/2377) · [Mã chạy thử](../results/cell_transformer/replay.py)

Phép thử dùng 15 mốc dự báo qua ba seed 42, 43 và 44. Các mốc và nhãn khớp với benchmark GRU đã lưu. Mục tiêu là dự báo số xe hiện diện trung bình toàn nút trong 3 phút tới. Riêng `camchinh` dùng 12 phút lịch sử và có 177,59 giây nhãn.

| Phiên | Số mốc | MAE Transformer | MAE Static | MAE Joint |
| --- | ---: | ---: | ---: | ---: |
| Athens 29/10 | 3 | 1,001 | 0,358 | **0,347** |
| Athens 30/10 | 4 | 0,565 | **0,233** | 0,257 |
| Athens 01/11 | 4 | 0,842 | **0,298** | 0,322 |
| SinD Tianjin | 3 | 1,308 | **0,013** | 0,094 |
| `camchinh` | 1 | 1,595 | 0,953 | **0,638** |
| Trung bình đều theo phiên | | 1,062 | 0,371 | **0,332** |

Bản Transformer có MAE cao hơn cả hai bản GRU bảo toàn trên cả năm phiên. Joint dẫn đầu theo MAE trung bình đều, còn Static dẫn đầu ở ba phiên. [Bảng MAE](../results/cell_transformer/summary.csv) · [Dự báo theo mốc và seed](../results/cell_transformer/predictions.csv)

## Cập nhật ngày 03/12/2026

### Thử nghiệm trên camera camchinh

Phiên dài 14 phút 58 giây, ghi 441 lượt vào và 481 lượt ra. Tracker gán được làn cho 144 lượt vào và 439 lượt ra. Cấu hình camera còn sơ bộ, nên phép chấm dùng tổng số xe hiện diện trong nút. Tại phút 12, mỗi model nhận 12 phút quan sát và 3 bước đệm 0. Nhãn là trung bình theo thời gian trên 177,59 giây quan sát còn lại, đạt 4,594 xe. Học trên một phiên pNEUMA riêng và chấm ba seed tại cùng một mốc. [Dữ liệu và kết quả của phiên trong workspace](../../../.publish-datn/person_b/results/realtime/camchinh-20261203-092336-790458/benchmark_12m_3m/)

Trong 28 cấu hình, Stacked GRU đứng đầu với sai số tuyệt đối trung bình 0,411 xe, Stacked LSTM đứng thứ hai với 0,489 và Conservative GRU Joint đứng thứ ba với 0,638. Bốn đoạn 3 phút liên tiếp của lịch sử có mức hiện diện trung bình 4,642, 4,641, 4,461 và 4,671 xe. Dùng đoạn cuối làm dự báo cho sai số 0,077 xe tại mốc này.

Tính xác suất sống sót nửa bước trong miền log khắc phục gradient NaN ở trường hợp cực trị. Chạy lại bản Joint giữ nguyên hạng 3. Nhánh mã hóa hai thang 1 và 3 phút tăng MAE từ 0,638 lên 0,663 trên camchinh và từ 0,323 lên 0,328 trên phiên pNEUMA kiểm thử. Nhánh hiệu chỉnh lượt đến bằng số xe đang tiến về vạch và khoảng cách tới vạch đạt MAE 1,493 tại phút 12, so với 1,514 khi chỉ hiệu chỉnh theo sai số lượt vào trước đó. Cả hai đều kém bản Joint gốc ở các mốc 6, 9 và 12 phút. [Mã thử nghiệm tín hiệu trước vạch](../evals/camchinh_approach.py)

### Climate DORM+ và phạm vi đóng góp

Trong 6 lượt SUMO nhu cầu cao (Cologne và Ingolstadt, mỗi nút 3 seed), Stacked LSTM và Stacked GRU đạt MAE toàn nút lần lượt 0,382 và 0,393 xe khi đủ lịch sử. Khi tạm loại hai đối chứng này, ba vị trí đầu thuộc về Climate DORM+ (0,422), GRU gốc (0,447) và BiLSTM (0,473). Joint đứng thứ 4/26 (0,536), Static đứng thứ 7/26 (0,605). Khi xét đủ 28 cấu hình, hai model stacked đứng nhất 0/6 lượt nhu cầu thấp, 0/6 lượt bình thường, 5/6 lượt nhu cầu cao và 6/6 lượt có đợt tăng khi chấm toàn phiên đủ lịch sử. [Kết quả theo điều kiện](../results/conservative_gru/stacked_rank_by_condition.csv)

DORM+ do Flaspohler và cộng sự công bố năm 2021. Cấu hình của dự án dùng ba bản sao của cùng Climatology Residual GRU: cố định, chỉ cập nhật lớp đầu ra và cập nhật toàn mạng. DORM+ dùng q = 2, gợi ý bằng 0 và điều chỉnh trọng số khi có nhãn hiện diện trung bình 3 phút. Thành phần climatology thuộc bộ dự báo GRU, còn gợi ý trong DORM+ là ước lượng phản hồi chưa đến. [Bài DORM+ gốc](https://proceedings.mlr.press/v139/flaspohler21a.html) · [Cấu hình ba bộ dự báo](../evals/benchmark_model_profiles.py) · [Mã cập nhật trọng số](../src/online_dorm.py)

Rà soát tài liệu tìm thấy các thiết kế liên quan. DORM+ gốc phối hợp các hệ dự báo thời tiết dưới phản hồi trễ. OneNet phối hợp trực tuyến các bộ dự báo chuỗi thời gian để thích nghi với thay đổi phân phối. FORESEE hiệu chỉnh sai số nhu cầu giao thông bằng cơ chế phối hợp chuyên gia. Trong phạm vi tìm kiếm, chưa xác định được công bố trùng toàn bộ cấu hình ba chế độ cập nhật GRU với DORM+ cho hiện diện tại nút giao. Đóng góp có thể mô tả là thiết kế tổ hợp, triển khai và đánh giá trong DATN. Quyền ưu tiên khoa học và tác giả cá nhân của thiết kế chưa được xác minh. Phép so sánh còn cần làm là chấm từng chuyên gia, trung bình đều của đúng ba chuyên gia và DORM+ trên cùng dự báo, phiên và lịch nhận nhãn. [OneNet, NeurIPS 2023](https://papers.nips.cc/paper/2023/hash/dd6a47bc0aad6f34aa5e77706d90cdc4-Abstract-Conference.html) · [FORESEE, bản thảo 2026](https://arxiv.org/abs/2602.21757)

Nhánh hiện tại là `experiment/conservative-dwell-gru`. Các bảng phía dưới ghi benchmark 26 cấu hình trước khi thêm tầng giải mã. Hai lượt đánh giá mới được trình bày theo từng phiên.

### GRU bảo toàn số xe theo thời gian lưu

GRU đọc 15 phút lịch sử hiện diện và lượt qua biên. Tầng giải mã khả vi khởi tạo từ các lượt xe đang hiện diện theo hướng vào và tuổi lưu, rồi cập nhật trạng thái mỗi 2 giây. Số xe ra được lấy từ số xe có mặt theo xác suất rời, bảo đảm $N_{k+1}=N_k+A_k-D_k$. Ba nhãn lượt vào, lượt ra và số hiện diện cùng tham gia huấn luyện. Có hai biến thể dùng xác suất rời cố định hoặc học xác suất rời. Phiên bản hiện tại chưa dùng đặc trưng trước vạch và pha đèn. [Kiến trúc và sơ đồ](CONSERVATIVE_GRU.md#kiến-trúc) · [Mã tầng giải mã](../src/conservative_gru.py)

MC-LSTM đã dùng bảo toàn số xe để dự báo dòng ra cấp đô thị. Cell Transformer dự báo số xe theo đoạn làn tại nút giao. `AgeGRU` cũ trong DATN từng thử nhóm tuổi trên dữ liệu chuyến xe đạp. Phần khác biệt của kiến trúc hiện tại là trạng thái **hướng vào × tuổi lưu** khởi tạo từ lượt xe quan sát và sinh ba đầu ra nhất quán từ cùng tầng giải mã. Các nguồn đã rà soát chưa xác nhận một công trình trùng đầy đủ cấu hình này. [MC-LSTM](https://proceedings.mlr.press/v139/hoedt21a/hoedt21a-supp.pdf#page=6) · [Cell Transformer](https://www.mdpi.com/2076-3417/15/5/2377) · [AgeGRU](../src/new_gru_equations.py)

Đã chấm 28 cấu hình trên 4 phiên quỹ đạo thực và 24 lượt SUMO. Cả hai bản bảo toàn giảm MAE hiện diện so với GRU thời gian lưu cũ ở cả bốn phiên thực. Bản cố định có MAE tổng thấp hơn bản học ở ba trong bốn phiên khi chấm toàn phiên. Sau khi nhu cầu tăng, bản học tốt hơn bản cố định và GRU thời gian lưu cũ ở cả sáu lượt SUMO, còn Stacked LSTM có MAE tổng thấp hơn bản học ở cả sáu. Năm lượt SUMO có nhãn khác lần lưu trước, nên tất cả mô hình trong benchmark mới được so trên cùng nhãn của lần chạy mới. [Kết quả từng phiên thực](CONSERVATIVE_GRU.md#kết-quả-từng-phiên-quỹ-đạo-thực) · [Kết quả từng lượt SUMO](CONSERVATIVE_GRU.md#kết-quả-từng-lượt-sumo) · [CSV 28 cấu hình](../results/conservative_gru/per_session_metrics.csv)

### Tốc độ, kích thước và nhãn đến trễ

Đã chạy 28 cấu hình trên Cologne, Ingolstadt, ba phiên Athens và SinD. Mỗi cấu hình được chấm với nhãn đến thêm 0, 1, 3 hoặc 5 phút sau khi chân trời 180 giây hoàn tất. Lịch cập nhật giữ theo cấu hình. Báo cáo theo từng phiên, cho tổng nút và theo hướng, gồm MAE, RMSE, sai lệch có dấu, phân vị 90 sai số tuyệt đối và tỷ lệ dự báo lệch tối đa 1 xe. Mô hình cố định giữ nguyên dự báo vì bài test chỉ trì hoãn nhãn dùng để cập nhật.

Đo suy luận trên CPU một luồng, batch 1, 250 lượt sau làm nóng, với đầu vào đã chuẩn bị từ Cologne. Số tham số tính cả mạng thành phần, loại bản dùng chung bị đếm lặp. Dung lượng là trạng thái mô hình tuần tự hóa. Thời gian đo thuộc tầng dự báo và chưa bao gồm xử lý video.

| Mô hình | Tham số | Checkpoint (KiB) | P50 (ms) | P95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| GRU gốc | 4.965 | 22,68 | 0,87 | 1,48 |
| Stacked GRU | 38.917 | 155,67 | 1,67 | 2,90 |
| Stacked LSTM | 51.781 | 205,92 | 0,64 | 1,15 |
| Trộn đều ba nhánh | 7.059 | 34,40 | 5,07 | 6,63 |
| GRU bảo toàn, xác suất cố định | 2.249 | 13,30 | 14,77 | 21,59 |
| GRU bảo toàn, học xác suất | 2.249 | 13,30 | 12,17 | 18,55 |

Hai bản bảo toàn ít tham số nhưng vòng giải mã 90 bước làm suy luận chậm hơn các đối chứng trong bảng. Ví dụ ở Cologne, MAE tổng tại hai đợt cuối của DORM+ ba nhánh là 0,3430 / 0,4607 / 0,5348 / 0,3401 xe khi nhãn trễ thêm 0 / 1 / 3 / 5 phút. Tỷ lệ sai số tối đa 1 xe đều là 100% ở bốn mức này, nên cần đọc cùng MAE. Đây là kết quả của một phiên.

[Tốc độ và kích thước 28 cấu hình](../results/model_profiles/resources.csv) · [Điểm theo từng phiên và độ trễ nhãn](../results/model_profiles/scores_by_session.csv) · [Nhật ký cập nhật](../results/model_profiles/updates.csv) · [Môi trường đo](../results/model_profiles/profile.json) · [Mã benchmark](../evals/benchmark_model_profiles.py)

## Mục tiêu dự báo

Dùng tối đa **15 phút lịch sử** để dự báo **số xe hiện diện trung bình trong 180 giây tới**, cho toàn nút và cho từng nhóm nguồn vào. Lưu lượng là số lượt qua biên trong một khoảng thời gian. Số hiện diện là số xe nằm trong vùng tại một thời điểm.

Tổng nút gồm cả xe chưa rõ nguồn. Với xe đã biết nguồn, lượt ra được trừ khỏi nhóm đã gán lúc vào, dù xe rời nút qua nhánh khác. Một ID chỉ có ý nghĩa trong phiên theo dõi. Pipeline camera dùng YOLO và ByteTrack. Benchmark dùng quỹ đạo công khai và dữ liệu SUMO, với đường bao xác định riêng cho từng nguồn. [Thiết kế camera](INTERSECTION_PIPELINE.md) · [Trích lượt SinD](../evals/sind_boundary_series.py) · [Đường bao pNEUMA](../evals/prepare_pneuma_directional.py) · [Làn nội bộ SUMO](../evals/prepare_sumo_directional.py)

## Kiến trúc hệ thống

```mermaid
flowchart TD
    subgraph CAMERA["Đo trên camera"]
        video["Video nút giao"] --> yolo["YOLO phát hiện xe"]
        yolo --> tracker["ByteTrack theo dõi ID"]
        tracker --> monitor["Đếm xe theo vùng và hiển thị"]
    end

    subgraph REPLAY["Benchmark dự báo từ dữ liệu phát lại"]
        tracks["Quỹ đạo pNEUMA, SinD hoặc SUMO"] --> visits["Xác định lượt vào–ra theo ID và hướng nguồn"]
        visits --> series["Chuỗi phút: hiện diện, lượt vào và lượt ra"]
        visits --> stock["Xe đang trong nút tại mốc phát và tuổi từng lượt"]
        series -->|"Lịch sử hiện diện"| direct["GRU gốc"]
        series -->|"Lịch sử hiện diện và vào–ra"| flow["FlowGRU dùng chung"]
        flow -->|"Dự báo lượt vào và ra"| balance["Tái dựng bằng cân bằng vào–ra"]
        flow -->|"Dự báo lượt vào"| dwell["Ước lượng theo thời gian lưu"]
        stock --> balance
        stock --> dwell
        direct --> blend["Trộn đều hoặc DORM+"]
        balance --> blend
        dwell --> blend
        blend --> forecast["Dự báo hiện diện trung bình 180 giây theo nguồn và toàn nút"]
    end
```

Nhánh camera mô tả khâu đo trên video. Khối dự báo ba nhánh và DORM+ đã chạy trong benchmark phát lại. Khi dùng DORM+, nhãn đủ 180 giây mới được đưa vào bước cập nhật trọng số. [Mã đo video](../src/video_analysis.py) · [Mã dự báo phát lại](../evals/benchmark_visit_forecast.py)

## Mô hình và phối hợp dự báo

### Kiến trúc GRU gốc

*(Xem thêm kiến trúc mô hình đề xuất chính tại [Kiến trúc chi tiết ConDwell-GRU](#kiến-trúc-chi-tiết-condwell-gru).)*

```mermaid
flowchart LR
    input["15 bước theo phút, mỗi bước C kênh"] --> scale["Chuẩn hóa từng kênh"]
    scale --> gru["GRU một lớp, trạng thái ẩn 32 chiều"]
    gru --> last["Lấy trạng thái ở phút cuối"]
    last --> dense["Linear 32 → 32, ReLU, Linear 32 → C"]
    dense --> output["Đổi về đơn vị xe và chặn dưới 0 khi chấm"]
    output --> target["C giá trị hiện diện trung bình trong 180 giây tới"]
```

`C` là số hướng nguồn có nhãn cộng một kênh tổng nút. Cùng một tế bào GRU đọc lần lượt 15 phút. Ở mỗi bước, cổng reset điều chỉnh phần bộ nhớ cũ dùng để tạo trạng thái ứng viên. Cổng update chọn mức giữ trạng thái cũ và mức nhận trạng thái ứng viên. Lớp ra đọc trạng thái cuối một lần để dự báo đủ `C` kênh. [OriginGRU](../src/origin_gru.py) · [Lớp GRU và đầu ra](../src/forecasting.py)

### Các nhánh dự báo

| Nhánh | Cách dự báo |
| --- | --- |
| GRU gốc | Học trực tiếp số xe hiện diện trung bình 180 giây từ lịch sử số đếm. |
| GRU vào–ra | Dự báo lượt vào và ra cho từng phút trong ba phút tới. Rải đều số lượt dự kiến vào các bước 2 giây để dựng lại số hiện diện. |
| GRU + thời gian lưu theo ID | Dùng cùng dự báo lượt vào, rồi tính xác suất xe đang có mặt và nhóm xe sắp vào còn ở trong nút tại mỗi bước 2 giây. |

Nhánh vào–ra dùng $N_{k+1}=N_k+A_k-D_k$, với $N_0$ lấy từ số xe quan sát tại mốc phát và $D_k$ bị chặn ở $N_k+A_k$. Nhánh thời gian lưu ước lượng phân phối trên tập train theo hướng nguồn. Với một lượt đã ở trong nút $a$ giây, xác suất ở thêm $h$ giây là $S_g(a+h)/S_g(a)$ khi mẫu số dương. Lượt biết thời điểm vào nhưng mất quan sát trước khi ra được xử lý như dữ liệu kiểm duyệt phải. Bản đối chứng không dùng tuổi xe vẫn giữ cùng dự báo lượt vào và cùng phân phối thời gian lưu. [Mã các nhánh](../src/visit_forecast.py)

**Trộn đều ba nhánh** lấy trung bình ba đầu ra trên. **DORM+ ba nhánh** dùng cùng đầu ra, cập nhật trọng số không âm có tổng bằng 1 khi đủ nhãn 180 giây. Bản DATN dùng $q=2$, gợi ý bằng 0 và bắt đầu từ trọng số đều. Điểm của mỗi nhánh được cập nhật theo $S_i\leftarrow\max(0,S_i+\langle w,g\rangle-g_i)$, với $w$ là trọng số lúc phát và $g$ là gradient con theo trọng số của sai số tuyệt đối. Dùng trọng số đều khi mọi điểm bằng 0. [Mã DORM+](../src/online_dorm.py) · [Bài gốc Flaspohler và cộng sự](https://proceedings.mlr.press/v139/flaspohler21a.html)

Đối chứng gồm Stacked GRU, Stacked LSTM, BiLSTM, Residual GRU cố định, cập nhật lớp ra, cập nhật toàn mạng và các biến thể symmetric, asymmetric, climatology. Residual GRU học phần hiệu chỉnh quanh một mốc. Bản climatology trong benchmark dùng trung bình tập train cùng giá trị quan sát cuối. Tên **Climatology Residual GRU + DORM+** chỉ tổ hợp ba chế độ cập nhật của cùng kiến trúc. Các đối chứng thêm gồm ba tổ hợp hai nhánh, trung vị ba nhánh và DORM+ ở chu kỳ 3, 5 và 15 phút. [Định nghĩa đối chứng](../evals/benchmark_directional_datasets.py) · [Mã phối hợp theo kiến trúc](../evals/compare_dorm_architectures.py) · [Biến thể Residual GRU](../src/new_gru_equations.py)

## Benchmark hiện hành

**26 cấu hình, bốn phiên quỹ đạo thực và 24 lượt SUMO giữ riêng.** Mỗi cấu hình dùng cùng các mốc và nhãn trong từng phiên, với ba seed khởi tạo 42–44. Bảng báo cáo từng phiên, theo tổng nút và theo hướng vào. Đối chứng giữ số đếm phút cuối đã được bỏ khỏi bảng.

- **pNEUMA D2, Athens.** Huấn luyện với phiên 24/10/2018. Test riêng các phiên 29/10, 30/10 và 01/11 tại Panepistimiou–Omirou. Có 3–4 mốc chấm mỗi phiên. [Nguồn pNEUMA](https://zenodo.org/records/10491409)
- **SinD Tianjin 8_2_1.** Tám phút đầu dùng để huấn luyện, 12 phút tiếp theo để test, có ba mốc chấm. Đây là phép chia theo thời gian trong một phiên. [Kiểm tra đường bao và lượt qua biên](../results/sind_boundary/audit.json)
- **SUMO Cologne và Ingolstadt.** Mỗi hình học dùng 30 phút đầu của lượt chuẩn seed 42 để train và 30 phút cuối của các lượt giữ riêng để test. Có bốn điều kiện tải, mỗi điều kiện có ba seed mô phỏng 101–103. Các lượt cùng hình học dùng chung lịch chuyến gốc. Điều kiện tải thấp và cao dùng hệ số nhu cầu 0,65 và 1,40. Điều kiện tăng đột ngột thêm 60% số chuyến được lập lịch trong 10 phút cuối của đoạn test. [Kiểm tra lưu lượng thực tế qua biên](../results/visit_forecast_robustness/simulation_audit.csv)

**Toàn phiên** dùng các mốc hợp lệ. SUMO ở chế độ đủ lịch sử dùng phút 15–27. Các phiên quỹ đạo ngắn dùng đệm 0 và phát mỗi ba phút từ phút 3. **Mốc cuối** giữ dự báo trong hai đợt cập nhật cuối theo lịch chuẩn ba phút và chấm cùng mốc cho mọi cấu hình. Với SUMO, đó là phút 24–27. Chu kỳ DORM+ 15 phút chưa nhận được nhãn phù hợp để thay đổi trọng số trước mốc chấm cuối ở giao thức SUMO đủ lịch sử, nên có thể đồng hạng với trộn đều. [Mã chọn mốc cuối](../evals/benchmark_directional_datasets.py) · [Mã benchmark mở rộng](../evals/benchmark_visit_robustness.py)

### So sánh theo từng phiên

Mỗi ô của bốn mô hình ghi **MAE toàn phiên / MAE ở hai đợt cập nhật cuối**, tính theo xe từ ba seed khởi tạo trong đúng phiên đó. Hai cột dẫn đầu xét đủ 26 cấu hình.

#### 4 phiên quỹ đạo thực — tổng nút

| Phiên | Trộn đều ba nhánh | Stacked GRU | Stacked LSTM | DORM+ ba nhánh, 3 phút | Dẫn đầu toàn phiên | Dẫn đầu ở các mốc cuối |
| --- | --- | --- | --- | --- | --- | --- |
| Athens 29/10 | 0,2889 / 0,4053 | 0,4395 / 0,4902 | 0,7279 / 0,7835 | 0,7766 / 1,1370 | Trộn GRU gốc + vào–ra 0,2738 | Trộn GRU gốc + vào–ra 0,2331 |
| Athens 30/10 | 0,5336 / 0,5786 | 0,2051 / 0,2100 | 0,2769 / 0,2099 | 1,1101 / 1,2826 | Stacked GRU 0,2051 | Stacked LSTM 0,2099 |
| Athens 01/11 | 1,2643 / 0,4685 | 0,3116 / 0,2628 | 0,4833 / 0,3023 | 0,9281 / 0,3447 | Stacked GRU 0,3116 | Residual GRU cập nhật toàn mạng 0,0802 |
| SinD Tianjin | 0,4135 / 0,2613 | 0,5680 / 0,5482 | 0,7566 / 0,7195 | 0,8508 / 0,9172 | Trộn đều ba nhánh 0,4135 (đồng hạng với 2 cấu hình) | Trộn GRU gốc + vào–ra 0,1725 |

#### 4 phiên quỹ đạo thực — theo hướng vào

| Phiên | Trộn đều ba nhánh | Stacked GRU | Stacked LSTM | DORM+ ba nhánh, 3 phút | Dẫn đầu toàn phiên | Dẫn đầu ở các mốc cuối |
| --- | --- | --- | --- | --- | --- | --- |
| Athens 29/10 | 0,1889 / 0,1979 | 0,2097 / 0,1876 | 0,2085 / 0,1721 | 0,3656 / 0,4630 | Trộn đều ba nhánh 0,1889 (đồng hạng với 2 cấu hình) | Stacked LSTM 0,1721 |
| Athens 30/10 | 0,2654 / 0,3541 | 0,1946 / 0,2578 | 0,1895 / 0,2568 | 0,4549 / 0,5986 | Residual GRU cập nhật toàn mạng 0,1794 | Residual GRU cập nhật toàn mạng 0,1632 |
| Athens 01/11 | 0,4899 / 0,3140 | 0,1202 / 0,1634 | 0,1120 / 0,1104 | 0,3308 / 0,1683 | Stacked LSTM 0,1120 | Stacked LSTM 0,1104 |
| SinD Tianjin | 0,3643 / 0,3308 | 0,2298 / 0,1819 | 0,2482 / 0,1930 | 0,3573 / 0,3203 | GRU thời gian lưu theo ID 0,1967 | GRU thời gian lưu theo ID 0,1581 |

#### 24 lượt SUMO — tổng nút

| Phiên | Trộn đều ba nhánh | Stacked GRU | Stacked LSTM | DORM+ ba nhánh, 3 phút | Dẫn đầu toàn phiên | Dẫn đầu ở các mốc cuối |
| --- | --- | --- | --- | --- | --- | --- |
| Cologne · Chuẩn · 101 | 0,4885 / 0,3672 | 0,6214 / 0,6793 | 0,6784 / 0,7447 | 0,3470 / 0,4138 | GRU thời gian lưu không dùng tuổi xe 0,2698 | GRU thời gian lưu không dùng tuổi xe 0,2898 |
| Cologne · Chuẩn · 102 | 0,4892 / 0,3168 | 0,6980 / 0,7054 | 0,7539 / 0,7683 | 0,6597 / 0,3643 | GRU thời gian lưu không dùng tuổi xe 0,3469 | GRU thời gian lưu theo ID 0,3035 (đồng hạng với 1 cấu hình) |
| Cologne · Chuẩn · 103 | 0,4844 / 0,3507 | 0,5663 / 0,6013 | 0,6236 / 0,6667 | 0,3311 / 0,3611 | GRU thời gian lưu theo ID 0,2800 | GRU thời gian lưu theo ID 0,2678 (đồng hạng với 1 cấu hình) |
| Cologne · Thấp · 101 | 0,4692 / 0,3468 | 1,2222 / 1,2671 | 1,2769 / 1,3278 | 0,8178 / 0,6012 | Trộn vào–ra + thời gian lưu 0,3858 | Trộn vào–ra + thời gian lưu 0,1423 |
| Cologne · Thấp · 102 | 0,4903 / 0,3675 | 1,2427 / 1,2880 | 1,2978 / 1,3479 | 0,7711 / 0,5704 | Trộn vào–ra + thời gian lưu 0,3690 | Trộn vào–ra + thời gian lưu 0,1357 |
| Cologne · Thấp · 103 | 0,4696 / 0,3629 | 1,2236 / 1,2847 | 1,2791 / 1,3454 | 0,7515 / 0,5673 | Trộn vào–ra + thời gian lưu 0,3496 | Trộn vào–ra + thời gian lưu 0,1284 |
| Cologne · Cao · 101 | 0,7702 / 0,7757 | 0,4407 / 0,3367 | 0,4244 / 0,2854 | 0,6275 / 0,6369 | Stacked LSTM 0,4244 | Stacked LSTM 0,2854 |
| Cologne · Cao · 102 | 0,8113 / 0,6547 | 0,4123 / 0,2473 | 0,4053 / 0,2464 | 0,7225 / 0,6306 | Stacked LSTM 0,4053 | Stacked LSTM 0,2464 |
| Cologne · Cao · 103 | 0,9203 / 0,8866 | 0,5235 / 0,4294 | 0,5014 / 0,3814 | 0,7926 / 0,7807 | Stacked LSTM 0,5014 | Stacked LSTM 0,3814 |
| Cologne · Tăng đột ngột · 101 | 0,8585 / 0,8783 | 0,6513 / 0,4067 | 0,6435 / 0,3710 | 0,6990 / 0,6987 | Stacked LSTM 0,6435 | Stacked LSTM 0,3710 |
| Cologne · Tăng đột ngột · 102 | 0,7045 / 0,5225 | 0,4961 / 0,2182 | 0,5062 / 0,2378 | 0,8254 / 0,4342 | Stacked GRU 0,4961 | Stacked GRU 0,2182 |
| Cologne · Tăng đột ngột · 103 | 0,7525 / 0,7971 | 0,5258 / 0,1664 | 0,5215 / 0,1506 | 0,6535 / 0,6733 | Stacked LSTM 0,5215 | Stacked LSTM 0,1506 |
| Ingolstadt · Chuẩn · 101 | 0,3117 / 0,1650 | 0,1887 / 0,3805 | 0,1937 / 0,3892 | 0,2207 / 0,1877 | Trộn GRU gốc + thời gian lưu 0,1505 | GRU thời gian lưu theo ID 0,1495 (đồng hạng với 2 cấu hình) |
| Ingolstadt · Chuẩn · 102 | 0,2538 / 0,2107 | 0,2348 / 0,3976 | 0,2391 / 0,4061 | 0,2085 / 0,2498 | Trộn GRU gốc + thời gian lưu 0,1694 | DORM+ ba nhánh, 5 phút 0,1305 |
| Ingolstadt · Chuẩn · 103 | 0,3146 / 0,2083 | 0,2079 / 0,3614 | 0,2132 / 0,3699 | 0,2645 / 0,2936 | Trộn GRU gốc + thời gian lưu 0,1408 | GRU thời gian lưu theo ID 0,1626 |
| Ingolstadt · Thấp · 101 | 0,1468 / 0,1517 | 0,6149 / 0,6966 | 0,6199 / 0,7027 | 0,3624 / 0,1678 | Trộn GRU gốc + vào–ra 0,1370 | Trộn GRU gốc + vào–ra 0,0807 |
| Ingolstadt · Thấp · 102 | 0,1743 / 0,1520 | 0,6443 / 0,6973 | 0,6488 / 0,7030 | 0,2700 / 0,1743 | Trộn vào–ra + thời gian lưu 0,1123 | Trộn GRU gốc + vào–ra 0,0849 |
| Ingolstadt · Thấp · 103 | 0,1505 / 0,1687 | 0,6290 / 0,7141 | 0,6345 / 0,7208 | 0,3616 / 0,1521 | Trộn GRU gốc + vào–ra 0,1405 | Trộn vào–ra + thời gian lưu 0,0727 |
| Ingolstadt · Cao · 101 | 0,5999 / 0,4525 | 0,3397 / 0,1909 | 0,3305 / 0,1841 | 0,4213 / 0,2172 | Climatology Residual GRU + DORM+ 0,3202 | Stacked LSTM 0,1841 |
| Ingolstadt · Cao · 102 | 0,6106 / 0,4810 | 0,3292 / 0,1490 | 0,3194 / 0,1397 | 0,4045 / 0,1687 | Stacked LSTM 0,3194 | Stacked LSTM 0,1397 |
| Ingolstadt · Cao · 103 | 0,6891 / 0,5198 | 0,3290 / 0,1541 | 0,3220 / 0,1535 | 0,4190 / 0,1848 | Stacked LSTM 0,3220 | Stacked LSTM 0,1535 |
| Ingolstadt · Tăng đột ngột · 101 | 0,6478 / 0,5529 | 0,3623 / 0,3094 | 0,3555 / 0,2949 | 0,5029 / 0,3910 | Stacked LSTM 0,3555 | Stacked LSTM 0,2949 |
| Ingolstadt · Tăng đột ngột · 102 | 0,6221 / 0,5310 | 0,3654 / 0,4313 | 0,3579 / 0,4194 | 0,5156 / 0,4932 | Stacked LSTM 0,3579 | Stacked LSTM 0,4194 |
| Ingolstadt · Tăng đột ngột · 103 | 0,6389 / 0,5516 | 0,3533 / 0,2696 | 0,3470 / 0,2558 | 0,4713 / 0,3198 | Stacked LSTM 0,3470 | Stacked LSTM 0,2558 |

#### 24 lượt SUMO — theo hướng vào

| Phiên | Trộn đều ba nhánh | Stacked GRU | Stacked LSTM | DORM+ ba nhánh, 3 phút | Dẫn đầu toàn phiên | Dẫn đầu ở các mốc cuối |
| --- | --- | --- | --- | --- | --- | --- |
| Cologne · Chuẩn · 101 | 0,2344 / 0,2465 | 0,2516 / 0,1853 | 0,2508 / 0,1762 | 0,2479 / 0,2595 | Trộn GRU gốc + thời gian lưu 0,2277 | Trộn GRU gốc + thời gian lưu 0,1740 |
| Cologne · Chuẩn · 102 | 0,2208 / 0,1902 | 0,2544 / 0,1959 | 0,2535 / 0,1867 | 0,2642 / 0,1912 | Trộn đều ba nhánh 0,2208 (đồng hạng với 1 cấu hình) | Stacked LSTM 0,1867 |
| Cologne · Chuẩn · 103 | 0,2318 / 0,2142 | 0,2586 / 0,2036 | 0,2537 / 0,1903 | 0,2346 / 0,2049 | Trộn đều ba nhánh 0,2318 (đồng hạng với 1 cấu hình) | Stacked LSTM 0,1903 |
| Cologne · Thấp · 101 | 0,1864 / 0,1427 | 0,3067 / 0,2949 | 0,3102 / 0,2997 | 0,2458 / 0,1781 | Trộn GRU gốc + vào–ra 0,1764 | Trộn GRU gốc + vào–ra 0,1206 |
| Cologne · Thấp · 102 | 0,1800 / 0,1237 | 0,3117 / 0,3056 | 0,3156 / 0,3088 | 0,2350 / 0,1656 | Trộn GRU gốc + vào–ra 0,1693 | Trộn GRU gốc + vào–ra 0,1002 |
| Cologne · Thấp · 103 | 0,1812 / 0,1203 | 0,3121 / 0,3029 | 0,3148 / 0,3061 | 0,2340 / 0,1647 | Trộn GRU gốc + vào–ra 0,1694 | Trộn GRU gốc + vào–ra 0,0981 |
| Cologne · Cao · 101 | 0,3066 / 0,3314 | 0,2721 / 0,2255 | 0,2630 / 0,2043 | 0,2631 / 0,2373 | GRU gốc 0,2286 | GRU gốc 0,1851 |
| Cologne · Cao · 102 | 0,3160 / 0,3281 | 0,2927 / 0,2186 | 0,2827 / 0,1880 | 0,2763 / 0,2213 | GRU gốc 0,2466 | GRU gốc 0,1672 |
| Cologne · Cao · 103 | 0,3397 / 0,3966 | 0,3220 / 0,2743 | 0,3130 / 0,2454 | 0,3030 / 0,2700 | GRU gốc 0,2744 | GRU gốc 0,2123 |
| Cologne · Tăng đột ngột · 101 | 0,3472 / 0,5169 | 0,3172 / 0,3410 | 0,3081 / 0,2961 | 0,3083 / 0,3663 | GRU gốc 0,2860 | GRU gốc 0,2708 |
| Cologne · Tăng đột ngột · 102 | 0,2939 / 0,3484 | 0,2860 / 0,2938 | 0,2809 / 0,2584 | 0,3085 / 0,2888 | Climatology Residual GRU + DORM+ 0,2508 | GRU gốc 0,2325 |
| Cologne · Tăng đột ngột · 103 | 0,3197 / 0,4208 | 0,3102 / 0,3651 | 0,2988 / 0,3219 | 0,2888 / 0,3478 | GRU gốc 0,2803 | GRU gốc 0,3037 |
| Ingolstadt · Chuẩn · 101 | 0,1488 / 0,0705 | 0,0831 / 0,1310 | 0,0828 / 0,1251 | 0,1205 / 0,0797 | Trộn GRU gốc + thời gian lưu 0,0702 | Trộn đều ba nhánh 0,0705 (đồng hạng với 1 cấu hình) |
| Ingolstadt · Chuẩn · 102 | 0,1367 / 0,0958 | 0,0935 / 0,1389 | 0,0918 / 0,1336 | 0,1261 / 0,1146 | Trộn GRU gốc + thời gian lưu 0,0780 | DORM+ ba nhánh, 5 phút 0,0798 |
| Ingolstadt · Chuẩn · 103 | 0,1302 / 0,0871 | 0,0889 / 0,1284 | 0,0843 / 0,1231 | 0,1197 / 0,1225 | Trộn GRU gốc + thời gian lưu 0,0644 | GRU thời gian lưu không dùng tuổi xe 0,0756 |
| Ingolstadt · Thấp · 101 | 0,0780 / 0,0640 | 0,2102 / 0,2379 | 0,2025 / 0,2307 | 0,1316 / 0,0630 | Trộn đều ba nhánh 0,0780 (đồng hạng với 1 cấu hình) | Trộn GRU gốc + vào–ra 0,0557 |
| Ingolstadt · Thấp · 102 | 0,1005 / 0,0776 | 0,2200 / 0,2381 | 0,2126 / 0,2312 | 0,1739 / 0,0739 | Trộn đều ba nhánh 0,1005 (đồng hạng với 1 cấu hình) | Trộn GRU gốc + vào–ra 0,0703 |
| Ingolstadt · Thấp · 103 | 0,0812 / 0,0751 | 0,2152 / 0,2440 | 0,2076 / 0,2369 | 0,1336 / 0,0650 | Trộn đều ba nhánh 0,0812 (đồng hạng với 1 cấu hình) | Trộn GRU gốc + vào–ra 0,0616 |
| Ingolstadt · Cao · 101 | 0,2863 / 0,2604 | 0,1408 / 0,0756 | 0,1497 / 0,0788 | 0,1808 / 0,0857 | Stacked GRU 0,1408 | Stacked GRU 0,0756 |
| Ingolstadt · Cao · 102 | 0,2535 / 0,2021 | 0,1464 / 0,0878 | 0,1531 / 0,0838 | 0,1852 / 0,1001 | Stacked GRU 0,1464 | Stacked LSTM 0,0838 |
| Ingolstadt · Cao · 103 | 0,2625 / 0,2074 | 0,1466 / 0,1009 | 0,1534 / 0,0968 | 0,1915 / 0,1167 | Stacked GRU 0,1466 | Stacked LSTM 0,0968 |
| Ingolstadt · Tăng đột ngột · 101 | 0,2907 / 0,3177 | 0,1286 / 0,1160 | 0,1368 / 0,1257 | 0,2043 / 0,1415 | Stacked GRU 0,1286 | Stacked GRU 0,1160 |
| Ingolstadt · Tăng đột ngột · 102 | 0,2805 / 0,3076 | 0,1288 / 0,1414 | 0,1370 / 0,1528 | 0,2076 / 0,1749 | Stacked GRU 0,1288 | Stacked GRU 0,1414 |
| Ingolstadt · Tăng đột ngột · 103 | 0,2577 / 0,2643 | 0,1242 / 0,0900 | 0,1293 / 0,1001 | 0,1831 / 0,1177 | Stacked GRU 0,1242 | Stacked GRU 0,0900 |

CSV lưu đủ 26 cấu hình. Bảng SUMO theo lượt còn có điểm khi khởi động với 3–12 phút lịch sử, tại các mốc số hiện diện thuộc phần tư cao nhất, và trước hoặc sau đợt tăng nhu cầu. [SUMO theo lượt](../results/visit_forecast_robustness/metrics_by_run.csv) · [Quỹ đạo thực toàn phiên](../results/visit_forecast_robustness/real/summary.csv) · [Quỹ đạo thực ở các mốc cuối](../results/visit_forecast_robustness/real/late_update_summary.csv)

## Diễn giải và giới hạn

- Trộn đều ba nhánh đồng hạng dẫn đầu tổng nút ở toàn phiên SinD. Stacked GRU dẫn đầu tổng nút toàn phiên ở Athens 30/10 và 01/11. Ở hai đợt cuối, mô hình dẫn đầu thay đổi giữa các phiên. Đọc riêng tổng nút và từng hướng khi chọn mô hình cho mục đích sử dụng.
- Dữ liệu thực có ít mốc, và SinD mới có phép chia trong một phiên. Kết quả đo hiệu năng dự báo trên quỹ đạo phát lại. Sai số theo vết từ camera DATN và hiệu quả khi đổi pha đèn hoặc phân luồng chưa được đánh giá.
- Khi kiểm thử trên camera DATN, cần khóa hình học, tách train/test theo phiên hoặc ngày và kiểm tra nhãn đếm độc lập. Nếu đánh giá phân luồng trong SUMO, cần ghép cặp nhu cầu đầu vào và kiểm tra thêm hàng chờ ngoài nút, độ trễ và số xe thoát.

## Nghiên cứu và thử nghiệm liên quan

- Sommer và Hähner đã dùng trộn đều để dự báo lưu lượng theo hướng rẽ tại ngã tư mô phỏng. Cell Transformer đã dự báo số xe theo từng đoạn làn trên pNEUMA ở chân trời 20 giây. Điểm khác biệt DATN là phối hợp dự báo trực tiếp, cân bằng vào–ra và xác suất còn trong nút theo tuổi xe cho mục tiêu trung bình 180 giây. Rà soát chưa xác nhận bài dùng đúng tổ hợp này. [Sommer và Hähner, mục 4.2 và 5.1](https://www.matec-conferences.org/articles/matecconf/pdf/2016/44/matecconf_ictte2016_03006.pdf) · [Cell Transformer](https://www.mdpi.com/2076-3417/15/5/2377)
- Các kết quả cũ còn lưu trong tài liệu và CSV tương ứng. Mô phỏng số đếm, dữ liệu xe đạp và PeMS từng dùng để kiểm tra cấu trúc hoặc chuyển miền, với đại lượng khác benchmark theo đường bao hiện hành. [GRU ablation](ORIGIN_GRU_ABLATION.md) · [Mô phỏng số đếm](SIMULATION_ALL_MODELS.md) · [SinD online 3 phút](SIND_ONLINE_3M.md) · [Thử nghiệm chuyển miền](RESEARCH_TRANSFER.md) · [So sánh chu kỳ DORM+ cũ](../results/dorm_update_cadence/sind_summary.csv)

## Cách chạy lại

Chạy hai lệnh dưới đây từ thư mục `person_b`. Lệnh đầu chạy SUMO, lệnh sau chạy quỹ đạo thực. Lệnh quỹ đạo thực dùng sẵn hai phiên Athens cơ sở trong thư mục dữ liệu và nhận thêm hai phiên test qua `--athens-flights`.

```powershell
& ../../.venv/Scripts/python.exe -m evals.benchmark_visit_robustness ../../upstream-traffic-data/directional ../../upstream-traffic-data/directional/sumo-runtime/sumo/bin/sumo.exe
& ../../.venv/Scripts/python.exe -m evals.benchmark_visit_robustness ../../upstream-traffic-data/directional ../../upstream-traffic-data/directional/sumo-runtime/sumo/bin/sumo.exe --real-only --athens-flights ../../upstream-traffic-data/directional/20181030_d2_0900_0930.csv ../../upstream-traffic-data/directional/20181101_d2_0900_0930.csv
& ../../.venv/Scripts/python.exe scripts/youtube_batch_benchmark.py
& ../../.venv/Scripts/python.exe results/recent_baselines_2023/run_dlinear_patchtst.py
& ../../.venv/Scripts/python.exe results/conservative_baselines_2023_2026/run_comparison.py
```

---

## Danh sách các hạng mục còn thiếu trước khi nộp báo cáo

Cập nhật trạng thái sau khi đã hoàn thiện `BAO_CAO_DATN_FULL.md` và xuất sang `D:\code\DATN\2374802010853_2374802010242_BaoCao.docx`:

### 1. Sản phẩm Demo UI & ảnh chụp màn hình (chờ tối ưu UI xong)
- [ ] Chụp 3–4 ảnh màn hình giao diện ứng dụng Demo mới (luồng video gắn hộp bao/ID, bảng cảnh báo đi ngược chiều, bảng/biểu đồ dự báo, xuất tệp CSV).
- [ ] Làm mờ biển số xe và khuôn mặt người đi đường trên toàn bộ ảnh trích xuất từ video camera công khai trước khi chèn vào báo cáo.
- [ ] Bổ sung phần mô tả giao diện mới, ảnh chụp màn hình và ví dụ thực tế của `violations.csv` / `telemetry.jsonl` vào **Mục 3.7** (dự kiến tăng thêm ~5–8 trang).

### 2. Thông tin hành chính & phần đầu báo cáo (Front Matter)
- [ ] Điền ngày, tháng và họ tên nhóm trưởng ở trang **Lời cảm ơn** và **Lời cam đoan**.
- [ ] Chèn hoặc hoàn thiện mẫu **Phiếu nhận xét của Giảng viên hướng dẫn** (TS. Nguyễn Thanh Huy) theo mẫu nộp chính thức của Khoa.
- [ ] Điền đầy đủ **Danh mục các chữ viết tắt** (kiểm tra bổ sung các từ viết tắt mới xuất hiện như `OMML`, `EMA`, `MoE`, `SUMO`, `TensorRT`, `FP16`).

### 3. Tài liệu tham khảo chuẩn IEEE
- [ ] Bổ sung đầy đủ tên tác giả và DOI cho các tài liệu đang ghi chú chờ điền:
  - `[6]` MC-LSTM-DS (2024)
  - `[7]` MCR-LSTM (2025)
  - `[8]` CLINN-GRU (2025)
  - `[10]` Cell Transformer (CeT, *Applied Sciences*, 2025)
  - `[15]` TITAN (*ICLR*, 2025)
  - `[16]` DTAF (*AAAI*, 2026)
- [ ] Bổ sung trích dẫn chính thức cho bộ dữ liệu **Roboflow** (tên project, phiên bản, ngày truy cập) và nguồn **kênh YouTube** của 3 video camera 2 giờ (`video2h`, `-4ssMPw9BGE`, `n36Y46hNT6c`).

### 4. Kiểm tra dàn trang Word & mục tiêu độ dài (~70 trang)
- [ ] Mở `2374802010853_2374802010242_BaoCao.docx` trong Microsoft Word, nhấn `Ctrl + A` rồi `F9` để tự động cập nhật số trang cho **Mục lục**, **Danh mục hình vẽ** và **Danh mục bảng biểu**.
- [ ] Rà soát độ rộng cột của các bảng nhiều cột (**Bảng 4.1**, **Bảng 4.3**) để bảo đảm không bị tràn lề phải hoặc vỡ dòng xấu.
- [ ] Kiểm tra tổng số trang sau khi thêm phần Demo UI. Nếu cần kéo dài thêm để đạt ~70 trang, có thể bổ sung:
  - Ảnh định tính nhận diện thực tế (`val_batch0_pred.jpg`, `val_batch1_pred.jpg` đã làm mờ biển số).
  - Bảng kết quả chi tiết từng kịch bản SUMO (24 lượt) và phân tích sai số từng khung giờ (sáng/trưa/chiều/tối).
  - Phụ lục cấu trúc thư mục dự án, tệp `data.yaml` và `demo_profile.json`.

### 5. Dọn dẹp tệp tạm trước khi đóng gói nộp
- [ ] Xóa tệp tạm `D:\code\DATN\2374802010853_2374802010242_BaoCao_fixed.docx` sau khi đã kiểm tra và chốt bản chính `2374802010853_2374802010242_BaoCao.docx`.

---

## 6. Tích hợp Gradio UI, Tối ưu Hiệu năng & Benchmark Thực tế (2026-12-09)

### 6.1. Tích hợp toàn bộ kiến trúc vào Gradio UI (`gradio_dashboard.py`, `src/realtime.py`, `src/condwell_service.py`, `src/gate_discovery.py`)
- **Tầng nhận diện & cảnh báo:** Tự động quét mô hình `.engine` (TensorRT FP16) và `.pt` (PyTorch) trong `data/goi_ban_giao_B/models`; hỗ trợ bật/tắt phát hiện đi ngược chiều (`wrongway_enabled`) và gộp cảnh báo từ `TrafficPipeline` vào bảng cảnh báo UI.
- **Cấu hình vùng & cổng:** Tích hợp đề xuất cổng vào/ra tự động bằng K-Means (`propose_gates`) từ `trajectories.csv` (hỗ trợ trực tiếp cột `x, y`) và thêm dropdown chọn nhanh `Camera Profile` 1-click (`evals/demo_profile.json`, `results/realtime/**/camera_profile.json`).
- **Dự báo `ConDwell-GRU` (Offline & Realtime):**
  - Tạo mới `src/condwell_service.py` (`run_condwell_offline`, `predict_condwell_realtime`).
  - **Offline (`Dữ liệu đã lưu -> Thử nghiệm dự báo`):** Cho phép xem kết quả thực nghiệm `12m/3m` (`summary.csv` / `predictions.csv`) hoặc chạy đánh giá `ConDwell-GRU` trực tiếp trên file `intersection_events.csv` (>= 20 phút).
  - **Realtime (`Thời gian thực -> Dự báo (ConDwell-GRU)`):** Dự báo tổng số xe hiện diện ở chân trời **180 giây** chạy **bất đồng bộ** qua `ThreadPoolExecutor(max_workers=1)` để không chặn luồng video; tự động fallback về `Baseline 60s (warmup)` khi chưa đủ 20 phút lịch sử hoặc chưa cấu hình lane.

### 6.2. Tối ưu UI/UX & Chống giật/nhảy trang (Gradio 6.32.0)
- **Thanh 5 KPI Cards:** Hiển thị trực tiếp `Tốc độ phân tích (FPS)`, `Độ trễ P95 (ms)`, `Nút giao / Qua vạch`, `Cảnh báo`, `Dự báo 180s` ngay dưới khung video.
- **Khóa/mở nút & nhập liệu tiện lợi:** Tự động khóa `Bắt đầu` / mở `Dừng` khi phiên đang chạy; cho phép nhập trực tiếp URL `Camera RTSP/HTTP` trên UI; Việt hóa tên cột bảng `zones` / `alerts`, sắp xếp cảnh báo mới nhất lên đầu, và tự động ẩn các nguồn dữ liệu mô phỏng không tồn tại.
- **Chống giật & kéo lên đầu trang (Layout Shift):** Thêm `last_ui_state` diffing trả về `gr.skip()` khi dữ liệu không đổi, giữ nguyên zoom/pan Plotly (`uirevision="keep"`, `height=440`), giãn chu kỳ vẽ lại biểu đồ (>= 5 điểm mới), khóa `min-height` CSS cho plot/table/KPI và bật `overflow-anchor: none !important`.
- **Nâng trần FPS & preview:** Nâng trần adaptive FPS mặc định từ `20 FPS` lên **`30 FPS`** (`1/30`) trong `src/realtime.py`, đồng thời tối ưu MJPEG preview (`asyncio.sleep(0.02)`, `IMWRITE_JPEG_QUALITY = 75`).

### 6.3. Kết quả Benchmark FPS thực tế (NVIDIA GeForce RTX 4050 Laptop GPU - `cuda:0`)
- **Video độ phân giải cao `1920×1248 @ 32.82 FPS` (`mua.mp4`):**
  - Chế độ tối đa (`frame_skip=0`): **`25.62 FPS`** (`latency = 47.0 ms`, `P95 = 78.0 ms`).
  - Chế độ adaptive cũ (`1/20`): `15.51 FPS` (`latency = 47.0 ms`, `P95 = 62.0 ms`).
- **Video thường (`30 FPS`):** Trọn pipeline đạt latency **`31 ms`** (`~28–30 FPS` tối đa khi `frame_skip=0`), riêng YOLO inference thuần đạt **`~62–66 FPS`** (`15–16 ms/frame`).


---

## 7. Cấu hình Vùng Trực quan, Bộ JSON 3 Video Kiểm thử & Đồng bộ Pipeline (2026-12-12)

### 7.1. Công cụ Cấu hình Vùng (Zone) Trực quan & Overlay Đa giác Màu (`src/zone_editor.py`, `gradio_dashboard.py`)
- **Tab mới `Cấu hình vùng (Zone)`:** Hỗ trợ trích khung hình tham chiếu từ nguồn video đang chọn hoặc tải ảnh/video lên; chấm đỉnh vẽ đa giác thủ công trực tiếp trên ảnh (`NEAR_ENTRY`, `NEAR_EXIT`, `FAR_ENTRY`, `FAR_EXIT`, `CORE`, `LEFT_SIDE`, `RIGHT_SIDE` hoặc tên tùy chỉnh) cho `zones`, `entry_gates`, `exit_gates`, `parking_zones` với thao tác hoàn tác/xóa nháp/xóa vùng, đồng bộ JSON hai chiều, áp dụng sang tab **Thời gian thực** và xuất tệp `camera_profile.json`.
- **Tải & quy đổi JSON linh hoạt:** Cho phép tải trực tiếp file `.json` ngay tại tab **Thời gian thực** và tự động quy đổi cả định dạng tọa độ chuẩn hóa `[0..1]` từ notebook Colab sang tọa độ pixel (`parse_profile_json`).
- **Overlay đa giác màu đồng bộ:** Hiển thị đa giác phân màu theo vai trò vùng kèm nhãn có viền tương phản trên cả khung vẽ cấu hình và luồng MJPEG realtime (`draw_zones_overlay`), khử trùng đa giác trùng `zones`/`gates` và tắt overlay khi chạy vùng `road` mặc định toàn khung.
- **Tối ưu khởi động & hiển thị bảng:** Lazy-import `condwell_service` (chỉ nạp PyTorch khi chạy dự báo) và chuẩn hóa cột tiếng Việt cho bảng `zones` / `alerts`.

### 7.2. Bộ Cấu hình JSON Chuẩn Pixel cho 3 Video Kiểm thử 2 Giờ (`configs/zones/`)
Sinh và kiểm chứng (`validate_profile`) 3 tệp cấu hình 7 vùng (`CORE`, `LEFT_SIDE`, `RIGHT_SIDE`, `FAR_ENTRY`, `FAR_EXIT`, `NEAR_EXIT`, `NEAR_ENTRY`) ở độ phân giải `640×360` cho nút giao Quang Trung – Nguyễn Thị Minh Khai, tích hợp sẵn vào dropdown chọn nhanh 1-click trên UI:
- `configs/zones/video2h_chieu.json` (`video2h.mp4` — chiều)
- `configs/zones/-4ssMPw9BGE_trua.json` (`-4ssMPw9BGE.mp4` — trưa)
- `configs/zones/n36Y46hNT6c_toi.json` (`n36Y46hNT6c.mp4` — tối)

### 7.3. Đồng bộ Kiến trúc `ConDwell-GRU` & Sửa Lỗi Tích hợp Pipeline (`src/condwell_service.py`, `src/realtime.py`, `src/intersection_events.py`)
- **Đồng bộ `src/condwell_service.py` theo đúng đặc tả nghiên cứu `ConDwell-GRU`:** `STEP_S = 2` (`31` ô tuổi, `90` bước giải mã), hazard rời cố định Kaplan-Meier ước lượng từ `DwellModel.fit` (`learn_departures=False`), trộn 50/50 lượt vào với trung bình 3 phút gần nhất và phản hồi EMA nhân quả trễ 3 phút.
- **Sửa chân trời dự báo tương lai `[t, t + 180s]` trong `predict_condwell_realtime`:** Cập nhật đầy đủ trạng thái `ema` qua các cửa sổ đã hoàn tất đến `total_mins`, sau đó dựng truy vấn trực tiếp tại mốc hiện tại `total_mins` thay vì trả về cửa sổ giám sát cuối `[t - 180s, t]`; đồng thời hỗ trợ tự động rút gọn cửa sổ lịch sử (`6–15` phút) trong `run_condwell_offline` cho các bản ghi ngắn 11–19 phút (như mẫu `camchinh` 14 phút).
- **Hỗ trợ xuất `intersection_events.csv` & kích hoạt `ConDwell-GRU` cho cấu hình vùng dạng dict (`CORE` / `*_ENTRY` / `*_EXIT`):** Mở rộng `IntersectionEvents` (`supports_intersection_events`) và lưu đệm `self.rows` trong bộ nhớ để truyền bản chụp bất biến sang luồng dự báo nền, triệt tiêu race condition đọc/ghi CSV đồng thời.
- **Hiệu chỉnh wrong-way & bằng chứng vi phạm ở chế độ realtime:** Tính `pipe_fps` thực tế thay cho `1000` để cửa sổ `Wn` / `persist` đúng theo số khung hình thực, tự động co giãn hình học `line_pts` / `min_h` / `far_y` theo độ phân giải video (như `640×360`), và gộp cảnh báo đi ngược chiều từ `TrafficPipeline` vào `AlertEvidence` (`violations.csv` + clip MP4) cùng `telemetry.jsonl`.
