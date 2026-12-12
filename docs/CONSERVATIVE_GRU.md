# GRU bảo toàn số xe theo thời gian lưu

Nhánh `experiment/conservative-dwell-gru` thử hai tầng giải mã mới cùng 26 cấu hình đối chứng của benchmark DATN. Mục tiêu là số xe hiện diện trung bình trong 180 giây, theo nguồn vào và toàn nút.

## Kiến trúc

```mermaid
flowchart TD
    hist["15 phút hiện diện và lượt qua biên"] --> encoder["GRU 16 chiều"]
    encoder --> entries["Số lượt vào theo hướng, mỗi phút"]
    encoder --> exit["Hiệu chỉnh xác suất rời theo hướng, mỗi phút"]
    tracks["ID xe đang hiện diện tại mốc phát"] --> state["Số xe theo hướng vào và tuổi lưu"]
    state --> decoder["Tiến trạng thái theo bước 2 giây"]
    entries --> decoder
    exit --> decoder
    decoder --> out["Lượt vào, lượt ra, hiện diện theo hướng và toàn nút"]
    out --> loss["Loss chung cho cả ba đại lượng"]
```

Tuổi lưu là thời gian từ lúc qua biên vào. Mô hình dùng các nhóm tuổi 2 giây và một nhóm cuối cho tuổi từ 60 giây. Lượt chưa biết tuổi được phân bổ theo phân phối tuổi ước lượng từ tập train. Số xe chưa biết nguồn vẫn được giữ trong một nhóm để tính tổng nút.

Ở mỗi bước, một phần xe ở mỗi nhóm rời nút theo xác suất học được, phần còn lại dịch sang nhóm tuổi tiếp theo. Lượt vào được rải đều theo dự báo từng phút và tính bắt đầu ở giữa bước. Do đó, $N_{k+1}=N_k+A_k-D_k$ theo từng hướng và toàn nút. Số xe là kỳ vọng nên có thể là số thập phân. Tổng dự báo bằng tổng các hướng đã biết cộng nhóm chưa rõ nguồn.

`conservative-gru-joint` học xác suất rời theo nhóm tuổi và hiệu chỉnh theo đặc trưng của cửa sổ quan sát. `conservative-gru-static` cố định xác suất theo nhóm tuổi, đồng thời giữ nguyên tầng giải mã và cả ba thành phần loss. Hai bản khởi tạo từ đường cong thời gian lưu của tập train. Tín hiệu trước vạch và pha đèn chưa được đưa vào lượt thử này. [Tầng giải mã](../src/conservative_gru.py) · [Huấn luyện và chấm](../evals/benchmark_visit_forecast.py)

## Kết quả từng phiên quỹ đạo thực

Mỗi ô ghi MAE toàn phiên / MAE ở hai đợt cập nhật cuối, tính theo xe. Có 3–4 mốc toàn phiên và hai mốc cuối cho mỗi phiên. SinD là phép chia 8 phút train và 12 phút test trong cùng một bản ghi.

| Phiên | Phạm vi | GRU bảo toàn, xác suất học | GRU bảo toàn, xác suất cố định | GRU thời gian lưu cũ | Đối chứng cũ tốt nhất ở mốc cuối |
| --- | --- | ---: | ---: | ---: | --- |
| Athens 29/10 | Tổng nút | 0,3473 / 0,4714 | 0,3579 / 0,4712 | 0,7788 / 0,8632 | Trộn GRU gốc và vào–ra 0,2331 |
| Athens 30/10 | Tổng nút | 0,2575 / 0,2416 | 0,2334 / 0,1746 | 0,3871 / 0,3354 | Stacked LSTM 0,2099 |
| Athens 01/11 | Tổng nút | 0,3216 / 0,2861 | 0,2977 / 0,1946 | 0,6143 / 0,3256 | Residual GRU cập nhật toàn mạng 0,0802 |
| SinD Tianjin | Tổng nút | 0,0942 / 0,0818 | 0,0128 / 0,0103 | 0,4613 / 0,4618 | Trộn GRU gốc và vào–ra 0,1725 |
| Athens 29/10 | Theo hướng | 0,2207 / 0,1678 | 0,2207 / 0,1768 | 0,3557 / 0,3211 | Stacked LSTM 0,1721 |
| Athens 30/10 | Theo hướng | 0,1966 / 0,2592 | 0,1869 / 0,2518 | 0,2580 / 0,2723 | Residual GRU cập nhật toàn mạng 0,1632 |
| Athens 01/11 | Theo hướng | 0,1123 / 0,0952 | 0,1052 / 0,0664 | 0,2409 / 0,1739 | Stacked LSTM 0,1104 |
| SinD Tianjin | Theo hướng | 0,1656 / 0,1285 | 0,1690 / 0,1358 | 0,1967 / 0,1581 | GRU thời gian lưu theo ID 0,1581 |

Bản học xác suất rời giảm MAE hiện diện so với GRU thời gian lưu cũ ở cả bốn phiên, theo tổng nút và hướng vào. Khi giữ chung tầng giải mã và ba thành phần loss, bản học xác suất rời có MAE tổng thấp hơn bản cố định ở một trong bốn phiên khi chấm toàn phiên. MAE riêng số lượt vào và ra của bản học xác suất ở các mốc cuối cao hơn mô hình thời gian lưu cũ ở Athens 29/10 và 30/10, dù MAE hiện diện giảm. [MAE lượt vào và lượt ra theo từng phiên](../results/conservative_gru/real_flow_per_session.csv)

## Kết quả từng lượt SUMO

Hai mô hình mới và 26 đối chứng được chạy trên cùng lượt mô phỏng. Năm lượt có nhãn khác bản CSV lịch sử khi chạy lại SUMO, nên bảng dùng toàn bộ dự báo và nhãn của cùng lần chạy mới. Các ô ghi MAE toàn phiên / MAE ở hai đợt cập nhật cuối. Mã đối chứng trong cột cuối khớp với CSV.

Khi chấm toàn phiên đủ lịch sử, cả hai bản mới đều chưa dẫn đầu tổng nút. Bản học xác suất dẫn đầu theo hướng ở 1/24 lượt. Ở hai đợt cập nhật cuối, bản cố định dẫn đầu tổng nút ở 2/24 lượt. Khi khởi động với 3–12 phút lịch sử, bản học xác suất dẫn đầu tổng nút ở 6/24 lượt. Đếm số lượt dẫn đầu có tính các trường hợp đồng hạng.

Bản học xác suất có MAE tổng thấp hơn GRU thời gian lưu cũ ở 15/24 lượt toàn phiên và 6/6 lượt sau khi nhu cầu tăng. Trong sáu lượt sau tăng tải, bản học xác suất cũng thấp hơn bản cố định. Stacked LSTM vẫn có MAE tổng thấp hơn bản học xác suất ở cả sáu lượt.

### MAE tổng nút

| Lượt mô phỏng | Xác suất học | Xác suất cố định | GRU thời gian lưu cũ | Đối chứng cũ tốt nhất ở mốc cuối |
| --- | ---: | ---: | ---: | --- |
| Cologne · Chuẩn · 101 | 0,3962 / 0,4113 | 0,3448 / 0,3905 | 0,2715 / 0,2949 | gru-dwell-without-age 0,2898 |
| Cologne · Chuẩn · 102 | 0,4660 / 0,4196 | 0,4190 / 0,3994 | 0,3472 / 0,3035 | direct-flow-dwell-median 0,3035 |
| Cologne · Chuẩn · 103 | 0,4030 / 0,3736 | 0,3527 / 0,3545 | 0,2624 / 0,2713 | gru-dwell-without-age 0,2709 |
| Cologne · Thấp · 101 | 0,9958 / 1,0020 | 0,9365 / 0,9588 | 0,7523 / 0,7694 | flow-dwell-equal 0,1423 |
| Cologne · Thấp · 102 | 1,0278 / 1,0447 | 0,9687 / 1,0019 | 0,7843 / 0,8124 | flow-dwell-equal 0,1338 |
| Cologne · Thấp · 103 | 1,0236 / 1,0544 | 0,9645 / 1,0115 | 0,7800 / 0,8221 | flow-dwell-equal 0,1419 |
| Cologne · Cao · 101 | 0,4937 / 0,3401 | 0,5365 / 0,3967 | 0,6779 / 0,5793 | stacked-lstm 0,2854 |
| Cologne · Cao · 102 | 0,5002 / 0,3797 | 0,5328 / 0,4059 | 0,6657 / 0,5551 | stacked-lstm 0,2464 |
| Cologne · Cao · 103 | 0,6299 / 0,6774 | 0,6692 / 0,7330 | 0,8312 / 0,9179 | stacked-lstm 0,3814 |
| Cologne · Tăng đột ngột · 101 | 0,6284 / 0,5539 | 0,6532 / 0,5954 | 0,7534 / 0,7835 | stacked-lstm 0,2385 |
| Cologne · Tăng đột ngột · 102 | 0,4994 / 0,2536 | 0,5235 / 0,2752 | 0,6011 / 0,3887 | stacked-gru 0,2182 |
| Cologne · Tăng đột ngột · 103 | 0,6143 / 0,4188 | 0,6430 / 0,4591 | 0,7439 / 0,6462 | stacked-lstm 0,1506 |
| Ingolstadt · Chuẩn · 101 | 0,1774 / 0,1722 | 0,2237 / 0,1405 | 0,2214 / 0,1495 | direct-flow-dwell-median 0,1495 |
| Ingolstadt · Chuẩn · 102 | 0,1779 / 0,1939 | 0,2092 / 0,1620 | 0,2083 / 0,1707 | direct-flow-dwell-dorm-plus-5m 0,1305 |
| Ingolstadt · Chuẩn · 103 | 0,1555 / 0,1859 | 0,2001 / 0,1539 | 0,1979 / 0,1626 | gru-dwell-id 0,1626 |
| Ingolstadt · Thấp · 101 | 0,3375 / 0,4154 | 0,2880 / 0,3696 | 0,3102 / 0,3946 | direct-flow-equal 0,0807 |
| Ingolstadt · Thấp · 102 | 0,3673 / 0,4151 | 0,3179 / 0,3695 | 0,3405 / 0,3947 | direct-flow-equal 0,0849 |
| Ingolstadt · Thấp · 103 | 0,3519 / 0,4336 | 0,3024 / 0,3876 | 0,3247 / 0,4126 | flow-dwell-equal 0,0727 |
| Ingolstadt · Cao · 101 | 0,5409 / 0,3820 | 0,6408 / 0,4776 | 0,6414 / 0,4731 | stacked-lstm 0,1841 |
| Ingolstadt · Cao · 102 | 0,5314 / 0,3447 | 0,6320 / 0,4417 | 0,6315 / 0,4373 | stacked-lstm 0,1397 |
| Ingolstadt · Cao · 103 | 0,5178 / 0,3028 | 0,6172 / 0,3963 | 0,6171 / 0,3925 | stacked-lstm 0,1535 |
| Ingolstadt · Tăng đột ngột · 101 | 0,5469 / 0,5131 | 0,6354 / 0,6093 | 0,6306 / 0,6063 | stacked-lstm 0,2949 |
| Ingolstadt · Tăng đột ngột · 102 | 0,5525 / 0,6418 | 0,6403 / 0,7383 | 0,6351 / 0,7356 | stacked-lstm 0,4194 |
| Ingolstadt · Tăng đột ngột · 103 | 0,5117 / 0,4801 | 0,5993 / 0,5752 | 0,5946 / 0,5714 | stacked-lstm 0,2558 |

### MAE theo hướng

| Lượt mô phỏng | Xác suất học | Xác suất cố định | GRU thời gian lưu cũ | Đối chứng cũ tốt nhất ở mốc cuối |
| --- | ---: | ---: | ---: | --- |
| Cologne · Chuẩn · 101 | 0,2489 / 0,1821 | 0,2431 / 0,1884 | 0,2338 / 0,1919 | direct-dwell-equal 0,1740 |
| Cologne · Chuẩn · 102 | 0,2514 / 0,1923 | 0,2457 / 0,1992 | 0,2352 / 0,2014 | stacked-lstm 0,1867 |
| Cologne · Chuẩn · 103 | 0,2466 / 0,2169 | 0,2421 / 0,2245 | 0,2359 / 0,2288 | stacked-lstm 0,2040 |
| Cologne · Thấp · 101 | 0,2828 / 0,2548 | 0,2730 / 0,2478 | 0,2426 / 0,2080 | direct-flow-equal 0,1206 |
| Cologne · Thấp · 102 | 0,2842 / 0,2675 | 0,2745 / 0,2606 | 0,2452 / 0,2203 | direct-flow-equal 0,1002 |
| Cologne · Thấp · 103 | 0,2888 / 0,2706 | 0,2781 / 0,2637 | 0,2475 / 0,2234 | direct-flow-equal 0,0986 |
| Cologne · Cao · 101 | 0,2764 / 0,2172 | 0,2753 / 0,2215 | 0,2893 / 0,2386 | current 0,1882 |
| Cologne · Cao · 102 | 0,2846 / 0,2152 | 0,2837 / 0,2211 | 0,2960 / 0,2405 | current 0,1672 |
| Cologne · Cao · 103 | 0,3074 / 0,2496 | 0,3077 / 0,2592 | 0,3270 / 0,2923 | current 0,2123 |
| Cologne · Tăng đột ngột · 101 | 0,3083 / 0,3729 | 0,3097 / 0,3892 | 0,3172 / 0,4110 | current 0,3302 |
| Cologne · Tăng đột ngột · 102 | 0,2755 / 0,2828 | 0,2744 / 0,2958 | 0,2787 / 0,3178 | current 0,2325 |
| Cologne · Tăng đột ngột · 103 | 0,2980 / 0,3446 | 0,2999 / 0,3606 | 0,3088 / 0,3826 | current 0,3037 |
| Ingolstadt · Chuẩn · 101 | 0,0734 / 0,0740 | 0,0866 / 0,0653 | 0,0879 / 0,0809 | direct-flow-dwell-dorm-plus-15m 0,0705 |
| Ingolstadt · Chuẩn · 102 | 0,0773 / 0,0822 | 0,0867 / 0,0731 | 0,0897 / 0,0879 | direct-flow-dwell-dorm-plus-5m 0,0798 |
| Ingolstadt · Chuẩn · 103 | 0,0658 / 0,0719 | 0,0756 / 0,0618 | 0,0790 / 0,0758 | gru-dwell-without-age 0,0756 |
| Ingolstadt · Thấp · 101 | 0,1158 / 0,1383 | 0,1030 / 0,1231 | 0,1111 / 0,1315 | direct-flow-equal 0,0557 |
| Ingolstadt · Thấp · 102 | 0,1237 / 0,1382 | 0,1110 / 0,1231 | 0,1177 / 0,1317 | direct-flow-equal 0,0703 |
| Ingolstadt · Thấp · 103 | 0,1202 / 0,1444 | 0,1063 / 0,1291 | 0,1128 / 0,1375 | direct-flow-equal 0,0616 |
| Ingolstadt · Cao · 101 | 0,1950 / 0,1278 | 0,2253 / 0,1593 | 0,2226 / 0,1577 | stacked-gru 0,0756 |
| Ingolstadt · Cao · 102 | 0,1911 / 0,1162 | 0,2213 / 0,1473 | 0,2182 / 0,1458 | stacked-lstm 0,0838 |
| Ingolstadt · Cao · 103 | 0,1892 / 0,1190 | 0,2145 / 0,1325 | 0,2137 / 0,1360 | stacked-lstm 0,0968 |
| Ingolstadt · Tăng đột ngột · 101 | 0,1852 / 0,1745 | 0,2125 / 0,2038 | 0,2102 / 0,2021 | stacked-gru 0,1160 |
| Ingolstadt · Tăng đột ngột · 102 | 0,1867 / 0,2141 | 0,2138 / 0,2462 | 0,2118 / 0,2452 | stacked-gru 0,1414 |
| Ingolstadt · Tăng đột ngột · 103 | 0,1736 / 0,1601 | 0,2004 / 0,1918 | 0,1984 / 0,1905 | stacked-gru 0,0900 |

CSV lưu MAE và RMSE theo từng phiên, từng cấu hình và từng bài test. Các bài test bổ sung gồm khởi động, số xe hiện diện cao và trước hoặc sau khi tăng nhu cầu. [Bảng đầy đủ](../results/conservative_gru/per_session_metrics.csv)

## Chạy lại benchmark

Chạy từ `person_b`. Dữ liệu quỹ đạo và SUMO nằm dưới `D:/code/DATN/upstream-traffic-data`. Mỗi cấu hình dùng cùng mốc chấm trong từng phiên và ba seed 42–44. Lệnh dùng tên thư mục kết quả riêng khi bật `--joint-decoder`.

```powershell
& ../../.venv/Scripts/python.exe -m evals.benchmark_visit_robustness ../../upstream-traffic-data/directional ../../upstream-traffic-data/directional/sumo-runtime/sumo/bin/sumo.exe --joint-decoder
& ../../.venv/Scripts/python.exe -m evals.benchmark_visit_robustness ../../upstream-traffic-data/directional ../../upstream-traffic-data/directional/sumo-runtime/sumo/bin/sumo.exe --joint-decoder --real-only --athens-flights ../../upstream-traffic-data/directional/20181030_d2_0900_0930.csv ../../upstream-traffic-data/directional/20181101_d2_0900_0930.csv
```
