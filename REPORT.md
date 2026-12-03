# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` từ COCO, giữ nguyên qua các vòng. Mỗi vòng train lại từ weight này trên toàn bộ nhãn đã có, với 50 epoch, kích thước ảnh 640 và `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh, gồm 83 box `car`, 9 box `truck` và 11 box `pedestrian`, tổng cộng 103 box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Em dùng danh sách do `al.py init --seed 42` tạo. Các ảnh trải trên 7 đoạn ghi, mỗi đoạn có 2–3 ảnh và cách nhau ít nhất 3 giây trong cùng đoạn. Cách chọn này giúp tập train ban đầu có nhiều bối cảnh, hạn chế lấy các ảnh liên tiếp quá giống nhau.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Không thêm quy ước ngoài guideline. Xe bán tải thông thường được gán `car`; xe bị cắt ở mép ảnh vẫn được gán nếu nhận ra lớp và phần nhìn thấy cao ít nhất 16 px. Box chỉ bao phần nhìn thấy.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.737 | 0.827 | 0.786 | 0.806 | 0.875 | 0.536 | 0.800 |
| round0 | 20 | 0.778 | 0.897 | 0.845 | 0.870 | 0.956 | 0.645 | 0.734 |
| round1 | 35 | 0.704 | 0.875 | 0.816 | 0.844 | 0.953 | 0.511 | 0.650 |
| round2 | 50 | 0.781 | 0.854 | 0.854 | 0.854 | 0.947 | 0.603 | 0.792 |
| round3 | 65 | 0.801 | 0.848 | 0.864 | 0.856 | 0.946 | 0.686 | 0.772 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 46 / 12 / 2 / 14 / 13 | `d19_085.jpg`, điểm bất định 0,9320. Xe phía bên phải bị người và cột che một phần; pre-label có các box chồng lên cùng vùng xe. Đây có thể là nguyên nhân model khó xác định đúng phạm vi vật. |
| round2 | 15/15 | 23 / 7 / 2 / 1 / 5 | `d19_286.jpg`, điểm bất định 0,8591. Pre-label gán cả `car` và `truck` vào cùng vùng xe giữa ảnh. Góc nhìn từ sau và phần khung che khuất có thể làm model nhầm lớp. |
| round3 | 15/15 | 21 / 8 / 0 / 3 / 3 | `d19_240.jpg`, điểm bất định 0,5162. Xe sát mép phải chỉ lộ một phần, xe còn lại nhỏ và ảnh có vùng tối, có thể khiến dự đoán kém chắc chắn. |

Em đã duyệt toàn bộ ảnh được chọn ở cả ba vòng, không có ảnh còn bỏ dở.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): Round3 đạt mAP50 0,801, tăng khoảng 6,4 điểm phần trăm so với baseline 0,737. AP50 của `car` tăng từ 0,875 lên 0,946; `truck` tăng từ 0,536 lên 0,686; `pedestrian` giảm từ 0,800 xuống 0,772. Recall tăng từ 0,786 lên 0,864. Tuy nhiên, round0 vẫn có Precision và F1 cao nhất, lần lượt là 0,897 và 0,870.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** `truck` cải thiện nhiều nhất, khoảng 15,0 điểm phần trăm AP50 so với baseline, dù AP50 cuối vẫn thấp nhất trong ba lớp. `pedestrian` giảm khoảng 2,8 điểm phần trăm so với baseline và còn bỏ sót 5/11 người ở round3 tại ngưỡng confidence 0,25. Tập train cuối có 152 box `car`, 20 box `truck` và chỉ 15 box `pedestrian`; việc ít mẫu người và nhiều vật nhỏ hoặc bị che có thể góp phần tạo ra chênh lệch này. Đây là giả thuyết, chưa đủ để kết luận nguyên nhân.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi):
  - **Bỏ sót:** Trong `d19_035.jpg`, xe ở xa có box test `(186, 150, 205, 166)`, cao đúng 16 px. CSV round3 không có dự đoán nào cho ảnh này ở confidence từ 0,25. Vật nhỏ và nằm trước nền cây có thể khiến model không nhận ra hoặc dự đoán dưới ngưỡng.
  - **Nhận nhầm:** Trong `d19_253.jpg`, model dự đoán `pedestrian` ở mép phải với confidence 0,4833, box xấp xỉ `(439,6; 124,0; 465,3; 180,7)`, không khớp nhãn người nào trong test. Vùng này có người bên xe đạp; model có thể chưa phân biệt được người đang ngồi trên xe đạp với người đứng hoặc đi bộ theo quy tắc gán nhãn.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Vòng 0 lấy ảnh trải đều từ 7 đoạn ghi, chưa dựa trên dự đoán. Các vòng sau ưu tiên độ bất định và lọc ảnh gần trùng, nên không phân bố đều theo đoạn ghi. Ví dụ, round2 chỉ có ảnh từ 4 đoạn. Những ảnh như `d19_085.jpg` và `d19_286.jpg` cho thấy model tập trung vào các tình huống che khuất, box chồng hoặc dễ nhầm lớp. Cách chọn này giúp tìm mẫu cần sửa, nhưng không bảo đảm điểm tăng đều: mAP50 giảm ở round1 rồi phục hồi ở round2 và round3.

Các ví dụ lỗi trên được đối chiếu giữa `results/round3/test_predictions.csv`, ảnh gốc và `labels/test.xml`, ở confidence từ 0,25 và IoU 0,50. AP50 còn sử dụng dự đoán dưới ngưỡng confidence này.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Bộ test nhỏ, ảnh cùng đoạn có thể tương đồng và số box giữa các lớp không cân bằng. Chỉ có 9 box `truck` và 11 box `pedestrian`, nên vài dự đoán sai đã có thể làm chỉ số thay đổi đáng kể. Nhãn do em tự gán cũng có thể còn sai sót. Kết quả phản ánh bộ test đã chốt, chưa đủ đại diện cho các điều kiện đường phố khác hoặc chứng minh active learning luôn tốt hơn chọn ngẫu nhiên, vì chưa có nhóm đối chứng cùng ngân sách gán nhãn và chưa lặp lại với nhiều seed.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Em dừng sau round3, đã hoàn thành cả vòng tự chọn với 65 ảnh train tích lũy. Model nộp là model round3 theo quy định lấy vòng cuối, không chọn model theo điểm test. Nếu có thêm hai giờ, em sẽ kiểm tra kỹ các trường hợp nhầm lớp và người bị bỏ sót, đồng thời thiết kế thí nghiệm riêng so sánh active learning với chọn ngẫu nhiên cùng số ảnh. Việc thử cấu hình sẽ dùng tập validation riêng, giữ nguyên test đã chốt.
