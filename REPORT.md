# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603041
Link fork GitHub: https://github.com/QuVinh123/K5-L2L3-Lab-Day18-TranDinhQuangVinh-2A202603041-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU NVIDIA Tesla T4.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Trên 24 ảnh test, kết quả rà nhãn là giữ nguyên 112 khung, chỉnh 17, thêm 6 và xóa 14. Trên 30 ảnh train, kết quả là giữ nguyên 137 khung, chỉnh 4, thêm 6 và xóa 36. Ở `r045.jpg`, một khung `car` do mô hình gán sẵn nằm trên phần nắp ca-pô ở đáy ảnh và đã được xóa. Ở `r034.jpg`, một khung xe được chỉnh và một khung xe nhỏ ở xa được thêm. Đây là trường hợp khó vì xe chỉ chiếm một vùng thấp, hẹp và ít chi tiết, nên cần nhìn kỹ phần thân xe còn thấy được khi đặt khung.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 53.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 58.5 | 64.2 | 52.7 | 93.2 |
| synth_only | 46.8 | 54.5 | 39.0 | 100.0 |

Với `synth_only`, AP50 giảm từ 100.0 trên ảnh mô phỏng xuống 46.8 trên ảnh thật. Trong `results/synth_only_misses.jpg`, ảnh `r020.jpg` có một xe nhỏ bị bỏ sót ở xa, ngay bên trái chiếc xe trắng có khung xanh giữa đường. Xe chỉ chiếm ít pixel nên hình dáng khó nhận ra. Ảnh thật này có nhiều xe gần nhau và nhiều chi tiết ở giao lộ. Cảnh đường mô phỏng `train-s-02-0075.jpg` trong `results/thu3_batch.jpg` có nền đường thoáng hơn và hai vật thể được tách rõ trong khung hình.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mỗi lượt dùng 30 ảnh train thật đã rà. Script dùng seed 0 để lấy 100 hoặc 200 ảnh từ toàn bộ tập 448 ảnh mô phỏng, với mọi điều kiện ngày, đêm, mưa và sương đều được đưa vào nhóm ứng viên. Các lượt cùng đặt `iterations=400`, `imgsz=480` và `freeze=10`.

**`thu1`** thử giả thuyết rằng thêm 200 ảnh mô phỏng sẽ tăng độ đa dạng của tập train và giúp phát hiện trên ảnh thật. Cấu hình dùng 30 ảnh thật và 200 ảnh mô phỏng, với augmentation tắt. AP50 thật đạt 63.6, tăng 5.1 điểm so với `real_only`. Lượt tiếp theo giảm số ảnh mô phỏng để xem số lượng ảnh ảnh hưởng thế nào.

**`thu2`** thử giả thuyết rằng dùng 100 ảnh mô phỏng có thể cải thiện AP50 thật vì ảnh thật chiếm tỷ lệ cao hơn trong tập train. AP50 thật đạt 58.1, giảm 5.5 điểm so với `thu1`. AP50 của lớp `person` giảm từ 55.9 xuống 47.6. Dựa trên kết quả này, lượt thử lật ngang dùng mức 200 ảnh mô phỏng.

**`thu3`** thử giả thuyết rằng lật ngang giúp mô hình gặp người và xe ở nhiều vị trí trái, phải hơn. Với cùng 200 ảnh mô phỏng như `thu1`, thêm `fliplr=0.5` đưa AP50 thật lên 66.5, tăng 2.9 điểm. Trong `results/thu3_batch.jpg`, ô `train-s-01-0030.jpg` cho thấy chữ CARLA trên thân xe buýt bị đảo chiều và khung lớp `person` vẫn ôm người đứng trước xe. Kết quả này dẫn đến lượt thử thêm mosaic.

**`thu4`** thử giả thuyết rằng mosaic có thể giúp phát hiện vật thể khi chúng xuất hiện trong nhiều bố cục và bối cảnh khác nhau. Lượt này thêm `mosaic=0.5` vào cấu hình `thu3`. AP50 thật đạt 62.6, giảm 3.9 điểm so với `thu3`. Trong ô trên cùng bên trái của `results/thu4_batch.jpg`, khung người ở vùng ảnh chính vẫn bám người, còn thân xe buýt bị cắt tại đường nối giữa hai cảnh. Tôi chọn cấu hình lật ngang của `thu3` dựa trên AP50 thật cao hơn.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 58.5 | 64.2 | 52.7 | 58.5 | 76.0 | 93.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 46.8 | 54.5 | 39.0 | 37.8 | 92.7 | 100.0 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 66.5 | 72.6 | 60.4 | 63.0 | 81.0 | 99.9 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 63.6 | 71.3 | 55.9 | 60.7 | 78.8 | 100.0 |
| thu4 | 30+200+0 | 400 | 480 | 10 | 62.6 | 68.3 | 57.0 | 57.0 | 84.6 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 58.1 | 68.6 | 47.6 | 57.8 | 79.6 | 100.0 |

Tôi chọn `thu3`, huấn luyện với 30 ảnh thật, 200 ảnh mô phỏng và `fliplr=0.5`. Cấu hình này đạt 66.5 AP50 thật, tăng 8.0 điểm so với 58.5 của `real_only`. AP50 cũng tăng ở cả hai lớp, từ 64.2 lên 72.6 với `car` và từ 52.7 lên 60.4 với `person`. Cùng 24 ảnh thật được dùng để so sánh và chọn cấu hình, nên kết quả có thể ưu ái cấu hình xử lý tốt các cảnh trong nhóm ảnh này. Một tập ảnh thật độc lập sẽ cho biết mức cải thiện có lặp lại hay không.
