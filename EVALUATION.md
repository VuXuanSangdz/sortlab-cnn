# Tách vật và phân loại rác bằng CNN

## CNN thực địa v2

So sánh với [v1 tại cf7f69e](https://github.com/VuXuanSangdz/sortlab-cnn/tree/cf7f69e147f4cce9d83815230a578937d5f3c09a). Mỗi ô theo thứ tự **khớp vị trí / đúng cả vị trí và nhãn / sai nhãn trên khung khớp / dự đoán chưa ghép**. Ghép một-một theo IoU giảm dần, yêu cầu IoU ≥ 0,5. Tính cả nhãn có dấu hỏi. [CSV từng ảnh](tests/measurements.csv) giữ tên `final` và `final-detail` của v1, bổ sung `v2` và `v2-detail`.

| Dữ liệu | Vật | v1 tiêu chuẩn | v2 tiêu chuẩn | v1 quét kỹ | v2 quét kỹ |
|---|---:|---:|---:|---:|---:|
| 38 ảnh TACO | 102 | 56 / 42 / 14 / 15 | 52 / 37 / 15 / 12 | 65 / 44 / 21 / 24 | 59 / 40 / 19 / 17 |
| 63 ảnh TACO | 154 | 51 / 25 / 26 / 69 | 56 / 34 / 22 / 60 | 55 / 28 / 27 / 97 | 61 / 34 / 27 / 77 |
| Tổng 101 ảnh TACO | 256 | 107 / 67 / 40 / 84 | 108 / 71 / 37 / 72 | 120 / 72 / 48 / 121 | 120 / 74 / 46 / 94 |
| 54 ảnh TACO nhiều vật thuộc tập xác thực | 189 | 54 / 23 / 31 / 49 | 52 / 31 / 21 / 21 | — | — |
| 48 cảnh ghép TrashNet | 96 | 91 / 45 / 46 / 1 | 89 / 69 / 20 / 1 | 93 / 47 / 46 / 1 | 92 / 73 / 19 / 1 |

101 ảnh không tham gia cập nhật trọng số. Có dùng kết quả để điều chỉnh cấu hình và ngưỡng nên đây là số đo phát triển. Tách riêng 54 ảnh xác thực có ít nhất hai vùng theo tiêu chí tập v2, áp dụng danh mục rộng hơn của tập học. Ảnh xác thực đã tham gia so sánh các cấu hình trên vùng cắt. Không cộng hai tập với nhau. Khung chưa ghép có thể là khung thừa, định vị lệch hoặc vật ngoài phạm vi chấm. Có thể thấy rõ sự giảm sút trên nhóm 38 ảnh. Ở chế độ tiêu chuẩn, v2 vẫn bỏ sót 148/256 vật trên 101 ảnh. Chưa đo trên điện thoại vật lý hay video của người dùng.

### Ảnh và cách học

[Danh sách 1.640 ảnh kèm SHA-256 và cách chia](models/field-v2-sources.csv) gồm 927 ảnh từ [TACO](https://github.com/pedropro/TACO/blob/3844bcd3535cd12ec0218494d1d79f1372f553cc/data/annotations.json) (gồm 162 ảnh OpenLitterMap & Contributors, ODbL), 378 ảnh [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste) qua [cpoisson](https://huggingface.co/datasets/cpoisson/trash-optimizer-dataset/tree/a374c4e5babc4a66a3f0cbe3b196c92ea137d50a) và 335 ảnh [TrashNet](https://github.com/Ebuka24Stephen/trashnet-dataset/tree/75e4f69eb6533f9a5e4dafb0461eb5bcd7c3a0f5). Tôn trọng giấy phép của từng ảnh. Kho chỉ lưu thông tin nguồn và trọng số. Không dùng ảnh cá nhân. Giữ nguyên cách chia v1 và loại ảnh trùng SHA-256, ảnh cùng nguồn chỉ ở một tập. Các bộ công khai có thể trùng tập tiền huấn luyện iAny.

- Tập học có 1.366 ảnh, trong đó 227 ảnh có nhiều vùng gán nhãn. Có 1.790 vùng gốc thuộc bảy nhóm (225, 187, 114, 173, 333, 138, 620), 1.193 biến thể lật ngang có thêm ngữ cảnh, 513 vùng CNN tìm được với IoU ≥ 0,55. Nguồn TACO dùng hộp có diện tích ≥ 0,25% ảnh, mỗi chiều ≥ 2,6% và diện tích mặt nạ chiếm trên 16% hộp. Danh sách lớp ở [mã trích đặc trưng](scripts/extract-field-v2.cjs). Nhãn theo vật liệu là xấp xỉ, chẳng hạn nhóm metal của TrashNet có thể gồm vật kim loại ngoài lon.
- Bộ lọc nền dùng thêm 716 ô không chạm vùng đã gán nhãn và 232 vùng CNN từng phát hiện nhưng phủ dưới 8% diện tích vùng nhỏ hơn với mọi hộp đã gán nhãn. Dữ liệu này có thể còn vật chưa được chú thích. Không đưa những vùng mơ hồ còn lại vào tập âm.
- Giữ nguyên hai bộ trích đặc trưng và trọng số định vị. Huấn luyện tiếp Dense 7 × 1.280 từ v1, 68 lượt, L2 0,00016, cân bằng lớp theo lũy thừa 0,87. Nội suy 60% trọng số mới với 40% v1, hệ số log điểm iAny sau nội suy là 0,108. Đầu Sigmoid phân biệt vật với nền được học riêng trong 140 lượt. Cả hai nằm trong cùng đồ thị MobileNetV2 và dùng chung đặc trưng. [Mã huấn luyện](scripts/train-field-v2.cjs).
- Trên 274 ảnh xác thực, 409 vùng gốc cắt sẵn tăng từ 202 lên 272 nhãn đúng, log loss từ 1,338 xuống 0,977. Theo thứ tự bảy nhóm, v1 đúng 18/32, 16/25, 23/24, 35/45, 42/73, 22/34, 46/176. v2 đúng 24/32, 18/25, 22/24, 37/45, 47/73, 22/34, 102/176. Phần lớn mức tăng đến từ nhóm nhựa khác. Với 113 vùng do bộ định vị tiêu chuẩn v1 cắt đúng, số nhãn đúng tăng từ 53 lên 69 trước lọc nền.

### Quét nhiều vật và tái tạo

Dùng lại kết quả của 6 hoặc 10 lượt định vị, xét thêm tối đa 2 hoặc 3 vùng yếu, vẫn giới hạn 8 lượt phân loại mỗi ảnh. Giữ khung nếu 0,5 × điểm vật so với nền + 0,25 × min(0,75, điểm xếp hạng định vị) + 0,25 × điểm nhãn cao nhất ≥ 0,56. Bảy xác suất phân loại và nhãn không bị sửa. Đây là ngưỡng lọc khung riêng với ngưỡng đánh dấu nhãn chưa chắc chắn. Khi chọn Một vật hoặc `?base=1`, hệ thống bỏ qua bước xét thêm và lọc nền. Chế độ quét nhiều vật có thể chậm hơn khi cần phân loại thêm vùng. Thử nghiệm trình duyệt dùng camera giả lập.

Sau khi dựng ứng dụng, chuẩn bị ONNX Runtime Web và @napi-rs/canvas như ở phần v1. Dùng `source` để lấy ảnh và lưu đúng tên `file`. Với ID TACO dùng trường `flickr_640_url`, riêng tệp bắt đầu bằng `olm-` dùng `flickr_url`. Tệp có `realwaste_` thuộc cpoisson, các đường dẫn còn lại thuộc TrashNet. Dùng thư mục đệm rỗng cho lần trích đầu. Lệnh cuối dùng hai thư mục ảnh TACO thu nhỏ đặt tên theo ID (ví dụ `3.jpg`), danh sách ID ở [mã đánh giá](tests/evaluate-field.cjs).

```sh
node scripts/extract-field-v2.cjs <thu-muc-ort> <anh> <annotations.json> <thu-muc-dem>
node scripts/train-field-v2.cjs <thu-muc-dem> <trong-so-moi.json>
node tests/evaluate-field.cjs <thu-muc-ort> <annotations.json> <anh-38> <anh-63> <ket-qua.json>
```

## Lịch sử thử nghiệm v1

So sánh [bản 2e2bb77](https://github.com/VuXuanSangdz/sortlab-cnn/tree/2e2bb7761e23a28c552b90de2e3a9064f8a89f4f) với CNN thực địa v1. Các phép thử chạy trên ảnh tĩnh bằng ONNX Runtime Web 1.22.0, WASM một luồng và @napi-rs/canvas 0.1.80. [Số liệu theo từng ảnh](tests/measurements.csv) dùng các tên `old`, `final` và `final-detail` cho bản cũ, tiêu chuẩn và quét kỹ.

## Kết quả

Trong mỗi ô, ba số lần lượt là số vật khớp khung, số vật đúng cả khung lẫn nhãn và số khung dự đoán chưa ghép. Ghép một-một theo IoU giảm dần, yêu cầu IoU ≥ 0,5. Kiểm tra nhãn sau khi ghép và tính cả dự đoán dưới ngưỡng hiển thị 65%. Khung chưa ghép có thể chứa vật ngoài phạm vi chấm hoặc là dự đoán sai.

| Tập ảnh | Vật mục tiêu | Cũ | Tiêu chuẩn | Quét kỹ |
|---|---:|---:|---:|---:|
| 38 ảnh TACO dùng khi phát triển | 102 | 29 / 12 / 10 | 56 / 42 / 15 | 65 / 44 / 24 |
| 63 ảnh TACO bổ sung | 154 | 19 / 2 / 45 | 51 / 25 / 69 | 55 / 28 / 97 |
| Tổng 101 ảnh TACO | 256 | 48 / 14 / 55 | 107 / 67 / 84 | 120 / 72 / 121 |
| 48 cảnh ghép TrashNet | 96 | 28 / 16 / 29 | 91 / 45 / 1 | 93 / 47 / 1 |

Đây là so sánh kỹ thuật có dùng ảnh để điều chỉnh và kiểm tra thuật toán. Kết quả chưa đại diện cho ảnh từ camera của người dùng. Vật nhỏ, nền rối và vật bị che khuất vẫn khó. Quét kỹ tăng số khung chưa ghép, nên giữ chế độ tiêu chuẩn khi muốn hạn chế khung thừa.

- [TACO của Proença và Simões](https://arxiv.org/abs/2003.06975) dùng ảnh thu nhỏ từ trường `flickr_640_url` với [chú thích COCO](https://github.com/pedropro/TACO/blob/3844bcd3535cd12ec0218494d1d79f1372f553cc/data/annotations.json). Chọn ảnh tải được có từ hai đến tám khung mục tiêu. Nhóm 38 ảnh lấy khung trên 1% diện tích và yêu cầu mọi khung trên ngưỡng đều có ánh xạ. Nhóm bổ sung lấy các khung có ánh xạ trên 0,5% diện tích. Không trùng ID ảnh với bộ huấn luyện lớp thực địa.
- Quy đổi nhãn TACO sang nhóm vật liệu là quy ước của thử nghiệm. Lon gồm 10, 12. Thủy tinh gồm 6, 23, 26. Hữu cơ là 25. Giấy gồm 20, 30, 31, 32, 33, 34. Chai nhựa gồm 4, 5. Nhựa khác gồm 21, 22, 24, 27, 29. Một số vật có nhiều thành phần. Bộ chấm không đại diện đủ bảy lớp.
- Cảnh ghép từ [ảnh TrashNet](https://github.com/Ebuka24Stephen/trashnet-dataset/tree/75e4f69eb6533f9a5e4dafb0461eb5bcd7c3a0f5) tái sử dụng 12 ảnh, đổi khoảng cách, hướng xếp và độ che khuất. Khung chuẩn là hình chữ nhật của vùng dán, bao gồm phần bị che. Các ảnh có thể trùng dữ liệu huấn luyện ban đầu của iAny. Mục đích là kiểm tra lỗi gộp khung. Chạy `bash scripts/build.sh` để kiểm tra hai vật với khoảng cách 10, 0 và −50 pixel, chống khung trùng và camera giả lập.
- Trên 101 ảnh thật, khi chỉ thay bộ định vị và giữ iAny gốc, chế độ tiêu chuẩn đạt 107 khung khớp, trong đó 21 nhãn đúng. Thay bằng lớp thực địa tăng số đúng cả hai lên 67. Trên 48 cảnh ghép nền đơn giản, iAny gốc với bộ định vị mới đúng cả hai ở 55 lượt, cao hơn 45 lượt của lớp thực địa. Dùng [iAny gốc](https://sortlab-cnn.onrender.com/?base=1) để đối chiếu khi dùng nền đơn giản.

## Huấn luyện có giám sát

[Danh sách nguồn và mã SHA-256](models/field-sources.json) gồm 189 ảnh TACO, mỗi ảnh chọn một vùng đã có nhãn, cùng 93 ảnh [RealWaste của Single, Iranmanesh và Raad (2023)](https://archive.ics.uci.edu/dataset/908/realwaste) theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) qua [bản cpoisson](https://huggingface.co/datasets/cpoisson/trash-optimizer-dataset/tree/a374c4e5babc4a66a3f0cbe3b196c92ea137d50a). Chỉ dùng các tệp RealWaste thuộc nhóm thực phẩm hữu cơ và rác hỗn hợp. Trường source là ID ảnh TACO hoặc đường dẫn của RealWaste. Khung theo thứ tự trái, trên, phải, dưới đã chuẩn hóa. Kho Git không chứa ảnh gốc.

Đóng băng MobileNetV2 của [iAny](https://huggingface.co/sengtha/iany-waste-v1) và CNN định vị [Mobile Object Localizer](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/151_object_detection_mobile_object_localizer). Huấn luyện một ma trận Dense 7 × 1.280 từ 223 mẫu. Dùng đặc trưng L2, cộng 0,12 lần log điểm gốc vào phần hiệu chỉnh đã chặn trong [−10, 10], rồi lấy Softmax. Dùng gradient descent toàn tập có cân bằng lớp, 96 lượt, hệ số L2 0,0007. Chọn cấu hình trên 59 vùng xác thực. iAny đúng 16/59 và đầu mới đúng 53/59 trên các vùng đã được cắt sẵn. Đây là kết quả chọn cấu hình, không dùng làm độ chính xác toàn hệ thống.

Để tái tạo, dựng ứng dụng trước. Chuẩn bị thư mục chứa `ort.mjs` như trong `scripts/check-detection.sh` và thư mục ảnh được đặt tên theo trường file trong danh sách nguồn. Cài @napi-rs/canvas 0.1.80 cho Node. Sau đó chạy lệnh dưới đây từ gốc kho với đường dẫn đầu ra chưa tồn tại.

```sh
node scripts/train-field.cjs <thu-muc-ort> <thu-muc-anh> <trong-so-moi.json>
```

Studio và Colab vẫn cho phép học lớp riêng từ đặc trưng và điểm iAny gốc. Khi chưa có phiên bản cá nhân, máy chủ hiện so sánh ứng viên với CNN thực địa v2. Việc phát hành phiên bản cá nhân cần quản trị viên duyệt.
