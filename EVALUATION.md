# Tách vật và phân loại rác bằng CNN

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

Studio và Colab vẫn cho phép học lớp riêng từ đặc trưng và điểm iAny gốc. Khi chưa có phiên bản cá nhân, máy chủ so sánh ứng viên với CNN thực địa v1. Việc phát hành phiên bản cá nhân cần quản trị viên duyệt.
