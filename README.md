# SortLab

Ứng dụng web phân loại một vật trong vùng giữa khung hình bằng CNN MobileNetV2. Hỗ trợ camera trực tiếp và video từ thiết bị, hiển thị điểm của bảy nhóm và tải nhật ký CSV. Video, ảnh và nhật ký được xử lý trên thiết bị. Nhật ký giữ 600 mẫu gần nhất, lấy tối đa một mẫu mỗi giây.

## Chạy thử

Từ thư mục dự án, chạy `bash scripts/build.sh`. Bản dựng cần Bash, curl và sha256sum. Trên Windows dùng Git Bash hoặc WSL. Sau đó chạy `python -m http.server 8000 --bind 127.0.0.1 --directory dist` và mở [localhost:8000](http://localhost:8000). Có thể thay `python` bằng `py` trên Windows.

## Triển khai Render

Kết nối repository GitHub với một Blueprint trên Render. Tệp `render.yaml` khai báo Static Site, lệnh dựng `bash scripts/build.sh` và thư mục phát hành `dist`. Render phục vụ ứng dụng qua HTTPS. Trình duyệt yêu cầu quyền camera khi người dùng chọn Bật camera.

## Mô hình

Ứng dụng dùng trọng số [iAny Waste v1](https://huggingface.co/sengtha/iany-waste-v1) của iAny (E-KHMER Technology), giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Mô hình tham chiếu [TrashNet](https://github.com/garythung/trashnet), Drinking Waste Classification và Waste Classification Data. Mô hình lấy đầu vào RGB NHWC 224 × 224, chuẩn hóa về [-1, 1] và trả bảy điểm softmax. Quy trình dựng khóa phiên bản trọng số và xác minh SHA-256 trước khi phát hành.

Ngưỡng 65% là mặc định của giao diện. Khi điểm cao nhất thấp hơn ngưỡng, hệ thống hiển thị Chưa chắc chắn. Cần đánh giá riêng trên video thực tế có nhãn để báo cáo độ chính xác cho địa điểm sử dụng.

Ứng dụng chạy suy luận bằng [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html), được phân phối theo [giấy phép MIT](https://github.com/microsoft/onnxruntime/blob/v1.22.0/LICENSE).
