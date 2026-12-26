# SortLab

SortLab nhận dạng rác từ camera hoặc video. Có thể chuyển chế độ trong khi quét, ở toàn màn hình hoặc khi đang tạm dừng video.

- **Một vật** ưu tiên vật tại tâm ảnh. Chạm vào vật hoặc di chuyển điểm ngắm bằng phím mũi tên. Phím Home đưa điểm ngắm về tâm. Trong các khung chứa điểm ngắm, ứng dụng chọn khung có tâm gần nhất. Nếu điểm ngắm nằm ngoài mọi khung, ứng dụng chọn vật gần điểm đó nhất. MobileNetV2 chỉ phân loại vùng được chọn. Bảy thanh hiển thị điểm của từng nhóm cho vật này.
- **Nhiều vật** là chế độ mặc định. Mỗi vật phát hiện được có khung và nhãn cùng màu với thanh điểm tương ứng. Nhãn ghi tên nhóm rác và độ tin cậy. Nếu nhiều vật cùng nhóm, thanh điểm lấy giá trị cao nhất của nhóm đó.

MIRA YOLO11n EXP-019 tìm vị trí rác trước khi MobileNetV2 phân loại. Camera và video phát trực tiếp bằng trình phát của trình duyệt. Hai mô hình cập nhật viền ở nhịp riêng, thích ứng với thời gian xử lý của thiết bị. Nhật ký lưu chế độ, nhãn, điểm và tọa độ chuẩn hóa của từng vật, tối đa một khung hình mỗi giây và 600 dòng gần nhất.

## Chạy thử

Từ thư mục dự án, chạy `bash scripts/build.sh`. Bản dựng cần Bash, curl, sha256sum, Node.js 20+ và npm. Trên Windows dùng Git Bash hoặc WSL. Trước khi phát hành, bản dựng chạy hai mô hình thật trên một khung ghép hai ảnh TrashNet và kiểm tra vị trí vật ở cả hai nửa ảnh. Sau đó chạy `python -m http.server 8000 --bind 127.0.0.1 --directory dist` và mở [localhost:8000](http://localhost:8000). Có thể thay `python` bằng `py` trên Windows.

## Triển khai Render

Kết nối repository GitHub với một Blueprint trên Render. Tệp `render.yaml` khai báo Static Site, lệnh dựng `bash scripts/build.sh` và thư mục phát hành `dist`. Render phục vụ ứng dụng qua HTTPS. Trình duyệt yêu cầu quyền camera khi người dùng chọn Bật camera.

## Mô hình

Bộ phát hiện dùng [MIRA EXP-019](https://huggingface.co/Jeremy341/MIRA-AI) với ngưỡng phát hiện chính 0,25 và NMS theo IoU 0,5. Mô hình này được huấn luyện trên năm nhóm vật liệu. Khả năng định vị rác hữu cơ cần được kiểm tra riêng. Các vật che khuất nhau có thể bị bỏ sót.

Ở chế độ **Nhiều vật**, ứng dụng theo dõi vị trí và kích thước từng khung bằng các điểm có độ tương phản cao trên ảnh độ sáng có cạnh dài 192 pixel. Khi CNN trả kết quả, ứng dụng bù chuyển động từ lúc chụp ảnh và kết hợp điểm phân loại của các lần quan sát cùng vật. Nhật ký và mẫu học dùng vị trí vật trong ảnh gốc của lần phân tích. Đổi nguồn, tua video hoặc chuyển chế độ sẽ xóa trạng thái bám vật.

Mỗi lần phân tích có thể kiểm tra thêm tối đa hai vùng. Với vùng có điểm phát hiện từ 0,08 đến dưới 0,25, ứng dụng yêu cầu bộ phân loại đồng ý với nhóm vật liệu ở mức từ 85% hoặc tìm thấy vùng có vị trí và đặc trưng tương đồng ở lần phân tích liền trước. Khi bộ phát hiện bỏ sót vật, ứng dụng có thể kiểm tra lại vùng đã bám tối đa hai lượt liên tiếp bằng đặc trưng CNN mới.

Bộ phân loại dùng trọng số [iAny Waste v1](https://huggingface.co/sengtha/iany-waste-v1) của iAny (E-KHMER Technology), giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Mô hình tham chiếu [TrashNet](https://github.com/garythung/trashnet), Drinking Waste Classification và Waste Classification Data. Mô hình lấy đầu vào RGB NHWC 224 × 224, chuẩn hóa về [-1, 1] và trả bảy điểm softmax. Quy trình dựng khóa phiên bản trọng số và xác minh SHA-256 trước khi phát hành.

Ngưỡng 65% là mặc định của giao diện. Khi điểm cao nhất thấp hơn ngưỡng, khung có nét đứt và nhãn được đánh dấu hỏi. Cần đánh giá riêng trên video thực tế có nhãn để báo cáo độ chính xác cho địa điểm sử dụng.

Ứng dụng chạy suy luận bằng [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html), được phân phối theo [giấy phép MIT](https://github.com/microsoft/onnxruntime/blob/v1.22.0/LICENSE).

## Chế độ xem và học từ ví dụ

Camera mở trong trang. Nút **Toàn màn hình** phóng to toàn bộ khung xem, gồm video, nhãn và đường viền. **Thu nhỏ** trở về bố cục ban đầu. Trên trình duyệt thiếu Fullscreen API cho phần tử HTML, ứng dụng phóng to trong vùng hiển thị của trang.

Chọn **Học từ khung này**, kiểm tra ảnh cắt của từng vật, chọn nhãn đúng rồi nhấn **Xác nhận và học**. Với cùng trình duyệt và địa chỉ website, các lần nhận dạng sau dùng các ví dụ đã lưu để điều chỉnh điểm phân loại trong bảy nhóm hiện có. Mỗi nhóm giữ 24 ví dụ mới nhất. Xóa dữ liệu trang sẽ xóa các ví dụ. Chỉ vector đặc trưng và nhãn được lưu trong IndexedDB trên thiết bị.

Bản dựng thêm một đầu ra đặc trưng ngay trước lớp phân loại cuối vào đồ thị ONNX của iAny. Trọng số gốc được giữ nguyên. Với mỗi vùng YOLO tìm được, hệ thống chuẩn hóa vector và tìm ví dụ gần nhất theo độ tương đồng cosine cho từng nhóm. Điểm CNN được kết hợp với nhãn của ví dụ gần khi độ tương đồng lớn hơn 0,80. Ảnh có nhiều nhãn gần nhau được giảm trọng số học. Đây là học có giám sát từ ví dụ tại thiết bị, áp dụng cho bước phân loại vật liệu.
