# SortLab · Nhận dạng rác thải bằng CNN

[Quét rác](https://sortlab-cnn.onrender.com/) · [CNN gốc cố định cho thí nghiệm](https://sortlab-cnn.onrender.com/?base=1) · [Phương pháp và bản in](https://sortlab-cnn.onrender.com/phuong-phap.html) · [Studio](https://sortlab-cnn.onrender.com/studio.html)

## Quy trình

1. Mở camera qua HTTPS hoặc chọn video. Chế độ **Một vật** ưu tiên vật dưới điểm chạm hoặc gần điểm đó nhất. Chế độ **Nhiều vật** xử lý tối đa tám vùng theo điểm định vị và sự đồng thuận giữa các lần quét. Mở rộng hoặc thu nhỏ trình xem mà vẫn giữ luồng camera.
2. CNN Mobile Object Localizer v1 của Google, [bản ONNX của PINTO](https://github.com/PINTO0309/PINTO_model_zoo/tree/main/151_object_detection_mobile_object_localizer) theo Apache 2.0, quét cùng một khung hình ở 6 vùng chồng lấn. **Quét kỹ** kiểm tra thêm bốn vùng dọc và ngang. Đồ thị v3 gồm 88 phép Conv gốc và một lớp Conv 1 × 1 học từ vùng rác. Mạng nhận RGB 192 × 192 và tự chuẩn hóa dữ liệu.
3. Quy đổi khung về tọa độ ảnh gốc và loại mảnh ở rìa vùng cắt. Gộp các khung có IoU trên 0,48 và tỷ lệ diện tích tối thiểu 0,68. Lấy trung bình tọa độ theo bình phương điểm định vị. Ưu tiên hai khung riêng biệt nếu cùng bao phủ phần lớn một khung lớn. Lọc khung trùng trước khi chọn vùng và cắt ảnh. Không cộng điểm định vị vào điểm phân loại.
4. CNN [MobileNetV2](https://arxiv.org/abs/1801.04381) xử lý từng ảnh cắt RGB 224 × 224 đã đưa về [−1, 1]. Chọn nhãn theo giá trị Softmax lớn nhất. Bảy nhóm gồm lon kim loại, thủy tinh, hữu cơ, rác khác, giấy, chai nhựa, nhựa khác. Dấu hỏi đánh dấu điểm dưới ngưỡng hiển thị.
5. Bộ bám chuyển động chỉ dịch chuyển khung giữa các lượt CNN. Vùng, nhãn và điểm của lượt mới không phụ thuộc nhãn cũ, mẫu trên điện thoại hay mô hình phát hiện khác. Nhật ký CSV lưu tọa độ tại thời điểm chụp, phiên bản, nhãn và bảy điểm. **Lưu ảnh mẫu** tải ảnh cắt về máy, không tự thay đổi dự đoán.

Hai CNN dùng trọng số đã huấn luyện trước. Bản gốc lấy trực tiếp điểm từ [iAny Waste v1](https://huggingface.co/sengtha/iany-waste-v1) của iAny (E-KHMER Technology), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Nguồn dữ liệu gồm [TrashNet](https://github.com/garythung/trashnet), Drinking Waste Classification và Waste Classification Data. SortLab bổ sung đầu ra đặc trưng và một nhánh Dense có thể huấn luyện trong đồ thị ONNX. Trọng số gốc được giữ nguyên.

**CNN thực địa v3** dùng sáu lượt định vị ở chế độ tiêu chuẩn và mười lượt khi Quét kỹ. Nếu vật chiếm phần lớn khung hình, hệ thống giữ cách xử lý cận cảnh v2. Với các vật nhỏ, mạng định vị tạo thêm bản đồ điểm 12 × 12. Đầu phân loại cho cảnh nhiều vật được huấn luyện tiếp với 1.187 mẫu che khuất mô phỏng. Cả hai dùng lại đặc trưng CNN. [Quy trình, dữ liệu và giới hạn](EVALUATION.md). Bản iAny gốc ở `?base=1` bỏ qua các bước lọc và trọng số đồng bộ.

Khi quét nhiều vật, nhãn **Chưa rõ** giữ lại vị trí khi điểm tốt nhất dưới 35% hoặc hai nhãn ở vùng nhỏ cách nhau dưới 4 điểm phần trăm. Thanh điểm và CSV vẫn có dự đoán gốc. Khung yếu trên camera có thể xuất hiện trễ một lần suy luận để xác nhận. Bộ bám không thay đổi nhãn. Điểm từng vật là điểm Softmax, không thể dùng làm độ chính xác của cả hệ thống.

## Gán nhãn và huấn luyện

Mở [SortLab Studio](https://sortlab-cnn.onrender.com/studio.html) bằng khóa quản trị. Người có khóa có thể đọc, thay đổi, tải xuống và xóa toàn bộ kho, huấn luyện và phát hành mô hình. Chỉ chia sẻ khóa với người được phép. Trang nhận dạng không yêu cầu khóa và không tự tải ảnh camera lên.

1. Chọn **Thêm ảnh, video**. Ảnh JPEG, PNG, WebP được lưu thành JPEG tối đa 1.920 px ở cạnh dài. Video MP4, MOV hoặc WebM được lưu nguyên tệp, gồm cả âm thanh nếu có. Tối đa 24 MiB mỗi tệp. Nên dùng MP4 H.264 và cắt các cảnh riêng tư trước khi tải lên.
2. Với video, di chuyển đến vị trí mong muốn và bấm **Lấy khung hiện tại**. Để gán nhãn nhiều thời điểm, lưu từng khung trước khi lấy khung tiếp theo.
3. Chọn loại rác rồi kéo từ góc này sang góc đối diện. Có thể vẽ các khung chồng nhau. **Chọn và sửa** cho phép di chuyển, kéo các góc và sửa nhãn. Có thể dùng **Gợi ý bằng AI** rồi chỉnh từng vật. Mỗi khung tối đa 60 vật.
4. **Lưu nháp** để xem lại trên thiết bị khác. **Duyệt và lưu** để đưa vào tập dữ liệu. Chỉ duyệt khi đã khoanh đủ các vật cần nhận dạng. Nếu có thay đổi đồng thời, tải lại bản mới trước khi chỉnh sửa.
5. Trong **Huấn luyện và phát hành**, tạo một ứng viên, xem số mẫu và kết quả từng nhóm rồi quyết định phát hành hoặc giữ bản cũ. Có thể khôi phục bản đã phát hành trước đó hoặc về CNN thực địa v3.

### Mô hình dùng chung

Khi lưu, trình duyệt trích vector 1.280 chiều và bảy điểm ban đầu từ chính mô hình MobileNetV2 của trang nhận dạng. Máy chủ lưu ảnh, vùng khoanh, nhãn và đặc trưng trong PostgreSQL. Bộ huấn luyện chạy trong Node Worker, học một lớp tuyến tính hiệu chỉnh bảy log xác suất bằng 36 lượt gradient descent, cân bằng lớp và điều chuẩn L2. Phần trích đặc trưng CNN được giữ cố định. Trọng số công khai chỉ gồm ma trận 7 × 1.280, phiên bản và mã tương thích. Đầu phân loại đã học chạy bên trong đồ thị MobileNetV2 với Softmax cuối. Trọng số W hiệu chỉnh log điểm gốc bằng W nhân với vector đặc trưng chuẩn hóa L2, giới hạn phần hiệu chỉnh trong [−10, 10].

Cần ít nhất hai nhãn và hai tệp độc lập cho từng nhãn. Thuật toán cố gắng dành khoảng 20% số tệp để kiểm tra, bảo đảm mỗi nhãn có ở cả hai tập. Các khung cùng video đi chung một tập. Loại bỏ trùng khớp byte, nhưng cần tránh tải lên nhiều bản sao, ảnh chụp liên tiếp hoặc các đoạn cắt của cùng cảnh. Kho giữ nguyên cách chia đã dùng sau lần huấn luyện đầu tiên cho mỗi tệp. Nếu thiếu tệp độc lập cho một nhãn, hãy thêm nguồn mới. Giới hạn mỗi lần huấn luyện trên máy chủ miễn phí là 4.000 vùng đã duyệt.

Studio đánh giá từng vùng cắt đã được gán nhãn. Khi chưa có phiên bản riêng, mốc so sánh là đầu phân loại cận cảnh v2 trong hệ thống v3. Chỉ có thể phát hành khi tỷ lệ dự đoán đúng tăng, log loss giảm, mỗi nhãn được đánh giá có ít nhất một mẫu đúng và số mẫu đúng của từng nhóm không giảm so với bản đang dùng. Việc sửa dữ liệu làm mất hiệu lực của ứng viên chưa phát hành. Thử trên các video độc lập trước khi dùng cho công việc thực tế. Kết quả phân loại trên vùng khoanh chưa đo khả năng phát hiện, độ bám khung hay tốc độ camera. Các nhãn chưa có trong tập kiểm tra chưa được đánh giá.

Thiết bị kiểm tra phiên bản khi mở trang nhận dạng qua HTTPS, khi bắt đầu quét, quay lại trang và sau mỗi hai phút quét. Nếu máy chủ đang khởi động hoặc mất mạng, trang dùng trọng số gần nhất đã lưu hoặc CNN thực địa v3. Máy chủ không nhận ảnh hay video từ trang quét. Xóa tệp khỏi Studio không thu hồi các trọng số từng được phát hành. Hãy huấn luyện lại hoặc quay về CNN thực địa v3 nếu cần.

### Hạ tầng và sao lưu

Blueprint riêng `training.render.yaml` quản lý dịch vụ Node.js và PostgreSQL tại Singapore. Chỉ tạo một lần. `DATABASE_URL` được Render liên kết nội bộ. `ADMIN_SHA256` là SHA-256 dạng hex của khóa ngẫu nhiên 32 byte mã hóa base64url, không có ký tự xuống dòng. Giữ tệp khóa bên ngoài repo. Thay giá trị băm trên Render khi cần đổi khóa. Khi đổi địa chỉ, cập nhật `WEB_ORIGIN`, `site/cloud.js` và URL trong các công cụ sao lưu, khôi phục.

Gói [Render miễn phí](https://render.com/docs/free#free-postgres) có 1 GB, hết hạn sau 30 ngày. Kho hiện tại hết hạn lúc **01:24 ngày 26/01/2027 theo giờ Việt Nam** trừ khi thay đổi gói. Ứng dụng giới hạn dung lượng dữ liệu khoảng 620 MiB để chừa chỗ cho hệ quản trị. Tải **Tải bản sao ZIP** sau các đợt gán nhãn và trước khi hết hạn. Kiểm tra tệp giải nén được. ZIP riêng tư chứa tệp đã lưu, khung JPEG, nhãn theo tọa độ chuẩn hóa, đặc trưng, thông tin chia tập, chỉ số và trọng số các phiên bản, không chứa khóa. Với kho lớn, dùng Node.js 22 để tải theo luồng.

```sh
node scripts/backup.cjs /path/to/SortLab-admin.txt SortLab.zip
node scripts/restore.cjs /path/to/unpacked-archive /path/to/SortLab-admin.txt
```

Chỉ khôi phục từ bản sao đáng tin cậy vào một Studio còn trống. Lệnh khôi phục gửi lại tệp, nhãn, trạng thái duyệt và đặc trưng. Lịch sử và trọng số được giữ trong ZIP để đối chiếu. Sau khi khôi phục cần chia tập, huấn luyện và xét duyệt phiên bản mới. Nếu đã hết hạn cơ sở dữ liệu, phải có kho hoạt động trước khi khôi phục.

### Huấn luyện CNN trên Colab

1. Tạo mã phiên trong Studio và mở [notebook SortLab CNN](https://colab.research.google.com/github/VuXuanSangdz/sortlab-cnn/blob/main/notebooks/SortLab_CNN.ipynb). Chọn GPU khi có hoặc dùng CPU. Chạy tất cả và nhập mã phiên vào ô ẩn.
2. Máy chủ chỉ gửi đặc trưng, điểm và nhãn của tập học. Giữ kín mã phiên và xóa môi trường chạy sau khi dùng. Mã cho phép lấy dữ liệu trong 30 phút và gửi một ma trận ứng viên trong 12 giờ. Có thể thu hồi mã tại Studio.
3. Studio đánh giá lại bằng tập xác thực giữ trên máy chủ. Chọn **Tải kết quả** để xem và quyết định có phát hành không. Cả hai cách huấn luyện đều chỉ học lớp phân loại, không cập nhật CNN định vị.

## Dựng và kiểm thử

Chạy với Node.js 22, Bash và kết nối mạng. Render chạy lệnh dựng đầu tiên để tạo thư mục `dist`. Mã kiểm tra SHA-256, các toán tử của hai đồ thị, đầu ra Softmax, chọn vùng, camera giả lập, video và toàn màn hình trước khi phát hành.

```sh
bash scripts/build.sh
npm ci --prefix server
npm test --prefix server
```

Để thử Studio, cài Puppeteer Core, đặt `CHROME_PATH` tới Chrome rồi chạy `node server/studio-test.cjs /path/to/fixtures` với các ảnh metal, metal2, plastic và plastic2 định dạng JPG của TrashNet. Dữ liệu thử ở PostgreSQL trong bộ nhớ. Các phép thử chức năng không cung cấp độ chính xác tổng quát.
